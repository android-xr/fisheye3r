import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import json
import cv2
import argparse
from pathlib import Path
import multiprocessing
from tqdm import tqdm
from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.core.image import InterpolationMethod
from projectaria_tools.core import calibration
from projectaria_tools.core.sensor_data import TimeDomain
from projectaria_tools.projects.adt import AriaDigitalTwinDataProvider, AriaDigitalTwinDataPathsProvider

_RGB_SENSOR_NAME = "camera-rgb"
_RGB_STREAM_ID = "214-1"

g_gt_provider = None
g_cam_calib = None
g_pinhole_calib = None
g_cos_theta_map_p = None
g_cos_theta_map_f = None
g_out_dir = None

def get_opencv_c2w(gt_provider, ts):
    aria3dpose = gt_provider.get_aria_3d_pose_by_timestamp_ns(ts)
    if not aria3dpose.is_valid(): return None
    T_Scene_Device = aria3dpose.data().transform_scene_device
    T_Device_Cam = g_cam_calib.get_transform_device_camera()
    T_Scene_Cam = (T_Scene_Device @ T_Device_Cam).to_matrix()
    M_basis = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    return (T_Scene_Cam @ M_basis).tolist()

def select_keyframes(gt_provider, timestamps, dist_thresh, angle_thresh):
    selected_ts = []
    last_pose = None
    for ts in tqdm(timestamps, desc="Pre-scanning Poses"):
        pose_data = gt_provider.get_aria_3d_pose_by_timestamp_ns(ts)
        if not pose_data.is_valid(): continue
        curr_pose = pose_data.data().transform_scene_device.to_matrix()
        if last_pose is None:
            selected_ts.append(ts); last_pose = curr_pose; continue
        dist = np.linalg.norm(curr_pose[:3, 3] - last_pose[:3, 3])
        R_diff = last_pose[:3, :3].T @ curr_pose[:3, :3]
        angle = np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)))
        if dist > dist_thresh or angle > angle_thresh:
            selected_ts.append(ts); last_pose = curr_pose
    return selected_ts

def generate_rays_distorted(cam_calib, w, h, out_path):
    """Generates ray directions matching the exact ASE integer coordinate logic."""
    rays_distorted = np.zeros((h, w, 3), dtype=np.float32)
    for v_rot in tqdm(range(h), desc="Generating Rays", ncols=100):
        for u_rot in range(w):
            u_raw, v_raw = v_rot, h - 1 - u_rot
            ray_aria = cam_calib.unproject(np.array([u_raw, v_raw], dtype=np.float64))
            if ray_aria is not None:
                rx, ry, rz = ray_aria
                ray_cv = np.array([-ry, rx, rz], dtype=np.float32)
                norm = np.linalg.norm(ray_cv)
                if norm > 1e-6:
                    rays_distorted[v_rot, u_rot] = ray_cv / norm
    EXR_PARAMS = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF, cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP]
    cv2.imwrite(str(out_path / "rays_distorted.exr"), rays_distorted, EXR_PARAMS)

def rotate_intrinsics_90cw(w, h, fx, fy, cx, cy):
    return h, w, fy, fx, h - cy, cx

def init_worker(data_paths, out_dir, w, h):
    global g_gt_provider, g_cam_calib, g_pinhole_calib, g_cos_theta_map_p, g_cos_theta_map_f, g_out_dir
    g_out_dir = Path(out_dir)
    g_gt_provider = AriaDigitalTwinDataProvider(data_paths)
    synth_ptr = g_gt_provider.synthetic_data_provider_ptr()
    g_cam_calib = synth_ptr.get_device_calibration().get_camera_calib(_RGB_SENSOR_NAME)

    # 1. Pinhole Pre-compute
    f_raw = g_cam_calib.get_projection_params()[0]
    g_pinhole_calib = calibration.get_linear_camera_calibration(w, h, f_raw, _RGB_SENSOR_NAME)
    fx_p, fy_p = g_pinhole_calib.get_focal_lengths()
    cx_p, cy_p = g_pinhole_calib.get_principal_point()
    u_p, v_p = np.meshgrid(np.arange(w), np.arange(h))
    g_cos_theta_map_p = (1.0 / np.sqrt(((u_p - cx_p)/fx_p)**2 + ((v_p - cy_p)/fy_p)**2 + 1.0)).astype(np.float32)

    # 2. Fisheye Z->Euclidean Pre-compute (in raw unrotated sensor coordinates, matching planar_z before rot90)
    g_cos_theta_map_f = np.zeros((h, w), dtype=np.float32)
    for v in range(h):
        for u in range(w):
            ray = g_cam_calib.unproject(np.array([u, v], dtype=np.float64))
            if ray is not None:
                norm = np.linalg.norm(ray)
                if norm > 1e-6: g_cos_theta_map_f[v, u] = ray[2] / norm

def process_frame(ts):
    global g_gt_provider, g_cam_calib, g_pinhole_calib, g_cos_theta_map_p, g_cos_theta_map_f, g_out_dir
    c2w = get_opencv_c2w(g_gt_provider, ts)
    if c2w is None: return None

    stream_id = StreamId(_RGB_STREAM_ID)
    synth_rgb_data = g_gt_provider.get_synthetic_image_by_timestamp_ns(ts, stream_id)
    depth_data = g_gt_provider.get_depth_image_by_timestamp_ns(ts, stream_id)
    if not (synth_rgb_data.is_valid() and depth_data.is_valid()): return None

    raw_rgb = synth_rgb_data.data().to_numpy_array()
    planar_z = depth_data.data().to_numpy_array().astype(np.float32) / 1000.0

    # Convert Planar Z to Euclidean for accurate point clouds
    mask = g_cos_theta_map_f > 1e-6
    euclidean_depth = np.zeros_like(planar_z)
    euclidean_depth[mask] = planar_z[mask] / g_cos_theta_map_f[mask]

    # Generate Pinhole modalities
    p_rgb_raw = calibration.distort_by_calibration(raw_rgb, g_pinhole_calib, g_cam_calib, InterpolationMethod.BILINEAR)
    p_radial_depth = calibration.distort_by_calibration(euclidean_depth, g_pinhole_calib, g_cam_calib, InterpolationMethod.NEAREST_NEIGHBOR)
    p_z_depth = p_radial_depth * g_cos_theta_map_p

    # Apply 90 CW rotation to images and depths
    rgb_rot, f_depth_rot = np.rot90(raw_rgb, -1), np.rot90(euclidean_depth, -1)
    p_rgb_rot, p_depth_rot = np.rot90(p_rgb_raw, -1), np.rot90(p_z_depth, -1)

    frame_name = f"{ts}"
    EXR_PARAMS = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF, cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP]
    cv2.imwrite(str(g_out_dir / "images" / f"{frame_name}.jpg"), cv2.cvtColor(p_rgb_rot, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(g_out_dir / "images_distorted" / f"{frame_name}.jpg"), cv2.cvtColor(rgb_rot, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(g_out_dir / "depth" / f"{frame_name}.exr"), p_depth_rot.astype(np.float32), EXR_PARAMS)
    cv2.imwrite(str(g_out_dir / "depth_distorted" / f"{frame_name}.exr"), f_depth_rot.astype(np.float32), EXR_PARAMS)

    return (
        {"frame_name": frame_name, "image": f"images/{frame_name}.jpg", "file_path": f"images/{frame_name}.jpg", "depth": f"depth/{frame_name}.exr", "transform_matrix": c2w},
        {"frame_name": frame_name, "image_distorted": f"images_distorted/{frame_name}.jpg", "file_path": f"images_distorted/{frame_name}.jpg", "depth_distorted": f"depth_distorted/{frame_name}.exr", "transform_matrix": c2w, "is_bad": False}
    )

def process_scene(root_path, scene_name, dist_thresh, angle_thresh, output_dir, num_workers):
    main_output_dir = Path(output_dir) / scene_name
    for d in ["images", "images_distorted", "depth", "depth_distorted"]: (main_output_dir / d).mkdir(parents=True, exist_ok=True)
    paths_provider = AriaDigitalTwinDataPathsProvider(str(Path(root_path) / scene_name))
    temp_gt = AriaDigitalTwinDataProvider(paths_provider.get_datapaths(False))
    synth_ptr = temp_gt.synthetic_data_provider_ptr()
    valid_ts = [ts for ts in synth_ptr.get_timestamps_ns(StreamId(_RGB_STREAM_ID), TimeDomain.DEVICE_TIME) if temp_gt.get_start_time_ns() <= ts <= temp_gt.get_end_time_ns()]
    first_img = temp_gt.get_synthetic_image_by_timestamp_ns(valid_ts[0], StreamId(_RGB_STREAM_ID))
    h, w = first_img.data().to_numpy_array().shape[:2]
    cam_calib = synth_ptr.get_device_calibration().get_camera_calib(_RGB_SENSOR_NAME)
    generate_rays_distorted(cam_calib, w, h, main_output_dir)
    selected_ts = select_keyframes(temp_gt, valid_ts, dist_thresh, angle_thresh)
    results_p, results_f = [], []
    with multiprocessing.Pool(processes=num_workers, initializer=init_worker, initargs=(paths_provider.get_datapaths(False), main_output_dir, w, h)) as pool:
        for res in tqdm(pool.imap_unordered(process_frame, selected_ts), total=len(selected_ts), ncols=100):
            if res: results_p.append(res[0]); results_f.append(res[1])
    k = cam_calib.get_projection_params().tolist()
    p_calib = calibration.get_linear_camera_calibration(w, h, k[0], _RGB_SENSOR_NAME)
    p_f_r, p_pp_r = p_calib.get_focal_lengths(), p_calib.get_principal_point()
    p_w, p_h, p_fx, p_fy, p_cx, p_cy = rotate_intrinsics_90cw(w, h, p_f_r[0], p_f_r[1], p_pp_r[0], p_pp_r[1])
    f_w, f_h, f_fx, f_fy, f_cx, f_cy = rotate_intrinsics_90cw(w, h, k[0], k[0], k[1], k[2])
    meta_sh = {"scene_name": scene_name, "dataset_name": "adt", "version": 0.1, "shared_intrinsics": True, "camera_convention": "opencv", "scale_type": "metric"}
    scene_meta = {**meta_sh, "camera_model": "PINHOLE", "fl_x": p_fx, "fl_y": p_fy, "cx": p_cx, "cy": p_cy, "w": p_w, "h": p_h, "frame_modalities": {"image": {"frame_key": "image", "format": "image"}, "depth": {"frame_key": "depth", "format": "depth"}}, "frames": sorted(results_p, key=lambda x: x["frame_name"])}
    scene_meta_dist = {**meta_sh, "camera_model": "RAD_TAN_THIN_PRISM_FISHEYE", "fl_x": f_fx, "fl_y": f_fy, "cx": f_cx, "cy": f_cy, "w": f_w, "h": f_h,
                       "k1": k[3], "k2": k[4], "k3": k[5], "k4": k[6], "k5": k[7], "k6": k[8], "p1": k[9], "p2": k[10], "s1": k[11], "s2": k[12], "s3": k[13], "s4": k[14],
                       "frame_modalities": {"image_distorted": {"frame_key": "image_distorted", "format": "image"}, "depth_distorted": {"frame_key": "depth_distorted", "format": "depth"}}, "frames": sorted(results_f, key=lambda x: x["frame_name"])}
    with open(main_output_dir / "scene_meta.json", "w") as f: json.dump(scene_meta, f, indent=2)
    with open(main_output_dir / "scene_meta_distorted.json", "w") as f: json.dump(scene_meta_dist, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--scene_name", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dist_thresh", type=float, default=0.4)
    parser.add_argument("--angle_thresh", type=float, default=25.0)
    process_scene(**vars(parser.parse_args()))
