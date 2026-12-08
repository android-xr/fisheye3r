import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import json
import argparse
import multiprocessing
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from tqdm import tqdm
from projectaria_tools.projects.ase import get_ase_rgb_calibration
from projectaria_tools.core import calibration
from projectaria_tools.core.image import InterpolationMethod

g_cam_calib = None
g_pinhole_calib = None
g_cos_theta_map_p = None
g_out_dir = None

def init_worker(w, h, out_dir):
    global g_cam_calib, g_pinhole_calib, g_cos_theta_map_p, g_out_dir

    # ASE Virtual Camera Calibration (Raw Landscape)
    g_cam_calib = get_ase_rgb_calibration(w)
    g_out_dir = Path(out_dir)

    # Pinhole Calibration
    # The Fisheye624 model stores the unified focal length at index 0
    f_raw = g_cam_calib.get_projection_params()[0]
    g_pinhole_calib = calibration.get_linear_camera_calibration(w, h, f_raw)

    # Pre-compute cos(theta) map for Pinhole conversion (Radial -> Z)
    fx, fy = g_pinhole_calib.get_focal_lengths()
    cx, cy = g_pinhole_calib.get_principal_point()
    # Sample at pixel centers (+0.5) for accuracy
    u_grid, v_grid = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    g_cos_theta_map_p = (1.0 / np.sqrt(((u_grid - cx)/fx)**2 + ((v_grid - cy)/fy)**2 + 1.0)).astype(np.float32)

def process_frame(args):
    frame_name, rgb_file, depth_file, T_world_camera_cv = args

    # 1. Load Raw Data
    rgb = cv2.imread(str(rgb_file), cv2.IMREAD_COLOR)
    # ASE depth is already Euclidean (Radial) distance in mm
    depth_raw = cv2.imread(str(depth_file), cv2.IMREAD_ANYDEPTH)
    fisheye_eucl_depth = depth_raw.astype(np.float32) / 1000.0

    # 2. Undistort using the RAW orientation
    persp_rgb_raw = calibration.distort_by_calibration(
        rgb, g_pinhole_calib, g_cam_calib, InterpolationMethod.BILINEAR
    )
    persp_radial_depth_raw = calibration.distort_by_calibration(
        fisheye_eucl_depth, g_pinhole_calib, g_cam_calib, InterpolationMethod.NEAREST_NEIGHBOR
    )

    # 3. Convert Pinhole Radial Depth to Planar Z-Depth
    persp_z_depth_raw = persp_radial_depth_raw * g_cos_theta_map_p

    # 4. Rotate 90 degrees CW to match OpenCV viewing
    rgb_rotated = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    fisheye_depth_rotated = cv2.rotate(fisheye_eucl_depth, cv2.ROTATE_90_CLOCKWISE)
    persp_rgb_rotated = cv2.rotate(persp_rgb_raw, cv2.ROTATE_90_CLOCKWISE)
    persp_z_depth_rotated = cv2.rotate(persp_z_depth_raw, cv2.ROTATE_90_CLOCKWISE)

    # 5. Save Image & Depth Files
    img_path = g_out_dir / "images" / f"{frame_name}.jpg"
    img_dist_path = g_out_dir / "images_distorted" / f"{frame_name}.jpg"
    depth_path = g_out_dir / "depth" / f"{frame_name}.exr"
    depth_dist_path = g_out_dir / "depth_distorted" / f"{frame_name}.exr"

    cv2.imwrite(str(img_path), persp_rgb_rotated)
    cv2.imwrite(str(img_dist_path), rgb_rotated)

    EXR_PARAMS = [
        cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF,
        cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP,
    ]
    cv2.imwrite(str(depth_path), persp_z_depth_rotated.astype(np.float32), EXR_PARAMS)
    cv2.imwrite(str(depth_dist_path), fisheye_depth_rotated.astype(np.float32), EXR_PARAMS)

    # 6. Build Metadata Dicts
    pinhole_meta = {
        "frame_name": frame_name,
        "image": f"images/{frame_name}.jpg",
        "file_path": f"images/{frame_name}.jpg",
        "depth": f"depth/{frame_name}.exr",
        "transform_matrix": T_world_camera_cv.tolist()
    }

    fisheye_meta = {
        "frame_name": frame_name,
        "image_distorted": f"images_distorted/{frame_name}.jpg",
        "file_path": f"images_distorted/{frame_name}.jpg",
        "depth_distorted": f"depth_distorted/{frame_name}.exr",
        "transform_matrix": T_world_camera_cv.tolist(),
    }

    return pinhole_meta, fisheye_meta

def read_trajectory_file(fname):
    transforms = []
    with open(fname, "r") as f:
        next(f) # Skip header
        for line in f:
            line = line.strip().split(",")
            t = np.array([float(x) for x in line[3:6]])
            q = np.array([float(x) for x in line[6:10]]) # x, y, z, w
            rot = Rotation.from_quat(q).as_matrix()
            T = np.eye(4); T[:3, :3] = rot; T[:3, 3] = t
            transforms.append(T)
    return transforms

def generate_rays_distorted(cam_calib, w, h, out_path):
    """
    Generates sub-pixel accurate ray directions for the ROTATED image following
    the OpenCV convention: +X: Right, +Y: Down, +Z: Forward
    """
    rays_distorted = np.zeros((h, w, 3), dtype=np.float32)
    for v_rot in tqdm(range(h), desc="Generating Rays", ncols=100):
        for u_rot in range(w):
            # Map center of rotated pixel back to raw sensor coordinates
            u_raw = v_rot + 0.5
            v_raw = (w - 1 - u_rot) + 0.5
            ray_aria = cam_calib.unproject(np.array([u_raw, v_raw], dtype=np.float64))
            if ray_aria is not None:
                rx, ry, rz = ray_aria
                ray_cv = np.array([-ry, rx, rz], dtype=np.float32)
                norm = np.linalg.norm(ray_cv)
                if norm > 1e-6:
                    rays_distorted[v_rot, u_rot] = ray_cv / norm
    EXR_PARAMS = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF,
                  cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_ZIP]
    cv2.imwrite(str(out_path / "rays_distorted.exr"), rays_distorted, EXR_PARAMS)

def rotate_intrinsics_90cw(w, h, fx, fy, cx, cy):
    """Rotates camera intrinsics to account for a 90 deg CW image rotation."""
    return h, w, fy, fx, h - cy, cx

def main(args):
    root_path = Path(args.root_path)
    scene_path = root_path / args.scene_name

    out_dir = Path(args.output_dir) / args.scene_name
    for d in ["images", "images_distorted", "depth", "depth_distorted"]:
        (out_dir / d).mkdir(parents=True, exist_ok=True)

    rgb_files = sorted(list((scene_path / "rgb").glob("vignette*.jpg")))
    sample_img = cv2.imread(str(rgb_files[0]))
    h, w = sample_img.shape[:2]

    T_world_device_list = read_trajectory_file(scene_path / "trajectory.csv")
    cam_calib = get_ase_rgb_calibration(w)
    T_device_camera = cam_calib.get_transform_device_camera().to_matrix()

    # Matrix to transform from OpenCV Camera frame to Aria Camera frame
    R_aria_from_cv = np.array([
        [ 0,  1,  0,  0],
        [-1,  0,  0,  0],
        [ 0,  0,  1,  0],
        [ 0,  0,  0,  1]
    ], dtype=np.float64)

    # Pre-compute rays using sub-pixel precision
    generate_rays_distorted(cam_calib, w, h, out_dir)

    jobs = []
    # Process all frames for ASE as requested
    for rgb_file in rgb_files:
        idx = int(rgb_file.stem.replace("vignette", ""))
        name = f"{idx:07d}"

        # Compose final transform: World <- Device <- AriaCamera <- OpenCVCamera
        T_world_camera_cv = T_world_device_list[idx] @ T_device_camera @ R_aria_from_cv
        jobs.append((name, rgb_file, scene_path / "depth" / f"depth{name}.png", T_world_camera_cv))

    results_p, results_f = [], []
    with multiprocessing.Pool(processes=args.workers, initializer=init_worker, initargs=(w, h, out_dir)) as pool:
        for p, f in tqdm(pool.imap_unordered(process_frame, jobs), total=len(jobs), ncols=100):
            results_p.append(p); results_f.append(f)

    # -------------------------------------------------------
    # WAI Metadata Generation (Fisheye624 Parameters)
    # -------------------------------------------------------
    k = cam_calib.get_projection_params().tolist()

    p_calib = calibration.get_linear_camera_calibration(w, h, k[0])
    p_fx_r, p_fy_r = p_calib.get_focal_lengths()
    p_cx_r, p_cy_r = p_calib.get_principal_point()

    # Apply 90 CW Rotation to Intrinsics
    p_w, p_h, p_fx, p_fy, p_cx, p_cy = rotate_intrinsics_90cw(w, h, p_fx_r, p_fy_r, p_cx_r, p_cy_r)
    f_w, f_h, f_fx, f_fy, f_cx, f_cy = rotate_intrinsics_90cw(w, h, k[0], k[0], k[1], k[2])

    meta_shared = {
        "scene_name": args.scene_name, "dataset_name": "ase", "version": 0.1,
        "shared_intrinsics": True, "camera_convention": "opencv", "scale_type": "metric",
    }

    scene_meta = {**meta_shared, "camera_model": "PINHOLE", "fl_x": p_fx, "fl_y": p_fy, "cx": p_cx, "cy": p_cy, "w": p_w, "h": p_h,
        "frame_modalities": {"image": {"frame_key": "image", "format": "image"},
                             "depth": {"frame_key": "depth", "format": "depth"}},
        "frames": sorted(results_p, key=lambda x: x["frame_name"])
    }

    scene_meta_dist = {**meta_shared, "camera_model": "RAD_TAN_THIN_PRISM_FISHEYE", "fl_x": f_fx, "fl_y": f_fy, "cx": f_cx, "cy": f_cy, "w": f_w, "h": f_h,
        "k1": k[3], "k2": k[4], "k3": k[5], "k4": k[6], "k5": k[7], "k6": k[8], "p1": k[9], "p2": k[10], "s1": k[11], "s2": k[12], "s3": k[13], "s4": k[14],
        "frame_modalities": {"image_distorted": {"frame_key": "image_distorted", "format": "image"},
                             "depth_distorted": {"frame_key": "depth_distorted", "format": "depth"}},
        "frames": sorted(results_f, key=lambda x: x["frame_name"])
    }

    with open(out_dir / "scene_meta.json", "w") as f: json.dump(scene_meta, f, indent=2)
    with open(out_dir / "scene_meta_distorted.json", "w") as f: json.dump(scene_meta_dist, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--scene_name", type=str, required=True)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
