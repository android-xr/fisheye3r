import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import cv2
import json
import argparse
import multiprocessing
from pathlib import Path
from tqdm import tqdm


CAMERA_PARAMS = {
    0: {
        "camera_model": "PINHOLE",
        "camera_name": "image_00",
        "image_width": 1408, "image_height": 376,
        "fl_x": 552.554261, "fl_y": 552.554261,
        "cx": 682.049453, "cy": 238.769549,
        "R_rect": [0.999974, -0.007141, -0.000089,
                    0.007141,  0.999969, -0.003247,
                    0.000112,  0.003247,  0.999995],
        "sub_dir": "data_rect",
    },
    1: {
        "camera_model": "PINHOLE",
        "camera_name": "image_01",
        "image_width": 1408, "image_height": 376,
        "fl_x": 552.554261, "fl_y": 552.554261,
        "cx": 682.049453, "cy": 238.769549,
        "R_rect": [0.999778, -0.012115,  0.017222,
                    0.012059,  0.999922,  0.003351,
                   -0.017261, -0.003143,  0.999846],
        "sub_dir": "data_rect",
    },
    2: {
        "camera_model": "MEI",
        "camera_name": "image_02",
        "image_width": 1400, "image_height": 1400,
        "xi": 2.2134047507854890e+00,
        "k1": 1.6798235660113681e-02, "k2": 1.6548773243373522e+00,
        "p1": 4.2223943394772046e-04, "p2": 4.2462134260997584e-04,
        "gamma1": 1.3363220825849971e+03, "gamma2": 1.3357883350012958e+03,
        "u0": 7.1694323510126321e+02, "v0": 7.0576498308221585e+02,
        "sub_dir": "data_rgb",
    },
    3: {
        "camera_model": "MEI",
        "camera_name": "image_03",
        "image_width": 1400, "image_height": 1400,
        "xi": 2.5535139132482758e+00,
        "k1": 4.9370396274089505e-02, "k2": 4.5068455478645308e+00,
        "p1": 1.3477698472982495e-03, "p2": -7.0340482615055284e-04,
        "gamma1": 1.4854388981875156e+03, "gamma2": 1.4849477411748708e+03,
        "u0": 6.9888316784030962e+02, "v0": 6.9814541887723055e+02,
        "sub_dir": "data_rgb",
    },
}

SEQUENCES = [0, 2, 3, 4, 5, 6, 7, 9, 10]
CAMS = [0, 1, 2, 3]

EXR_PARAMS = [
    cv2.IMWRITE_EXR_TYPE,
    cv2.IMWRITE_EXR_TYPE_HALF,
    cv2.IMWRITE_EXR_COMPRESSION,
    cv2.IMWRITE_EXR_COMPRESSION_ZIP,
]


def load_calib_cam_to_pose(calib_path):
    """Load camera-to-IMU transforms for all 4 cameras."""
    cam2imu = {}
    with open(calib_path, 'r') as f:
        for line in f:
            for cam_name in ['image_00', 'image_01', 'image_02', 'image_03']:
                if line.startswith(cam_name):
                    vals = [float(x) for x in line.strip().split(':')[1].split()]
                    mat = np.array(vals).reshape(3, 4)
                    cam2imu[cam_name] = np.vstack((mat, [0, 0, 0, 1]))
    return cam2imu


def load_imu2world(pose_path):
    """Load IMU-to-world poses. Returns dict: frame_id -> 4x4 matrix."""
    poses_data = np.loadtxt(pose_path)
    imu2world = {}
    for row in poses_data:
        frame = int(row[0])
        mat = row[1:].reshape(3, 4)
        imu2world[frame] = np.vstack((mat, [0, 0, 0, 1]))
    return imu2world


def get_cam2world_poses(root_dir, seq):
    """Compute cam2world for all 4 cameras, for all frames in a sequence.

    Returns dict: cam_id -> {frame_id -> 4x4 cam2world}.

    For fisheye (cam 2, 3):
        cam2world = imu2world @ cam2imu

    For rectified perspective (cam 0, 1):
        cam2world = imu2world @ cam2imu @ inv(R_rect)
        (R_rect rotates unrectified -> rectified, so inv(R_rect) goes rectified -> unrectified)
    """
    calib_path = Path(root_dir) / 'calibration' / 'calib_cam_to_pose.txt'
    pose_path = Path(root_dir) / 'data_poses' / f'2013_05_28_drive_{seq:04}_sync' / 'poses.txt'

    cam2imu = load_calib_cam_to_pose(str(calib_path))
    imu2world = load_imu2world(str(pose_path))

    all_poses = {}
    for cam_id in CAMS:
        cam_name = f'image_{cam_id:02}'
        cam2imu_mat = cam2imu[cam_name]

        if cam_id in [0, 1]:
            R_rect_3x3 = np.array(CAMERA_PARAMS[cam_id]['R_rect']).reshape(3, 3)
            R_rect = np.eye(4)
            R_rect[:3, :3] = R_rect_3x3
            cam2imu_rect = cam2imu_mat @ np.linalg.inv(R_rect)
        else:
            cam2imu_rect = cam2imu_mat

        cam_poses = {}
        for frame, imu2w in imu2world.items():
            cam_poses[frame] = imu2w @ cam2imu_rect
        all_poses[cam_id] = cam_poses

    return all_poses


# Per-worker globals
g_in_dir = None
g_out_dir = None
g_all_poses = None
g_seq = None


def init_worker(in_dir, out_dir, all_poses, seq):
    global g_in_dir, g_out_dir, g_all_poses, g_seq
    g_in_dir = Path(in_dir)
    g_out_dir = Path(out_dir)
    g_all_poses = all_poses
    g_seq = seq


def process_frame(args):
    frame_id, cam_id = args
    frame_name = f"{frame_id:010}_{cam_id:02}"
    c2w = g_all_poses[cam_id][frame_id]
    cam_p = CAMERA_PARAMS[cam_id]

    base_path = g_in_dir / "data_2d_raw" / f"2013_05_28_drive_{g_seq:04}_sync" / f"image_{cam_id:02}"
    img_path = base_path / cam_p["sub_dir"] / f"{frame_id:010}.png"
    depth_path = base_path / "depth_euclidean" / f"{frame_id:010}.png"

    img = cv2.imread(str(img_path))
    cv2.imwrite(str(g_out_dir / "images" / f"{frame_name}.jpg"), img)

    depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
    depth_float = depth_raw.astype(np.float32) / 256.0
    cv2.imwrite(str(g_out_dir / "depth" / f"{frame_name}.exr"), depth_float, EXR_PARAMS)

    frame_meta = {
        "frame_name": frame_name,
        "image": f"images/{frame_name}.jpg",
        "file_path": f"images/{frame_name}.jpg",
        "depth": f"depth/{frame_name}.exr",
        "transform_matrix": c2w.tolist(),
        "camera_model": cam_p["camera_model"],
        "w": cam_p["image_width"],
        "h": cam_p["image_height"],
    }

    if cam_p["camera_model"] == "PINHOLE":
        frame_meta.update({
            "fl_x": cam_p["fl_x"], "fl_y": cam_p["fl_y"],
            "cx": cam_p["cx"], "cy": cam_p["cy"],
        })
    elif cam_p["camera_model"] == "MEI":
        frame_meta.update({
            "xi": cam_p["xi"],
            "gamma1": cam_p["gamma1"], "gamma2": cam_p["gamma2"],
            "u0": cam_p["u0"], "v0": cam_p["v0"],
            "k1": cam_p["k1"], "k2": cam_p["k2"],
            "p1": cam_p["p1"], "p2": cam_p["p2"],
        })

    return frame_meta


def main(args):
    in_dir = Path(args.root_path)
    out_dir = Path(args.output_dir)

    for seq in SEQUENCES:
        scene_name = f"{seq:04}"
        scene_out_dir = out_dir / scene_name
        print(f"Processing Sequence: {scene_name}")

        for d in ["images", "depth"]:
            (scene_out_dir / d).mkdir(parents=True, exist_ok=True)

        all_poses = get_cam2world_poses(in_dir, seq)
        base_path = in_dir / "data_2d_raw" / f"2013_05_28_drive_{seq:04}_sync"
        valid_frames = [
            frame_id
            for frame_id in sorted(all_poses[CAMS[0]].keys())
            if all(
                (base_path / f"image_{cam_id:02}" / CAMERA_PARAMS[cam_id]["sub_dir"] / f"{frame_id:010}.png").exists()
                and (base_path / f"image_{cam_id:02}" / "depth_euclidean" / f"{frame_id:010}.png").exists()
                for cam_id in CAMS
            )
        ]
        work_items = [(frame_id, cam_id) for frame_id in valid_frames for cam_id in CAMS]

        frames_meta = []
        with multiprocessing.Pool(processes=args.num_workers, initializer=init_worker, initargs=(in_dir, scene_out_dir, all_poses, seq)) as pool:
            for res in tqdm(pool.imap_unordered(process_frame, work_items), total=len(work_items), ncols=100, desc=scene_name):
                frames_meta.append(res)
        assert len(frames_meta) > 0

        scene_meta = {
            "scene_name": scene_name,
            "dataset_name": "kitti360",
            "version": 0.1,
            "shared_intrinsics": False,
            "camera_convention": "opencv",
            "scale_type": "metric",
            "frame_modalities": {"image": {"frame_key": "image", "format": "image"}, "depth": {"frame_key": "depth", "format": "depth"}},
            "frames": sorted(frames_meta, key=lambda x: x["frame_name"]),
        }
        with open(scene_out_dir / "scene_meta.json", "w") as f:
            json.dump(scene_meta, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    main(parser.parse_args())
