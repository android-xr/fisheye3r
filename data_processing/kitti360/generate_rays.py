import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import cv2
from pathlib import Path
import argparse


CAMERA_PARAMS = {
    2: {
        "model_type": "MEI", "camera_name": "image_02", "image_width": 1400, "image_height": 1400,
        "xi": 2.2134047507854890e+00,
        "k1": 1.6798235660113681e-02, "k2": 1.6548773243373522e+00,
        "p1": 4.2223943394772046e-04, "p2": 4.2462134260997584e-04,
        "gamma1": 1.3363220825849971e+03, "gamma2": 1.3357883350012958e+03,
        "u0": 7.1694323510126321e+02, "v0": 7.0576498308221585e+02,
    },
    3: {
        "model_type": "MEI", "camera_name": "image_03", "image_width": 1400, "image_height": 1400,
        "xi": 2.5535139132482758e+00,
        "k1": 4.9370396274089505e-02, "k2": 4.5068455478645308e+00,
        "p1": 1.3477698472982495e-03, "p2": -7.0340482615055284e-04,
        "gamma1": 1.4854388981875156e+03, "gamma2": 1.4849477411748708e+03,
        "u0": 6.9888316784030962e+02, "v0": 6.9814541887723055e+02,
    }
}

EXR_PARAMS = [
    cv2.IMWRITE_EXR_TYPE,
    cv2.IMWRITE_EXR_TYPE_HALF,
    cv2.IMWRITE_EXR_COMPRESSION,
    cv2.IMWRITE_EXR_COMPRESSION_ZIP,
]

def generate_rays_distorted(out_dir, cam_id):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = CAMERA_PARAMS[cam_id]
    W, H = camera['image_width'], camera['image_height']
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pixels = np.stack((u, v), axis=-1).astype(np.float32).reshape(-1, 1, 2) + 0.5

    D = np.array([camera['k1'], camera['k2'], camera['p1'], camera['p2']], dtype=np.float32)
    K = np.array([
        [camera['gamma1'], 0, camera['u0']],
        [0, camera['gamma2'], camera['v0']],
        [0, 0, 1]
    ], dtype=np.float32)
    xi = camera['xi']

    undistorted = cv2.undistortPoints(pixels, K, D)
    x = undistorted[:, 0, 0]
    y = undistorted[:, 0, 1]
    r2 = x ** 2 + y ** 2
    discriminant = 1 + (1 - xi ** 2) * r2
    valid_mask = discriminant >= 0
    discriminant = np.maximum(discriminant, 0)
    Z = (-xi * r2 + np.sqrt(discriminant)) / (r2 + 1)
    X = x * (Z + xi)
    Y = y * (Z + xi)

    rays = np.stack((X, Y, Z), axis=-1)
    norm = np.linalg.norm(rays, axis=-1, keepdims=True)
    safe_norm = np.where(norm > 1e-6, norm, 1.0)
    unit_rays = rays / safe_norm
    unit_rays[~valid_mask] = 0.0
    unit_rays = unit_rays.reshape(H, W, 3).astype(np.float32)
    cv2.imwrite(str(out_dir / f"rays_distorted_{cam_id:02}.exr"), unit_rays, EXR_PARAMS)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    for cam_id in [2, 3]:
        generate_rays_distorted(args.output_dir, cam_id)
