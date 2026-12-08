import argparse
import os
import sys
from pathlib import Path
import imageio
import numpy as np
from tqdm import tqdm
import cv2
try:
    import renderpy
except ImportError:
    print("renderpy not installed. Please install renderpy from https://github.com/liu115/renderpy")
    sys.exit(1)
from common.utils.colmap import read_model
from common.scene_release import ScannetppScene_Release
from common.utils.utils import load_yaml_munch
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
EXR_PARAMS = [
    cv2.IMWRITE_EXR_TYPE,
    cv2.IMWRITE_EXR_TYPE_HALF,
    cv2.IMWRITE_EXR_COMPRESSION,
    cv2.IMWRITE_EXR_COMPRESSION_ZIP,
]
io_executor = ThreadPoolExecutor(max_workers=4)

def save_depth(path, data):
    cv2.imwrite(str(path), data, EXR_PARAMS)

def main(args):
    cfg = load_yaml_munch(args.config_file)
    scene_ids = cfg.scene_ids
    if args.splits > 1:
        scene_ids = np.array_split(scene_ids, args.splits)[args.split]

    for scene_idx, scene_id in tqdm(enumerate(scene_ids), desc=f"Split [{args.split+1}/{args.splits}]", ncols=100):
        scene = ScannetppScene_Release(scene_id, data_root=Path(cfg.data_root) / "data")
        render_engine = renderpy.Render()
        render_engine.setupMesh(str(scene.scan_mesh_path))

        cameras, images, points3D = read_model(scene.dslr_colmap_dir, ".txt")
        assert len(cameras) == 1, "Multiple cameras not supported"
        camera = next(iter(cameras.values()))
        fx, fy, cx, cy = camera.params[:4]
        params = camera.params[4:]
        camera_model = camera.model
        render_engine.setupCamera(
            camera.height, camera.width,
            fx, fy, cx, cy,
            camera_model,
            params,  # [k1, k2, k3, k4] or [k1, k2, p1, p2]
        )

        # renderpy/src/opengl/opengl_semantic.h getFragmentShader/getFisheyeVertexShader
        # renderpy/src/render.h
        # renderpy/src/pybind.cpp
        depth_dir = Path(cfg.output_dir) / scene_id / "rendered_depth_distorted"
        depth_dir.mkdir(parents=True, exist_ok=True)

        ray_directions = []
        all_valid = False
        validity = np.full((camera.height, camera.width), False)

        pbar = tqdm(total=len(images), desc=f"[{args.split+1}/{args.splits}] Scene [{scene_idx+1}/{len(scene_ids)}] {scene_id}", ncols=100)
        print_freq = 100

        for step, (image_id, image) in enumerate(images.items()):
            _, ray_depth, _, camera_xyz = render_engine.renderAll(image.world_to_camera, 0.05, 20.0)  # [H, W] [H, W, 3]
            io_executor.submit(save_depth, depth_dir / f'{image.name.split(".")[0]}.exr', ray_depth.astype(np.float32))

            if not all_valid:
                invalid = camera_xyz[..., -1] <= 1e-6  # [H, W]
                ray_depth[invalid] = 1e-6  # [H, W]
                ray_direction = camera_xyz / ray_depth[..., None]  # [H, W, 3]
                ray_direction[invalid] = np.nan  # [H, W, 3]
                ray_directions.append(ray_direction)

                validity[~invalid] = True
                if (len(ray_directions) >= 10 and np.all(validity)) or step == len(images) - 1:
                    all_valid = True
                    ray_direction = np.nanmean(ray_directions, axis=0).astype(np.float32)  # [H, W, 3]
                    ray_direction = ray_direction / np.linalg.norm(ray_direction, axis=-1, keepdims=True)  # [H, W, 3]
                    cv2.imwrite(Path(cfg.output_dir) / scene_id / "rays_distorted.exr", ray_direction, EXR_PARAMS)
                    print(f"[{scene_id}] Ray directions calculated over {len(ray_directions)} images", flush=True)

            if (step + 1) % print_freq == 0 or step == len(images) - 1:
                pbar.update(print_freq if (step + 1) % print_freq == 0 else (step + 1) % print_freq)

        pbar.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config_file", help="Path to config file")
    p.add_argument("--splits", type=int, default=1, help="Total splits")
    p.add_argument("--split", type=int, default=0, help="Current split")
    args = p.parse_args()
    main(args)
