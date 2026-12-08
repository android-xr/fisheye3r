import os
import cv2
import numpy as np
from datasets.base.base_dataset import BaseDataset
from utils.wai.core import load_data, load_frame

PINHOLE_CAMS, FISHEYE_CAMS = (0, 1), (2, 3)
CAMERA_MODELS = ("PINHOLE", "PINHOLE", "OPENCV_FISHEYE", "OPENCV_FISHEYE")
EXPAND_RATIO = 20


class KITTI360WAI(BaseDataset):
    """
    KITTI-360 rig: perspective cameras 00/01 and MEI fisheye cameras 02/03, frames "{timestamp}_{camera}" (every timestamp
    has all 4 cameras), Euclidean depth, and one map of fisheye ray directions per camera ({ROOT}/rays_distorted_{camera}.exr).
    Views are drawn from a temporal window around a random anchor timestamp, with cameras selected by camera_ratios:
        (1, 0, 0): one perspective camera (00 or 01) at num_views timestamps, or both at num_views // 2 timestamps
        (0, 1, 0): one fisheye camera (02 or 03) at num_views timestamps
        (0.5, 0.5, 0): mixed cameras (02, 03, one perspective camera) at num_views // 3 timestamps, plus remainder views
    """

    def __init__(self, *args, **kwargs):
        super().__init__(
            dataset_name="kitti360",
            is_metric_scale=True,
            is_synthetic=False,
            *args,
            **kwargs,
        )
        assert self.camera_model == "FISHEYE" and self.camera_ratios[2] == 0, "KITTI-360 has perspective and fisheye cameras only"
        assert not self.principal_point_centered
        self._rays = {cam: cv2.imread(os.path.join(self.ROOT, f"rays_distorted_{cam:02d}.exr"), cv2.IMREAD_UNCHANGED) for cam in FISHEYE_CAMS}  # [H, W, 3]
        assert all(rays is not None for rays in self._rays.values()), f"Missing ray directions in {self.ROOT}"
        self._scene_cache = {}

    def _load_scene(self, scene_name):
        """Scene meta and [num_timestamps, 4] frame indices per camera; cached since scene_meta.json files are up to 55 MB."""
        if scene_name not in self._scene_cache:
            scene_meta = load_data(os.path.join(self.ROOT, scene_name, "scene_meta.json"), "scene_meta")
            timestamps, cams = np.array([frame["frame_name"].split("_") for frame in scene_meta["frames"]], dtype=int).T
            _, positions = np.unique(timestamps, return_inverse=True)
            frame_table = np.full((positions.max() + 1, len(CAMERA_MODELS)), -1)
            frame_table[positions, cams] = np.arange(len(cams))
            assert (frame_table >= 0).all(), f"Every timestamp of {scene_name} must have all {len(CAMERA_MODELS)} cameras"
            self._scene_cache[scene_name] = scene_meta, frame_table
        return self._scene_cache[scene_name]

    def _sample_positions(self, num_timestamps, num_positions):
        """Random anchor position followed by num_positions - 1 distinct other positions of its window (repeated if it is too small)."""
        anchor = int(self._rng.integers(num_timestamps))
        expand = int(num_positions * EXPAND_RATIO / 2)
        window = np.arange(max(0, anchor - expand), min(num_timestamps, anchor + expand))
        others = window[window != anchor]
        return [anchor, *self._rng.choice(others, size=num_positions - 1, replace=len(others) < num_positions - 1)], window

    def _sample_unused_positions(self, window, positions, size):
        """`size` distinct positions of the window outside `positions` (from the whole window if too few remain)."""
        pool = np.setdiff1d(window, positions)
        pool = pool if len(pool) >= size else window
        return self._rng.choice(pool, size=size, replace=len(pool) < size)

    def _sample_frames(self, num_timestamps, num_views):
        """(timestamp position, camera) of each view, in random order."""
        ratio_pinhole, ratio_fisheye, _ = self.camera_ratios
        if ratio_pinhole == 0 or (ratio_fisheye == 0 and (num_views < 2 or self._rng.uniform() < 0.5)):
            # A single camera: fisheye 02/03, or perspective 00/01
            cam = self._rng.choice(FISHEYE_CAMS if ratio_pinhole == 0 else PINHOLE_CAMS)
            frames = [(position, cam) for position in self._sample_positions(num_timestamps, num_views)[0]]
        elif ratio_fisheye == 0:
            # Both perspective cameras at num_views // 2 timestamps (+ one perspective view at another timestamp)
            positions, window = self._sample_positions(num_timestamps, num_views // 2)
            frames = [(position, cam) for position in positions for cam in PINHOLE_CAMS]
            frames += [(position, self._rng.choice(PINHOLE_CAMS)) for position in self._sample_unused_positions(window, positions, num_views % 2)]
        elif num_views < 3:
            # One perspective and one fisheye view (a random camera for a single view)
            positions, _ = self._sample_positions(num_timestamps, num_views)
            cams = [self._rng.integers(len(CAMERA_MODELS))] if num_views == 1 else self._rng.permutation([self._rng.choice(PINHOLE_CAMS), self._rng.choice(FISHEYE_CAMS)])
            frames = list(zip(positions, cams))
        else:
            # Cameras (02, 03, one perspective camera) at num_views // 3 timestamps; remainder views at other timestamps of
            # the window with the same cameras, never both fisheye cameras
            pinhole_cam = self._rng.choice(PINHOLE_CAMS)
            positions, window = self._sample_positions(num_timestamps, num_views // 3)
            frames = [(position, cam) for position in positions for cam in (*FISHEYE_CAMS, pinhole_cam)]
            extra_cams = []
            if num_views % 3 == 1:
                extra_cams = [self._rng.choice((*FISHEYE_CAMS, pinhole_cam))]
            elif num_views % 3 == 2:
                extra_cams = [(pinhole_cam, 2), (pinhole_cam, 3), (2, pinhole_cam), (3, pinhole_cam), (pinhole_cam, pinhole_cam)][self._rng.integers(5)]
            frames += list(zip(self._sample_unused_positions(window, positions, len(extra_cams)), extra_cams))
        return [(int(frames[i][0]), int(frames[i][1])) for i in self._rng.permutation(num_views)]

    def _pad_to_aspect_ratio(self, image, depthmap, intrinsics, resolution):
        """Zero-pad (depth 0 = invalid) the top and bottom of a wide frame to the aspect ratio of resolution."""
        H, W = depthmap.shape
        pad = round(W * resolution[1] / resolution[0]) - H
        top = pad // 2
        intrinsics = intrinsics.copy()
        intrinsics[1, 2] += top
        return np.pad(image, ((top, pad - top), (0, 0), (0, 0))), np.pad(depthmap, ((top, pad - top), (0, 0))), intrinsics

    def _get_views_from_fisheye(self, idx, num_views_to_sample, resolution):
        scene_name = self.scenes[idx]
        scene_root = os.path.join(self.ROOT, scene_name)
        scene_meta, frame_table = self._load_scene(scene_name)

        views = []
        for position, cam in self._sample_frames(len(frame_table), num_views_to_sample):
            frame_name = scene_meta["frames"][frame_table[position, cam]]["frame_name"]
            view_data = load_frame(scene_root, frame_name, modalities=["image", "depth"], scene_meta=scene_meta)
            image = (view_data["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # [H, W, 3] ∈ [0, 255]
            depth = np.nan_to_num(view_data["depth"].numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)  # [H, W] Euclidean depth
            extrinsics = view_data["extrinsics"].numpy().astype(np.float32)  # [4, 4]

            camera_model = CAMERA_MODELS[cam]
            if camera_model == "PINHOLE":
                intrinsics = view_data["intrinsics"].numpy().astype(np.float32)  # [3, 3]
                H, W = depth.shape
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                x, y = (u - intrinsics[0, 2]) / intrinsics[0, 0], (v - intrinsics[1, 2]) / intrinsics[1, 1]  # [H, W], [H, W]
                depthmap = (depth / np.sqrt(1 + x**2 + y**2)).astype(np.float32)  # [H, W] Euclidean -> z-depth
                if W * resolution[1] > H * resolution[0] and (self.split != "train" or self._rng.uniform() < 0.5):
                    image, depthmap, intrinsics = self._pad_to_aspect_ratio(image, depthmap, intrinsics, resolution)
                image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depthmap,
                    intrinsics=intrinsics,
                )
                H, W = depthmap.shape  # [H, W]
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                pts3d_cam, depth_along_ray, ray_directions_cam = self._compute_dense_geometry(intrinsics, u, v, depthmap)
            else:
                image, depth_along_ray, _, [ray_directions_cam] = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depth,
                    intrinsics=None,
                    additional_quantities=[self._rays[cam]],
                )
                depth_along_ray = depth_along_ray[..., None]  # [H, W, 1]
                pts3d_cam = depth_along_ray * ray_directions_cam  # [H, W, 3]
                depthmap = pts3d_cam[..., -1]  # [H, W]

            view = dict(
                dataset=self.dataset_name,
                label=scene_name,
                instance=os.path.join("images", frame_name),
                camera_model=camera_model,
                camera_pose=extrinsics,  # [4, 4]
            )
            view["view_perspective" if camera_model == "PINHOLE" else "view_fisheye"] = dict(
                img=image,  # PIL.Image
                depthmap=depthmap,  # [H, W]
                depth_along_ray=depth_along_ray,  # [H, W, 1]
                ray_directions_cam=ray_directions_cam,  # [H, W, 3]
                pts3d_cam=pts3d_cam,  # [H, W, 3]
            )
            views.append(view)

        return views
