from typing import List, Tuple, Union
import numpy as np
import torch
import torchvision.transforms as tvf
from scipy.spatial.transform import Rotation
from datasets.base.easy_dataset import EasyDataset
from utils.cropping import (
    ImageList,
    bbox_from_intrinsics_in_out,
    camera_matrix_of_crop,
    crop_image_and_other_optional_info,
    rescale_image_and_other_optional_info,
)
from utils.geometry import (
    depthmap_to_camera_coordinates,
    get_absolute_pointmaps_and_rays_info,
)
from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
import os, cv2
from utils.wai.core import load_data, load_frame
from concurrent.futures import ThreadPoolExecutor


class BaseDataset(EasyDataset):
    def __init__(
        self,
        num_views: int,
        dataset_name: str,
        camera_model: str,
        camera_ratios: Tuple[float, float, float],
        is_metric_scale: bool,
        is_synthetic: bool,
        variable_num_views: bool = False,
        split: str = None,
        covisibility_thres: float = None,
        resolution: Union[int, Tuple[int, int], List[Tuple[int, int]]] = None,
        principal_point_centered: bool = False,
        transform: str = None,
        data_norm_type: str = None,
        aug_crop: int = 0,
        seed: int = None,
        max_num_retries: int = 5,
        root_data_dir: str = None,
        dataset_metadata_dir: str = None,
    ):
        self.num_views = num_views
        self.variable_num_views = variable_num_views
        self.num_views_min = 2
        self.split = split
        self.covisibility_thres = covisibility_thres
        self._set_resolutions(resolution)
        self.principal_point_centered = principal_point_centered

        # Update the number of views if necessary and make it a list if variable_num_views is True
        if self.variable_num_views and self.num_views > self.num_views_min:
            self.num_views = list(range(self.num_views_min, self.num_views + 1))

        # Initialize the image normalization type
        if data_norm_type in IMAGE_NORMALIZATION_DICT.keys():
            self.data_norm_type = data_norm_type
            image_norm = IMAGE_NORMALIZATION_DICT[data_norm_type]
            ImgNorm = tvf.Compose(
                [
                    tvf.ToTensor(),
                    tvf.Normalize(mean=image_norm.mean, std=image_norm.std),
                ]
            )
        elif data_norm_type == "identity":
            self.data_norm_type = data_norm_type
            ImgNorm = tvf.Compose([tvf.ToTensor()])
        else:
            raise ValueError(
                f"Unknown data_norm_type: {data_norm_type}. Available options: identity or {list(IMAGE_NORMALIZATION_DICT.keys())}"
            )

        # Initialize torchvision transforms
        if transform == "imgnorm":
            self.transform = ImgNorm
        elif transform == "colorjitter":
            self.transform = tvf.Compose([tvf.ColorJitter(0.5, 0.5, 0.5, 0.1), ImgNorm])
        elif transform == "colorjitter+grayscale+gaublur":
            self.transform = tvf.Compose(
                [
                    tvf.RandomApply([tvf.ColorJitter(0.3, 0.4, 0.2, 0.1)], p=0.75),
                    tvf.RandomGrayscale(p=0.05),
                    tvf.RandomApply([tvf.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05),
                    ImgNorm,
                ]
            )
        else:
            raise ValueError(
                'Unknown transform. Available options: "imgnorm", "colorjitter", "colorjitter+grayscale+gaublur"'
            )

        # Initialize the augmentation parameters
        self.aug_crop = aug_crop

        # Initialize the seed for the random number generator
        self.seed = seed
        self._seed_offset = 0

        # Initialize the maximum number of retries for loading a different sample from the dataset, if the first idx fails
        self.max_num_retries = max_num_retries

        # Initialize the dataset type flags
        self.is_metric_scale = is_metric_scale
        self.is_synthetic = is_synthetic

        self.ROOT = os.path.join(root_data_dir, dataset_name)
        self.dataset_metadata_dir = dataset_metadata_dir
        self.totensor = tvf.ToTensor()
        self.dataset_name = dataset_name
        self.camera_model = camera_model
        self.camera_ratios = [ratio / sum(camera_ratios) for ratio in camera_ratios]
        self._load_data()

    def _load_data(self):
        split_file = os.path.join(self.dataset_metadata_dir, f"{self.dataset_name}_{self.split}.npy")
        assert os.path.isfile(split_file), f"Split file missing: {split_file}"
        split_scenes = np.load(split_file, allow_pickle=True).tolist()
        with ThreadPoolExecutor(max_workers=64) as executor:
            present = list(executor.map(lambda scene: os.path.exists(os.path.join(self.ROOT, scene)), split_scenes))
        self.scenes = [scene for scene, is_present in zip(split_scenes, present) if is_present]
        self.num_of_scenes = len(self.scenes)

    def __len__(self):
        "Length of the dataset is determined by the number of scenes in the dataset split"
        return self.num_of_scenes

    def get_stats(self):
        "Get the number of scenes in the dataset split"
        return f"{self.num_of_scenes} scenes"

    def __repr__(self):
        resolutions_str = "[" + ";".join(f"{w}x{h}" for w, h in self._resolutions) + "]"
        return (
            f"""{type(self).__name__}({self.get_stats()},
            {self.num_views=}
            {self.split=},
            {self.seed=},
            resolutions={resolutions_str},
            {self.transform=})""".replace("self.", "")
            .replace("\n", "")
            .replace("   ", "")
        )

    def _get_views(self, idx, num_views_to_sample, resolution):
        if self.camera_model == "PERSPECTIVE":
            return self._get_views_from_perspective(idx, num_views_to_sample, resolution)
        if self.camera_model == "FISHEYE":
            return self._get_views_from_fisheye(idx, num_views_to_sample, resolution)
        raise NotImplementedError(f"Unknown camera model: {self.camera_model}")

    def _set_seed_offset(self, idx):
        """
        Set the seed offset. This is directly added to self.seed when setting the random seed.
        """
        self._seed_offset = idx

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"

        if isinstance(resolutions, int):
            resolutions = [resolutions]
        elif isinstance(resolutions, tuple):
            resolutions = [resolutions]
        elif isinstance(resolutions, list):
            assert all(isinstance(res, tuple) for res in resolutions), (
                f"Bad type for {resolutions=}, should be int or tuple of ints or list of tuples of ints"
            )
        else:
            raise ValueError(
                f"Bad type for {resolutions=}, should be int or tuple of ints or list of tuples of ints"
            )

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), (
                f"Bad type for {width=} {type(width)=}, should be int"
            )
            assert isinstance(height, int), (
                f"Bad type for {height=} {type(height)=}, should be int"
            )
            self._resolutions.append((width, height))

    def _crop_resize_if_necessary(
        self,
        image,
        resolution,
        depthmap,
        intrinsics,
        additional_quantities=None,
    ):
        """
        Process an image by downsampling and cropping as needed to match the target resolution.

        This method performs the following operations:
        1. Converts the image to PIL.Image if necessary
        2. Crops the image centered on the principal point if requested
        3. Downsamples the image using high-quality Lanczos filtering
        4. Performs final cropping to match the target resolution

        Args:
            image (numpy.ndarray or PIL.Image.Image): Input image to be processed
            resolution (tuple): Target resolution as (width, height)
            depthmap (numpy.ndarray): Depth map corresponding to the image
            intrinsics (numpy.ndarray): Camera intrinsics matrix (3x3)
            additional_quantities (dict, optional): Additional image-related data to be processed
                                                   alongside the main image with nearest interpolation. Defaults to None.

        Returns:
            tuple: Processed image, depthmap, and updated intrinsics matrix.
                  If additional_quantities is provided, it returns those as well.
        """
        image = ImageList(image).to_pil()

        # Cropping centered on the principal point if necessary
        if self.principal_point_centered and intrinsics is not None:
            W, H = ImageList(image).size
            cx, cy = intrinsics[:2, 2].round().astype(int)
            if cx < 0 or cx >= W or cy < 0 or cy >= H:
                # Skip centered cropping if principal point is outside image bounds
                pass
            else:
                min_margin_x = min(cx, W - cx)
                min_margin_y = min(cy, H - cy)
                left, top = cx - min_margin_x, cy - min_margin_y
                right, bottom = cx + min_margin_x, cy + min_margin_y
                crop_bbox = (left, top, right, bottom)
                # Only perform the centered crop if the crop_bbox is larger than the target resolution
                crop_width = right - left
                crop_height = bottom - top
                if crop_width > resolution[0] and crop_height > resolution[1]:
                    image, depthmap, intrinsics, additional_quantities = (
                        crop_image_and_other_optional_info(
                            image=image,
                            crop_bbox=crop_bbox,
                            depthmap=depthmap,
                            camera_intrinsics=intrinsics,
                            additional_quantities=additional_quantities,
                        )
                    )

        # Get the target resolution for re-scaling
        target_rescale_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_rescale_resolution += self._rng.integers(0, self.aug_crop)

        # High-quality Lanczos down-scaling if necessary
        image, depthmap, intrinsics, additional_quantities = (
            rescale_image_and_other_optional_info(
                image=image,
                output_resolution=target_rescale_resolution,
                depthmap=depthmap,
                camera_intrinsics=intrinsics,
                additional_quantities_to_be_resized_with_nearest=additional_quantities,
            )
        )

        # Actual cropping (if necessary)
        if intrinsics is not None:
            new_intrinsics = camera_matrix_of_crop(
                input_camera_matrix=intrinsics,
                input_resolution=ImageList(image).size,
                output_resolution=resolution,
                offset_factor=0.5,
            )
            crop_bbox = bbox_from_intrinsics_in_out(
                input_camera_matrix=intrinsics,
                output_camera_matrix=new_intrinsics,
                output_resolution=resolution,
            )
        else:
            new_intrinsics = None
            w, h = ImageList(image).size
            target_w, target_h = resolution
            left = (w - target_w) // 2
            top = (h - target_h) // 2
            right = left + target_w
            bottom = top + target_h
            crop_bbox = (left, top, right, bottom)

        image, depthmap, new_intrinsics, additional_quantities = (
            crop_image_and_other_optional_info(
                image=image,
                crop_bbox=crop_bbox,
                depthmap=depthmap,
                camera_intrinsics=intrinsics,
                additional_quantities=additional_quantities,
            )
        )

        # Return the output
        if additional_quantities is not None:
            return image, depthmap, new_intrinsics, additional_quantities
        else:
            return image, depthmap, new_intrinsics

    def _random_walk_sampling(
        self,
        scene_pairwise_covisibility,
        num_of_samples,
        max_retries=4,
        use_bidirectional_covis=True,
    ):
        """
        Randomly samples S indices from an N x N covisibility matrix by forming adjacency edges such that the resulting subgraph (given by the indices) is connected.
        If the current node has no new unvisited neighbors, backtracking occurs.
        Retries with different starting indices if the desired number of samples is not reached, excluding previously visited components.

        Args:
            scene_pairwise_covisibility : np.ndarray (mmap)
                N x N covisibility matrix for the scene, where N is the number of views in the scene.
            num_of_samples : int
                The desired number of nodes to sample (num_of_samples < N).
            max_retries : int
                The maximum number of retries with different starting indices.
            use_bidirectional_covis : bool
                Whether to compute bidirectional covisibility by averaging row and column values.
                If False, uses only row access (faster for large memory-mapped arrays).
                Defaults to True.

        Returns:
            np.ndarray
                An array of sampled indices forming a connected subgraph.
        """
        excluded_nodes = set()
        best_walk = []  # To keep track of the best walk found
        for _ in range(max_retries):
            visited = set()
            walk = []  # List to store the random walk sampling order
            stack = []  # Stack for backtracking

            # Choose a random starting index that is not in the excluded set
            all_nodes = set(range(len(scene_pairwise_covisibility)))
            available_nodes = list(all_nodes - excluded_nodes)
            if not available_nodes:
                break  # No more nodes to try
            start = self._rng.choice(available_nodes)
            walk.append(start)
            visited.add(start)
            stack.append(start)

            # Continue until we have sampled S indices or all expandable nodes are exhausted
            while len(walk) < num_of_samples and stack:
                current = stack[-1]
                # Get the pairwise covisibility for the current node
                if use_bidirectional_covis:
                    # Use bidirectional covisibility (slower for large memory-mapped arrays)
                    pairwise_covisibility = (
                        scene_pairwise_covisibility[current, :]
                        + scene_pairwise_covisibility[:, current].T
                    ) / 2
                else:
                    # Use only row access (faster for large memory-mapped arrays)
                    pairwise_covisibility = scene_pairwise_covisibility[current, :]
                # Normalize the covisibility using self covisibility
                pairwise_covisibility = pairwise_covisibility / (
                    pairwise_covisibility[current] + 1e-8
                )
                # Assign overlap score of zero to self-pairs
                pairwise_covisibility[current] = 0
                # Threshold the covisibility to get adjacency list for the current node
                adjacency_list_for_current = (
                    pairwise_covisibility > self.covisibility_thres
                ).astype(int)
                adjacency_list_for_current = np.flatnonzero(adjacency_list_for_current)
                # Get all unvisited neighbors
                candidates = [
                    idx for idx in adjacency_list_for_current if idx not in visited
                ]  # Remove visited nodes
                if candidates:
                    # Randomly select one of the unvisited overlapping neighbors
                    next_node = self._rng.choice(candidates)
                    walk.append(next_node)
                    visited.add(next_node)
                    stack.append(next_node)
                else:
                    # If no unvisited neighbor is available, backtrack
                    stack.pop()

            # Update the best walk if the current walk is larger
            if len(walk) > len(best_walk):
                best_walk = walk

            # If we have enough samples, return the result
            if len(walk) >= num_of_samples:
                return np.array(walk)

            # Add all visited nodes to the excluded set
            excluded_nodes.update(visited)

        # If all retries are exhausted and we still don't have enough samples, return the best walk found
        return np.array(best_walk)

    def _sample_view_indices(self, scene_root, num_views_in_scene, num_views_to_sample):
        if num_views_to_sample == num_views_in_scene:
            # Select all views in the scene
            view_indices = self._rng.permutation(num_views_in_scene)
        elif num_views_to_sample > num_views_in_scene:
            # Select all views in the scene and repeat them to get the desired number of views
            view_indices = self._rng.choice(
                num_views_in_scene, size=num_views_to_sample, replace=True
            )
        elif num_views_to_sample == 1:
            # Sample a random view in the scene
            view_indices = np.array([int(self._rng.integers(0, num_views_in_scene))])
        else:
            # Select a subset of single component connected views in the scene using random walk sampling
            assert os.path.exists(os.path.join(scene_root, "covisibility")), f"Missing covisibility in {scene_root}"
            covisibility_version_key = "v0"
            covisibility_map_dir = os.path.join(scene_root, "covisibility", covisibility_version_key)
            covisibility_map_name = next(f for f in os.listdir(covisibility_map_dir) if f.endswith(".npy"))
            covisibility_map_path = os.path.join(scene_root, "covisibility", covisibility_version_key, covisibility_map_name)
            scene_pairwise_covisibility = load_data(covisibility_map_path, "mmap")
            view_indices = self._random_walk_sampling(
                scene_pairwise_covisibility,
                num_views_to_sample,
                use_bidirectional_covis=True,
            )
            # If the required num of views can't be obtained even with 4 retries, repeat existing indices to get the desired number of views
            if len(view_indices) < num_views_to_sample:
                view_indices = self._rng.choice(
                    view_indices, size=num_views_to_sample, replace=True
                )

        return view_indices

    def _getitem_fn(self, idx):
        if isinstance(idx, tuple):
            # The idx is a tuple if specifying the aspect-ratio or/and the number of views
            if isinstance(self.num_views, int):
                idx, ar_idx = idx
            else:
                idx, ar_idx, num_views_to_sample_idx = idx
        else:
            assert len(self._resolutions) == 1
            assert isinstance(self.num_views, int)
            ar_idx = 0

        # Setup the rng
        if self.seed:  # reseed for each _getitem_fn
            # Leads to deterministic sampling where repeating self.seed and self._seed_offset yields the same multi-view set again
            # Scenes will be repeated if size of dataset is artificially increased using "N @" or "N *"
            # When scenes are repeated, self._seed_offset is increased to ensure new multi-view sets
            # This is useful for evaluation if the number of dataset scenes is < N, yet we want unique multi-view sets each iter
            self._rng = np.random.default_rng(seed=self.seed + self._seed_offset + idx)
        elif not hasattr(self, "_rng"):
            seed = torch.initial_seed()  # this is different for each dataloader process
            self._rng = np.random.default_rng(seed=seed)

        # Get the views for the given index and check that the number of views is correct
        resolution = self._resolutions[ar_idx]
        if isinstance(self.num_views, int):
            num_views_to_sample = self.num_views
        else:
            num_views_to_sample = self.num_views[num_views_to_sample_idx]
        views = self._get_views(idx, num_views_to_sample, resolution)
        if isinstance(self.num_views, int):
            assert len(views) == self.num_views
        else:
            assert len(views) in self.num_views

        for v, view in enumerate(views):
            camera_pose = view["camera_pose"]  # [4, 4]
            R_c2w = camera_pose[:3, :3]  # [3, 3]
            t_c2w = camera_pose[:3, 3]  # [3,]

            view.update(dict(
                idx=(idx, ar_idx, v),  # [3,]
                is_metric_scale=self.is_metric_scale,  # bool
                is_synthetic=self.is_synthetic,  # bool
                true_shape=np.int32((view.get("view_perspective") or view["view_fisheye"])["img"].size[::-1]),  # [H, W]
                data_norm_type=self.data_norm_type,  # str
                rng=int.from_bytes(self._rng.bytes(4), "big"),  # int
                camera_pose_quats=Rotation.from_matrix(R_c2w).as_quat().astype(camera_pose.dtype),  # [4,]
                camera_pose_trans=t_c2w,  # [3,]
            ))

            for key in ["view_perspective", "view_fisheye"]:
                if key not in view:
                    continue
                view_camera = view[key]
                ray_directions_cam = view_camera["ray_directions_cam"]  # [H, W, 3]
                depth_along_ray = view_camera["depth_along_ray"]  # [H, W, 1]
                ray_directions_world = np.einsum("ik, vuk -> vui", R_c2w, ray_directions_cam)  # [H, W, 3]
                pts3d = t_c2w + ray_directions_world * depth_along_ray  # [H, W, 3]
                view_camera.update(dict(
                    img_raw=self.totensor(view_camera["img"]),  # [3, H, W]
                    img=self.transform(view_camera["img"]),  # [3, H, W]
                    depthmap=view_camera["depthmap"][..., None],  # [H, W, 1]
                    pts3d=pts3d,  # [H, W, 3]
                    valid_mask=(depth_along_ray.squeeze(-1) > 0.0) & (ray_directions_cam != 0).any(axis=-1) & np.isfinite(pts3d).all(axis=-1),  # [H, W]
                    non_ambiguous_mask=(view_camera["non_ambiguous_mask"] if view_camera.get("non_ambiguous_mask") is not None else (view_camera["depthmap"] > 0 if self.is_synthetic else view_camera["depthmap"] >= 0)).astype(bool),  # [H, W]
                ))

        return views

    def __getitem__(self, idx):
        if self.max_num_retries == 0:
            return self._getitem_fn(idx)

        num_retries = 0
        while num_retries <= self.max_num_retries:
            try:
                return self._getitem_fn(idx)
            except Exception as e:
                scene_idx = idx[0] if isinstance(idx, tuple) else idx
                print(
                    f"Error in {type(self).__name__}.__getitem__ for scene_idx={scene_idx}: {e}"
                )

                if num_retries >= self.max_num_retries:
                    print(
                        f"Max retries ({self.max_num_retries}) reached, raising the exception"
                    )
                    raise e

                # Retry with a different scene index
                num_retries += 1
                if isinstance(idx, tuple):
                    # The scene index is the first element of the tuple
                    idx_list = list(idx)
                    idx_list[0] = np.random.randint(0, len(self))
                    idx = tuple(idx_list)
                else:
                    # The scene index is idx
                    idx = np.random.randint(0, len(self))
                scene_idx = idx[0] if isinstance(idx, tuple) else idx
                print(
                    f"Retrying with scene_idx={scene_idx} ({num_retries} of {self.max_num_retries})"
                )

    def _sample_fisheye_intrinsic(self, intrinsics):
        intrinsics_fisheye = intrinsics.copy()  # [3, 3]
        if tuple(self.scale) != (1.0, 1.0):
            s = self._rng.uniform(*self.scale)
            intrinsics_fisheye[0, 0] *= s
            intrinsics_fisheye[1, 1] *= s
        if self.shift > 0:
            intrinsics_fisheye[0, 2] += self._rng.uniform(-self.shift, self.shift)
            intrinsics_fisheye[1, 2] += self._rng.uniform(-self.shift, self.shift)
        return intrinsics_fisheye

    def _sample_fisheye_distortion(self):
        return np.array([
            self._rng.uniform(-self.k, self.k),
            self._rng.uniform(-self.k, self.k),
            self._rng.uniform(-self.k, self.k),
            self._rng.uniform(-self.k * 0.01, self.k * 0.01),
        ], dtype=np.float32)

    def _sample_cameras(self, num_views_to_sample):
        return self._rng.choice(["PINHOLE", "OPENCV_FISHEYE", "PANORAMIC"], size=num_views_to_sample, replace=True, p=self.camera_ratios).tolist()

    def _compute_dense_geometry(self, intrinsics_perspective, u, v, depthmap):
        fx, fy, cx, cy = intrinsics_perspective[0, 0], intrinsics_perspective[1, 1], intrinsics_perspective[0, 2], intrinsics_perspective[1, 2]
        x_cam = (u - cx) / fx  # [H, W]
        y_cam = (v - cy) / fy  # [H, W]
        z_cam = np.ones_like(x_cam)  # [H, W]
        ray_dirs_cam_on_unit_plane = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)  # [H, W, 3]
        ray_directions_cam = ray_dirs_cam_on_unit_plane / np.linalg.norm(ray_dirs_cam_on_unit_plane, axis=-1, keepdims=True)  # [H, W, 3]
        pts3d_cam = depthmap[..., None] * ray_dirs_cam_on_unit_plane  # [H, W, 3]
        depth_along_ray = np.linalg.norm(pts3d_cam, axis=-1, keepdims=True)  # [H, W, 1]
        return pts3d_cam, depth_along_ray, ray_directions_cam

    def _principal_point_centered_crop(self, image, depth_along_ray, ray_directions_cam, cx, cy, min_resolution):
        H, W = image.shape[:2]
        cx_i, cy_i = round(cx), round(cy)
        if cx_i <= 0 or cx_i >= W or cy_i <= 0 or cy_i >= H:
            return image, depth_along_ray, ray_directions_cam
        min_margin_x = min(cx_i, W - cx_i)
        min_margin_y = min(cy_i, H - cy_i)
        left, right = cx_i - min_margin_x, cx_i + min_margin_x
        top, bottom = cy_i - min_margin_y, cy_i + min_margin_y
        if (right - left) <= min_resolution[0] or (bottom - top) <= min_resolution[1]:
            return image, depth_along_ray, ray_directions_cam
        return image[top:bottom, left:right], depth_along_ray[top:bottom, left:right], ray_directions_cam[top:bottom, left:right]

    def _get_views_from_perspective(self, idx, num_views_to_sample, resolution):
        scene_name = self.scenes[idx]
        scene_root = os.path.join(self.ROOT, scene_name)
        scene_meta = load_data(os.path.join(scene_root, "scene_meta.json"), "scene_meta")

        frame_modalities = scene_meta.get("frame_modalities", {})
        depth_key = "rendered_depth" if "rendered_depth" in frame_modalities else "depth"
        modalities = ["image", depth_key]
        include_mask = "pred_mask" in frame_modalities and os.path.isdir(os.path.join(scene_root, "moge"))
        mask_key = "pred_mask/moge2"
        if include_mask:
            modalities.append(mask_key)

        scene_file_names = list(scene_meta["frame_names"].keys())
        num_views_in_scene = len(scene_file_names)
        view_indices = self._sample_view_indices(scene_root, num_views_in_scene, num_views_to_sample)
        camera_models = self._sample_cameras(num_views_to_sample)
        views = []

        for view_index, camera_model in zip(view_indices, camera_models):
            view_file_name = scene_file_names[view_index]
            view_data = load_frame(scene_root, view_file_name, modalities=modalities, scene_meta=scene_meta)

            image_perspective = (view_data["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # [H, W, 3] ∈ [0, 255]
            depthmap_perspective = np.nan_to_num(view_data[depth_key].numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)  # [H, W]
            if hasattr(self, "clip_depth_percentile"):
                depthmap_perspective[depthmap_perspective > np.percentile(depthmap_perspective, self.clip_depth_percentile)] = 0  # [H, W]
            if hasattr(self, "depth_max"):
                depthmap_perspective[depthmap_perspective > self.depth_max] = 0
            intrinsics_perspective = view_data["intrinsics"].numpy().astype(np.float32)  # [3, 3]
            extrinsics = view_data["extrinsics"].numpy().astype(np.float32)  # [4, 4]

            non_ambiguous_mask_perspective, non_ambiguous_mask_fisheye = None, None
            if include_mask:
                non_ambiguous_mask_perspective = cv2.resize(view_data[mask_key].numpy().astype(int), (image_perspective.shape[1], image_perspective.shape[0]), interpolation=cv2.INTER_NEAREST)  # [H, W] int32
                depthmap_perspective = np.where(non_ambiguous_mask_perspective, depthmap_perspective, 0)  # [H, W]

            if camera_model == "PINHOLE":
                image_perspective, depthmap_perspective, intrinsics_perspective, *extra = self._crop_resize_if_necessary(
                    image=image_perspective,
                    resolution=resolution,
                    depthmap=depthmap_perspective,
                    intrinsics=intrinsics_perspective,
                    additional_quantities=[non_ambiguous_mask_perspective] if include_mask else None,
                )
                if include_mask:
                    non_ambiguous_mask_perspective = extra[0][0]

                H, W = depthmap_perspective.shape  # [H, W]
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                pts3d_cam_perspective, depth_along_ray_perspective, ray_directions_cam_perspective = self._compute_dense_geometry(intrinsics_perspective, u, v, depthmap_perspective)

            elif camera_model == "OPENCV_FISHEYE":
                H_o, W_o = depthmap_perspective.shape
                intrinsics_perspective_o = intrinsics_perspective.copy()  # [3, 3]
                intrinsics_fisheye = self._sample_fisheye_intrinsic(intrinsics_perspective)  # [3, 3]
                distortion_fisheye = self._sample_fisheye_distortion()  # [4,]

                u, v = np.meshgrid(np.arange(W_o), np.arange(H_o), indexing="xy")  # [H_o, W_o], [H_o, W_o]
                distorted = np.stack([u, v], axis=-1).astype(np.float32).reshape(-1, 1, 2)  # [H_o W_o, 1, 2]
                undistorted = cv2.fisheye.undistortPoints(distorted, intrinsics_fisheye, distortion_fisheye, P=intrinsics_perspective).reshape(H_o, W_o, 2)  # [H_o, W_o, 2]
                u, v = undistorted[..., 0], undistorted[..., 1]  # [H_o, W_o], [H_o, W_o]

                image_fisheye = cv2.remap(image_perspective, u, v, interpolation=cv2.INTER_LINEAR)  # [H_o, W_o, 3]
                depthmap_fisheye = cv2.remap(depthmap_perspective, u, v, interpolation=cv2.INTER_NEAREST)  # [H_o, W_o]
                if include_mask:
                    non_ambiguous_mask_fisheye = (cv2.remap(non_ambiguous_mask_perspective.astype(np.uint8), u, v, interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.int32)  # [H_o, W_o]

                pts3d_cam_fisheye, depth_along_ray_fisheye, ray_directions_cam_fisheye = self._compute_dense_geometry(intrinsics_perspective, u, v, depthmap_fisheye)

                invalid_warp = ~(np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W_o) & (v >= 0) & (v < H_o))
                if invalid_warp.any():
                    radius = np.hypot(np.arange(W_o)[None] - intrinsics_fisheye[0, 2], np.arange(H_o)[:, None] - intrinsics_fisheye[1, 2])  # [H_o, W_o]
                    invalid_warp |= radius >= radius[invalid_warp].min()
                invalid_geom = invalid_warp | (depthmap_fisheye <= 0)
                image_fisheye[invalid_warp] = 0
                depthmap_fisheye[invalid_geom] = 0.0
                pts3d_cam_fisheye[invalid_geom] = 0.0
                ray_directions_cam_fisheye[invalid_warp] = 0.0
                depth_along_ray_fisheye[invalid_geom] = 0.0
                if include_mask:
                    non_ambiguous_mask_fisheye[invalid_warp] = 0

                additional_quantities = [pts3d_cam_fisheye, depth_along_ray_fisheye, ray_directions_cam_fisheye, (~invalid_warp).astype(np.uint8)]
                if include_mask:
                    additional_quantities.extend([non_ambiguous_mask_perspective, non_ambiguous_mask_fisheye])
                (image_perspective, image_fisheye), depthmap_perspective, intrinsics_perspective, [pts3d_cam_fisheye, depth_along_ray_fisheye, ray_directions_cam_fisheye, valid_warp_fisheye, *extra] = self._crop_resize_if_necessary(
                    image=[image_perspective, image_fisheye],
                    resolution=resolution,
                    depthmap=depthmap_perspective,
                    intrinsics=intrinsics_perspective,
                    additional_quantities=additional_quantities,
                )
                if include_mask:
                    non_ambiguous_mask_perspective, non_ambiguous_mask_fisheye = extra
                depth_along_ray_fisheye = depth_along_ray_fisheye[..., None]  # [H, W, 1]

                depthmap_fisheye = pts3d_cam_fisheye[..., -1]  # [H, W]

                H, W = depthmap_perspective.shape  # [H, W]
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                pts3d_cam_perspective, depth_along_ray_perspective, ray_directions_cam_perspective = self._compute_dense_geometry(intrinsics_perspective, u, v, depthmap_perspective)

                scale = intrinsics_perspective[0, 0] / intrinsics_perspective_o[0, 0]
                intrinsics_fisheye[:2, :2] *= scale
                intrinsics_fisheye[:2, 2] = intrinsics_perspective[:2, 2] + scale * (intrinsics_fisheye[:2, 2] - intrinsics_perspective_o[:2, 2])
                u_fisheye, v_fisheye = cv2.fisheye.initUndistortRectifyMap(intrinsics_fisheye, distortion_fisheye, np.eye(3, dtype=np.float32), intrinsics_perspective, (W, H), cv2.CV_32FC1)  # [H, W], [H, W]
                grid_fisheye2perspective = np.stack([2.0 * (u_fisheye + 0.5) / W - 1.0, 2.0 * (v_fisheye + 0.5) / H - 1.0], axis=-1).astype(np.float32)  # [H, W, 2]

                invalid_undistort = ~(np.isfinite(u_fisheye) & np.isfinite(v_fisheye) & (u_fisheye >= 0) & (u_fisheye < W) & (v_fisheye >= 0) & (v_fisheye < H) & (cv2.remap(valid_warp_fisheye, u_fisheye, v_fisheye, interpolation=cv2.INTER_NEAREST) > 0))
                invalid_geom_perspective = invalid_undistort | (depthmap_perspective <= 0)
                depthmap_perspective[invalid_geom_perspective] = 0.0
                pts3d_cam_perspective[invalid_geom_perspective] = 0.0
                ray_directions_cam_perspective[invalid_undistort] = 0.0
                depth_along_ray_perspective[invalid_geom_perspective] = 0.0
                if include_mask:
                    non_ambiguous_mask_perspective[invalid_undistort] = 0

            view = dict(
                dataset=self.dataset_name,
                label=scene_name,
                instance=os.path.join("images", str(view_file_name)),
                camera_model=camera_model,
                camera_pose=extrinsics,  # [4, 4]
                view_perspective=dict(
                    img=image_perspective,  # PIL.Image
                    depthmap=depthmap_perspective,  # [H, W]
                    depth_along_ray=depth_along_ray_perspective,  # [H, W, 1]
                    ray_directions_cam=ray_directions_cam_perspective,  # [H, W, 3]
                    pts3d_cam=pts3d_cam_perspective,  # [H, W, 3]
                    non_ambiguous_mask=non_ambiguous_mask_perspective,  # [H, W] or None
                ),
            )

            if camera_model == "OPENCV_FISHEYE":
                view.update(dict(
                    view_fisheye=dict(
                        img=image_fisheye,  # PIL.Image
                        depthmap=depthmap_fisheye,  # [H, W]
                        depth_along_ray=depth_along_ray_fisheye,  # [H, W, 1]
                        ray_directions_cam=ray_directions_cam_fisheye,  # [H, W, 3]
                        pts3d_cam=pts3d_cam_fisheye,  # [H, W, 3]
                        non_ambiguous_mask=non_ambiguous_mask_fisheye,  # [H, W] or None
                    ),
                    grid_fisheye2perspective=grid_fisheye2perspective,  # [H, W, 2]
                ))

            views.append(view)

        return views

    def _get_views_from_fisheye(self, idx, num_views_to_sample, resolution):
        scene_name = self.scenes[idx]
        scene_root = os.path.join(self.ROOT, scene_name)
        scene_meta_perspective = load_data(os.path.join(scene_root, "scene_meta.json"), "scene_meta")
        scene_meta_fisheye = load_data(os.path.join(scene_root, "scene_meta_distorted.json"), "scene_meta")
        scene_file_names = list(scene_meta_fisheye["frame_names"].keys())
        num_views_in_scene = len(scene_file_names)
        view_indices = self._sample_view_indices(scene_root, num_views_in_scene, num_views_to_sample)

        assert os.path.exists(f"{scene_root}/rays_distorted.exr"), f"Ray directions missing in {scene_root}"
        ray_directions = cv2.imread(f"{scene_root}/rays_distorted.exr", cv2.IMREAD_UNCHANGED)  # [H, W, 3]
        if hasattr(self, "ray_z_min"):
            ray_directions[ray_directions[..., -1] < self.ray_z_min] = 0.0

        camera_models = self._sample_cameras(num_views_to_sample)
        views = []
        for view_index, camera_model in zip(view_indices, camera_models):
            if camera_model == "PINHOLE":
                image_key, view_meta = "image", scene_meta_perspective
                depth_key = "rendered_depth" if "rendered_depth" in view_meta["frame_modalities"] else "depth"
            elif camera_model == "OPENCV_FISHEYE":
                image_key, view_meta = "image_distorted", scene_meta_fisheye
                depth_key = "rendered_depth_distorted" if "rendered_depth_distorted" in view_meta["frame_modalities"] else "depth_distorted"

            view_file_name = scene_file_names[view_index]
            view_data = load_frame(scene_root, view_file_name, modalities=[image_key, depth_key], scene_meta=view_meta)

            image = (view_data[image_key].permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # [H, W, 3] ∈ [0, 255]
            depth = np.nan_to_num(view_data[depth_key].numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)  # [H, W]
            if hasattr(self, "clip_depth_percentile"):
                depth[depth > np.percentile(depth, self.clip_depth_percentile)] = 0  # [H, W]
            if hasattr(self, "depth_max"):
                depth[depth > self.depth_max] = 0.0
            extrinsics = view_data["extrinsics"].numpy().astype(np.float32)  # [4, 4]

            if camera_model == "PINHOLE":
                depthmap = depth
                intrinsics = view_data["intrinsics"].numpy().astype(np.float32)  # [3, 3]
                image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depthmap,
                    intrinsics=intrinsics,
                )

                H, W = depthmap.shape  # [H, W]
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                pts3d_cam, depth_along_ray, ray_directions_cam = self._compute_dense_geometry(intrinsics, u, v, depthmap)

            elif camera_model == "OPENCV_FISHEYE":
                depth_along_ray = depth
                ray_directions_cam = ray_directions.copy()  # [H, W, 3]
                pp_cx, pp_cy = scene_meta_fisheye["cx"], scene_meta_fisheye["cy"]

                if self.split == "train" and self.principal_point_centered:
                    image, depth_along_ray, ray_directions_cam = self._principal_point_centered_crop(
                        image, depth_along_ray, ray_directions_cam, pp_cx, pp_cy, resolution
                    )

                image, depth_along_ray, _, [ray_directions_cam] = self._crop_resize_if_necessary(
                    image=image,
                    resolution=resolution,
                    depthmap=depth_along_ray,
                    intrinsics=None,
                    additional_quantities=[ray_directions_cam],
                )
                depth_along_ray = depth_along_ray[..., None]  # [H, W, 1]
                pts3d_cam = depth_along_ray * ray_directions_cam  # [H, W, 3]
                depthmap = pts3d_cam[..., -1]  # [H, W]

            view = dict(
                dataset=self.dataset_name,
                label=scene_name,
                instance=os.path.join("images", str(view_file_name)),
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


def collate_views(batch):
    for views in zip(*batch):
        keys = set().union(*views)
        for view in views:
            if "view_fisheye" in keys:
                view.setdefault("view_fisheye", view.get("view_perspective"))
            if "view_perspective" in keys:
                view.setdefault("view_perspective", view.get("view_fisheye"))
            if "grid_fisheye2perspective" in keys and "grid_fisheye2perspective" not in view:
                H, W = view["view_fisheye"]["img"].shape[-2:]
                u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")  # [H, W], [H, W]
                view["grid_fisheye2perspective"] = np.stack([2.0 * (u + 0.5) / W - 1.0, 2.0 * (v + 0.5) / H - 1.0], axis=-1).astype(np.float32)  # [H, W, 2]
    return torch.utils.data.default_collate(batch)
