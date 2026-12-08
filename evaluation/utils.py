import torch
from PIL import Image
from torchvision import transforms as TF
import numpy as np
import math
import cv2
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from copy import deepcopy
import os, sys
import io
from functools import wraps
from contextlib import contextmanager
from collections import defaultdict
from typing import Any, Mapping, Protocol, runtime_checkable
from dataclasses import is_dataclass, fields


def _is_named_tuple(x) -> bool:
    return isinstance(x, tuple) and hasattr(x, "_asdict") and hasattr(x, "_fields")

@runtime_checkable
class _CopyableData(Protocol):
    def to(self, device: torch.device, *args: Any, **kwargs: Any):
        """Copy data to the specified device"""
        ...

@contextmanager
def _silence_fds():
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        os.close(devnull_fd)

def suppress_output(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        with _silence_fds():
            return func(*args, **kwargs)
    return wrapper

def make_traj(args):
    from evo.core.trajectory import PoseTrajectory3D
    if isinstance(args, tuple) or isinstance(args, list):
        traj, tstamps = args
        return PoseTrajectory3D(positions_xyz=traj[:, :3], orientations_quat_wxyz=traj[:, 3:], timestamps=tstamps)
    assert isinstance(args, PoseTrajectory3D), type(args)
    return deepcopy(args)

@suppress_output
def eval_pose_distance_metrics(pred_traj, gt_traj, sample_stride=1):
    import evo.main_ape as main_ape
    import evo.main_rpe as main_rpe
    from evo.core import sync
    from evo.core.metrics import PoseRelation, Unit

    if sample_stride > 1:
        pred_traj[0] = pred_traj[0][::sample_stride]
        pred_traj[1] = pred_traj[1][::sample_stride]
        gt_traj[0] = gt_traj[0][::sample_stride]
        gt_traj[1] = gt_traj[1][::sample_stride]
    pred_traj = make_traj(pred_traj)
    gt_traj = make_traj(gt_traj)
    if pred_traj.timestamps.shape[0] == gt_traj.timestamps.shape[0]:
        pred_traj.timestamps = gt_traj.timestamps
    else:
        print(pred_traj.timestamps.shape[0], gt_traj.timestamps.shape[0])
    gt_traj, pred_traj = sync.associate_trajectories(gt_traj, pred_traj)

    # ATE / RPE (Umeyama align fails when camera centers are coincident or perfectly collinear.
    traj_ref = gt_traj
    traj_est = pred_traj
    try:
        # APE
        ate_result = main_ape.ape(traj_ref, traj_est, est_name="traj", pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
        ate = ate_result.stats["rmse"]
        # RPE rotation and translation
        delta_list = [1]
        rpe_rots, rpe_transs = [], []
        for delta in delta_list:
            rpe_rots_result = main_rpe.rpe(traj_ref, traj_est, est_name="traj", pose_relation=PoseRelation.rotation_angle_deg, align=True, correct_scale=True, delta=delta, delta_unit=Unit.frames, rel_delta_tol=0.01, all_pairs=True)
            rpe_rots.append(rpe_rots_result.stats["rmse"])
        for delta in delta_list:
            rpe_transs_result = main_rpe.rpe(traj_ref, traj_est, est_name="traj", pose_relation=PoseRelation.translation_part, align=True, correct_scale=True, delta=delta, delta_unit=Unit.frames, rel_delta_tol=0.01, all_pairs=True)
            rpe_transs.append(rpe_transs_result.stats["rmse"])
        rpe_trans, rpe_rot = np.mean(rpe_transs).item(), np.mean(rpe_rots).item()
        return {"ATE": ate, "RPEt": rpe_trans, "RPEr": rpe_rot}
    except Exception as e:
        if "Degenerate covariance" not in str(e) and type(e).__name__ != "GeometryException":
            raise
        return {"ATE": float("nan"), "RPEt": float("nan"), "RPEr": float("nan")}

def c2w_to_tumpose(c2w):
    """
    Convert a camera-to-world matrix to a tuple of translation and rotation
    input: c2w: 4x4 matrix
    output: tuple of translation and rotation (x y z qw qx qy qz)
    """
    c2w = c2w.detach().cpu().numpy()  # [4, 4]
    xyz = c2w[:3, -1]
    rot = Rotation.from_matrix(c2w[:3, :3])
    qx, qy, qz, qw = rot.as_quat()
    tum_pose = np.concatenate([xyz, [qw, qx, qy, qz]])
    return tum_pose

def get_tum_poses(poses):
    """
    poses: list of 4x4 arrays
    """
    tt = np.arange(len(poses)).astype(float)
    tum_poses = [c2w_to_tumpose(p) for p in poses]
    tum_poses = np.stack(tum_poses, 0)
    return tum_poses, tt

def calculate_auc_np(r_error, t_error, max_threshold=30):
    """
    Calculate the Area Under the Curve (AUC) for the given error arrays.
    :param r_error: numpy array representing R error values (Degree).
    :param t_error: numpy array representing T error values (Degree).
    :param max_threshold: maximum threshold value for binning the histogram.
    :return: cumulative sum of normalized histogram of maximum error values.
    """
    # Concatenate the error arrays along a new axis
    error_matrix = np.concatenate((r_error[:, None], t_error[:, None]), axis=1)
    # Compute the maximum error value for each pair
    max_errors = np.max(error_matrix, axis=1)
    # Define histogram bins
    bins = np.arange(max_threshold + 1)
    # Calculate histogram of maximum error values
    histogram, _ = np.histogram(max_errors, bins=bins)
    # Normalize the histogram
    num_pairs = float(len(max_errors))
    normalized_histogram = histogram.astype(float) / num_pairs
    # Compute and return the cumulative sum of the normalized histogram
    return np.mean(np.cumsum(normalized_histogram)).item(), normalized_histogram

def convert_extrinsics_opengl_c2w_to_opencv_c2w(extrinsics_opengl):
    """
    extrinsics: [S, 3, 4] or [S, 4, 4]
    OpenGL: +X right, +Y up, +Z backward (Scannetpp)
    OpenCV: +X right, +Y down, +Z forward (VGGT)
    """
    if isinstance(extrinsics_opengl, np.ndarray):
        return np.matmul(extrinsics_opengl, np.array([
            [1,  0,  0,  0],
            [0, -1,  0,  0],
            [0,  0, -1,  0],
            [0,  0,  0,  1]
        ]))
    return torch.matmul(extrinsics_opengl, torch.tensor([
        [1,  0,  0,  0],
        [0, -1,  0,  0],
        [0,  0, -1,  0],
        [0,  0,  0,  1]
    ]).to(extrinsics_opengl))

def append_row(extrinsics):
    return torch.cat([
        extrinsics,  # [S, 3, 4]
        torch.tensor([[0., 0., 0., 1.]]).to(extrinsics).expand(len(extrinsics), -1).unsqueeze(1)  # [S, 1, 4]
    ], dim=1)  # [S, 4, 4]

def se3_inverse(T):
    """
    Computes the inverse of a batch of SE(3) matrices.
    T: Tensor of shape (B, 4, 4)
    """
    if len(T.shape) == 2:
        T = T[None]
        unseq_flag = True
    else:
        unseq_flag = False
    if torch.is_tensor(T):
        R = T[:, :3, :3]
        t = T[:, :3, 3].unsqueeze(-1)
        R_inv = R.transpose(-2, -1)
        t_inv = -torch.matmul(R_inv, t)
        T_inv = torch.cat([
            torch.cat([R_inv, t_inv], dim=-1),
            torch.tensor([0, 0, 0, 1], device=T.device, dtype=T.dtype).repeat(T.shape[0], 1, 1)
        ], dim=1)
    else:
        R = T[:, :3, :3]
        t = T[:, :3, 3, np.newaxis]
        R_inv = np.swapaxes(R, -2, -1)
        t_inv = -R_inv @ t
        bottom_row = np.zeros((T.shape[0], 1, 4), dtype=T.dtype)
        bottom_row[:, :, 3] = 1
        top_part = np.concatenate([R_inv, t_inv], axis=-1)
        T_inv = np.concatenate([top_part, bottom_row], axis=1)
    if unseq_flag:
        T_inv = T_inv[0]
    return T_inv

def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret

def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert a unit quaternion to a standard form: one in which the real part is non negative.
    Args:
        quaternions: Quaternions with real part last, as tensor of shape (..., 4).
    Returns:
        Standardized quaternions as tensor of shape (..., 4).
    """
    return torch.where(quaternions[..., 3:4] < 0, -quaternions, quaternions)

def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Quaternion Order: XYZW or say ijkr, scalar-last
    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part last, as tensor of shape (..., 4).
    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((
        1 - two_s * (j * j + k * k),
        two_s * (i * j - k * r),
        two_s * (i * k + j * r),
        two_s * (i * j + k * r),
        1 - two_s * (i * i + k * k),
        two_s * (j * k - i * r),
        two_s * (i * k - j * r),
        two_s * (j * k + i * r),
        1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))

def mat_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.
    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
    Returns:
        quaternions with real part last, as tensor of shape (..., 4).
        Quaternion Order: XYZW or say ijkr, scalar-last
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)
    q_abs = _sqrt_positive_part(torch.stack([
        1.0 + m00 + m11 + m22,
        1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22,
        1.0 - m00 - m11 + m22,
    ], dim=-1))
    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ], dim=-2)
    # We floor here at 0.1 but the exact level is not important; if q_abs is small, the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    # if not for numerical problems, quat_candidates[i] should be same (up to a sign), forall i; we pick the best-conditioned one (with the largest denominator)
    out = quat_candidates[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))
    # Convert from rijk to ijkr
    out = out[..., [1, 2, 3, 0]]
    out = standardize_quaternion(out)
    return out

def compare_translation_by_angle(t_gt, t, eps=1e-15, default_err=1e6):
    """Normalize the translation vectors and compute the angle between them."""
    t_norm = torch.norm(t, dim=1, keepdim=True)
    t = t / (t_norm + eps)
    t_gt_norm = torch.norm(t_gt, dim=1, keepdim=True)
    t_gt = t_gt / (t_gt_norm + eps)
    loss_t = torch.clamp_min(1.0 - torch.sum(t * t_gt, dim=1) ** 2, eps)
    err_t = torch.acos(torch.sqrt(1 - loss_t))
    err_t[torch.isnan(err_t) | torch.isinf(err_t)] = default_err
    return err_t

def build_pair_index(N, B=1):
    # B, N = se3.shape[:2]
    i1_, i2_ = torch.combinations(torch.arange(N), 2, with_replacement=False).unbind(-1)
    i1, i2 = [(i[None] + torch.arange(B)[:, None] * N).reshape(-1) for i in [i1_, i2_]]
    return i1, i2

def rotation_angle(rot_gt, rot_pred, batch_size=None, eps=1e-15):
    q_pred = mat_to_quat(rot_pred)
    q_gt = mat_to_quat(rot_gt)
    loss_q = (1 - (q_pred * q_gt).sum(dim=1) ** 2).clamp(min=eps)
    err_q = torch.arccos(1 - 2 * loss_q)
    rel_rangle_deg = err_q * 180 / np.pi
    if batch_size is not None:
        rel_rangle_deg = rel_rangle_deg.reshape(batch_size, -1)
    return rel_rangle_deg

def translation_angle(tvec_gt, tvec_pred, batch_size=None, ambiguity=True):
    # tvec_gt, tvec_pred (B, 3,)
    rel_tangle_deg = compare_translation_by_angle(tvec_gt, tvec_pred)
    rel_tangle_deg = rel_tangle_deg * 180.0 / np.pi
    if ambiguity:
        rel_tangle_deg = torch.min(rel_tangle_deg, (180 - rel_tangle_deg).abs())
    if batch_size is not None:
        rel_tangle_deg = rel_tangle_deg.reshape(batch_size, -1)
    return rel_tangle_deg

def se3_to_relative_pose_error(pred_se3, gt_se3, num_frames):
    pair_idx_i1, pair_idx_i2 = build_pair_index(num_frames)
    # Compute relative camera poses between pairs
    relative_pose_gt = gt_se3[pair_idx_i2].bmm(closed_form_inverse_se3(gt_se3[pair_idx_i1]))
    relative_pose_pred = pred_se3[pair_idx_i2].bmm(closed_form_inverse_se3(pred_se3[pair_idx_i1]))
    # Compute the difference in rotation and translation between the ground truth and predicted relative camera poses
    rel_rangle_deg = rotation_angle(relative_pose_gt[:, :3, :3], relative_pose_pred[:, :3, :3])
    rel_tangle_deg = translation_angle(relative_pose_gt[:, :3, 3], relative_pose_pred[:, :3, 3])
    return rel_rangle_deg.tolist(), rel_tangle_deg.tolist()

def closed_form_inverse_se3(se3, R=None, T=None):
    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(f"se3 must be of shape (N,4,4), got {se3.shape}.")
    if R is None:
        R = se3[:, :3, :3]  # [N, 3, 3]
    if T is None:
        T = se3[:, :3, 3:]  # [N, 3, 1]
    if isinstance(se3, np.ndarray):
        R_transposed = np.transpose(R, (0, 2, 1))
        top_right = -np.matmul(R_transposed, T)
        inverted_matrix = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_transposed = R.transpose(1, 2)  # [N, 3, 3]
        top_right = -torch.bmm(R_transposed, T)  # [N, 3, 1]
        inverted_matrix = torch.eye(4, 4)[None].repeat(len(R), 1, 1)
        inverted_matrix = inverted_matrix.to(R.dtype).to(R.device)
    inverted_matrix[:, :3, :3] = R_transposed
    inverted_matrix[:, :3, 3:] = top_right
    return inverted_matrix

def pose_encoding_to_extri_intri(pose_encoding, image_size_hw=None, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True):
    """Convert a pose encoding back to camera extrinsics and intrinsics.
    This function performs the inverse operation of extri_intri_to_pose_encoding, reconstructing the full camera parameters from the compact encoding.
    Args:
        pose_encoding (torch.Tensor): Encoded camera pose parameters with shape BxSx9, where B is batch size and S is sequence length.
            For "absT_quaR_FoV" type, the 9 dimensions are:
            - [:3] = absolute translation vector T (3D)
            - [3:7] = rotation as quaternion quat (4D)
            - [7:] = field of view (2D)
        image_size_hw (tuple): Tuple of (height, width) of the image in pixels.
            Required for reconstructing intrinsics from field of view values.
            For example: (256, 512).
        pose_encoding_type (str): Type of pose encoding used. Currently only
            supports "absT_quaR_FoV" (absolute translation, quaternion rotation, field of view).
        build_intrinsics (bool): Whether to reconstruct the intrinsics matrix.
            If False, only extrinsics are returned and intrinsics will be None.
    Returns:
        tuple: (extrinsics, intrinsics)
            - extrinsics (torch.Tensor): Camera extrinsic parameters with shape BxSx3x4.
              In OpenCV coordinate system (x-right, y-down, z-forward), representing camera from world transformation.
              The format is [R|t] where R is a 3x3 rotation matrix and t is a 3x1 translation vector.
            - intrinsics (torch.Tensor or None): Camera intrinsic parameters with shape BxSx3x3,or None if build_intrinsics is False. Defined in pixels, with format:
              [[fx, 0, cx],
               [0, fy, cy],
               [0,  0,  1]]
              where fx, fy are focal lengths and (cx, cy) is the principal point, assumed to be at the center of the image (W/2, H/2).
    """
    intrinsics = None
    assert pose_encoding_type == "absT_quaR_FoV"
    T = pose_encoding[..., :3]
    quat = pose_encoding[..., 3:7]
    fov_h = pose_encoding[..., 7]
    fov_w = pose_encoding[..., 8]
    R = quat_to_mat(quat)
    extrinsics = torch.cat([R, T[..., None]], dim=-1)
    if build_intrinsics:
        H, W = image_size_hw
        fy = (H / 2.0) / torch.tan(fov_h / 2.0)
        fx = (W / 2.0) / torch.tan(fov_w / 2.0)
        intrinsics = torch.zeros(pose_encoding.shape[:2] + (3, 3), device=pose_encoding.device)
        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = W / 2
        intrinsics[..., 1, 2] = H / 2
        intrinsics[..., 2, 2] = 1.0  # Set the homogeneous coordinate to 1
    return extrinsics, intrinsics

def crop_image_depth_and_intrinsic_by_pp(image, depth, intrinsic, target_size, strict=False):
    H_original, W_original = image.shape[:2]
    H_target, W_target = target_size

    assert H_original >= H_target and W_original >= W_target, f"Original size {H_original}x{W_original} smaller than target size {H_target}x{W_target}"

    intrinsic = np.copy(intrinsic)  # [3, 3]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    if strict:
        half_x = min(W_target / 2, cx)
        half_y = min(H_target / 2, cy)
    else:
        half_x = min(W_target / 2, cx, W_original - cx)
        half_y = min(H_target / 2, cy, H_original - cy)

    start_x = math.floor(cx) - math.floor(half_x)
    start_y = math.floor(cy) - math.floor(half_y)
    assert start_x >= 0 and start_y >= 0

    if strict:
        end_x = start_x + W_target
        end_y = start_y + H_target
    else:
        end_x = start_x + 2 * math.floor(half_x)
        end_y = start_y + 2 * math.floor(half_y)

    image = image[start_y:end_y, start_x:end_x, :]
    depth = depth[start_y:end_y, start_x:end_x]
    intrinsic[0, 2] = cx - start_x
    intrinsic[1, 2] = cy - start_y

    H_current, W_current = image.shape[:2]
    if strict and (H_current != H_target or W_current != W_target):
        pad_h = H_target - H_current
        pad_w = W_target - W_current
        assert pad_h >= 0 and pad_w >= 0, f"Crop {H_current}x{W_current} larger than target {H_target}x{W_target}"
        image = np.pad(image, pad_width=((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
        depth = np.pad(depth, pad_width=((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

    return image, depth, intrinsic

def resize_image_depth_and_intrinsic(image, depth, intrinsic, target_shape, original_size, pixel_center=True, safe_bound=4, rescale_aug=True):
    if rescale_aug:
        safe_bound += np.random.triangular(0, 0, 0.3) * target_shape.max()

    resize_scales = (target_shape + safe_bound) / original_size
    max_resize_scale = np.max(resize_scales)
    intrinsic = np.copy(intrinsic)

    image = Image.fromarray(image)
    input_resolution = np.array(image.size)
    output_resolution = np.floor(input_resolution * max_resize_scale).astype(int)
    image = np.array(image.resize(tuple(output_resolution), resample=Image.Resampling.LANCZOS if max_resize_scale < 1 else Image.Resampling.BICUBIC))
    depth = cv2.resize(depth, output_resolution, fx=max_resize_scale, fy=max_resize_scale, interpolation=cv2.INTER_NEAREST)

    actual_size = np.array(image.shape[:2])
    actual_resize_scale = np.max(actual_size / original_size)

    if pixel_center:
        intrinsic[0, 2] = intrinsic[0, 2] + 0.5
        intrinsic[1, 2] = intrinsic[1, 2] + 0.5
    intrinsic[:2, :] = intrinsic[:2, :] * actual_resize_scale
    if pixel_center:
        intrinsic[0, 2] = intrinsic[0, 2] - 0.5
        intrinsic[1, 2] = intrinsic[1, 2] - 0.5

    assert image.shape[:2] == depth.shape[:2]
    return image, depth, intrinsic

def depth_to_camera_points(depth, intrinsic, distortion=None):
    assert intrinsic.shape == (3, 3) and intrinsic[0, 1] == intrinsic[1, 0] == 0.0
    H, W = depth.shape  # [H, W]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))  # [H, W], [H, W]
    if distortion is not None and np.any(distortion):
        distorted_pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2).astype(np.float32)  # [HW, 1, 2]
        undistorted_points = cv2.fisheye.undistortPoints(distorted_pixels, intrinsic, distortion, P=np.eye(3))  # [HW, 1, 2]
        a = undistorted_points[:, 0, 0].reshape(H, W)  # [H, W]
        b = undistorted_points[:, 0, 1].reshape(H, W)  # [H, W]
    else:
        a = (u - cx) / fx  # [H, W]
        b = (v - cy) / fy  # [H, W]
    camera_x = a * depth  # [H, W]
    camera_y = b * depth  # [H, W]
    camera_z = depth  # [H, W]
    return np.stack((camera_x, camera_y, camera_z), axis=-1).astype(np.float32)  # [H, W, 3]

def depth_to_world_points(depth, intrinsic, extrinsic_opencv_c2w, distortion=None):
    camera_points = depth_to_camera_points(depth, intrinsic, distortion=distortion)  # [H, W, 3]
    camera2world_R = extrinsic_opencv_c2w[:3, :3]
    camera2world_t = extrinsic_opencv_c2w[:3, 3]
    world_points = np.dot(camera_points, camera2world_R.T) + camera2world_t  # [H, W, 3]
    return world_points, camera_points  # [H, W, 3], [H, W, 3]

def umeyama(X, Y):
    mu_x = X.mean(axis=1).reshape(-1, 1)
    mu_y = Y.mean(axis=1).reshape(-1, 1)
    var_x = np.square(X - mu_x).sum(axis=0).mean()
    cov_xy = ((Y - mu_y) @ (X - mu_x).T) / X.shape[1]
    U, D, VH = np.linalg.svd(cov_xy)
    S = np.eye(X.shape[0])
    if np.linalg.det(U) * np.linalg.det(VH) < 0:
        S[-1, -1] = -1
    c = np.trace(np.diag(D) @ S) / var_x
    R = U @ S @ VH
    t = mu_y - c * R @ mu_x
    return c, R, t

def compute_recall(errors):
    num_elements = len(errors)
    sort_idx = np.argsort(errors)
    errors = np.array(errors.copy())[sort_idx]
    recall = (np.arange(num_elements) + 1) / num_elements
    return errors, recall

def compute_auc(errors, thresholds, min_error=None):
    errors, recall = compute_recall(errors)

    if min_error is not None:
        min_index = np.searchsorted(errors, min_error, side="right")
        min_score = min_index / len(errors)
        recall = np.r_[min_score, min_score, recall[min_index:]]
        errors = np.r_[0, min_error, errors[min_index:]]
    else:
        recall = np.r_[0, recall]
        errors = np.r_[0, errors]

    aucs = {}
    for t in thresholds:
        last_index = np.searchsorted(errors, t, side="right")
        r = np.r_[recall[:last_index], recall[last_index - 1]]
        e = np.r_[errors[:last_index], t]
        auc = np.trapezoid(r, x=e) / t
        aucs[t] = float(auc)
    return aucs

@torch.enable_grad()
def absolute_value_scaling2(predicted_depth, gt_depth, s_init=1.0, t_init=0.0, lr=1e-4, max_iters=1000, tol=1e-6):
    s = torch.tensor([s_init], requires_grad=True, device=predicted_depth.device, dtype=predicted_depth.dtype)
    t = torch.tensor([t_init], requires_grad=True, device=predicted_depth.device, dtype=predicted_depth.dtype)
    optimizer = torch.optim.Adam([s, t], lr=lr)
    prev_loss = None
    for i in range(max_iters):
        optimizer.zero_grad()
        predicted_aligned = s * predicted_depth + t
        abs_error = torch.abs(predicted_aligned - gt_depth)
        loss = torch.sum(abs_error)
        loss.backward()
        optimizer.step()
        if prev_loss is not None and torch.abs(prev_loss - loss) < tol:
            break
        prev_loss = loss.item()
    return s.detach().item(), t.detach().item()
