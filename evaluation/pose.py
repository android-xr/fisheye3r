import torch
from .utils import append_row, se3_to_relative_pose_error, pose_encoding_to_extri_intri, se3_inverse, get_tum_poses, eval_pose_distance_metrics


def evaluate_pose(gt_extrinsics_c2w, predicted_poses_c2w):
    gt_extrinsics_w2c = se3_inverse(gt_extrinsics_c2w)  # [S, 4, 4] (OpenCV w2c)

    predicted_extrinsics_c2w = append_row(pose_encoding_to_extri_intri(
        pose_encoding=predicted_poses_c2w.unsqueeze(0),  # [1, S, 9] (MapAnything pose encoding)
        build_intrinsics=False,
    )[0].squeeze(0))  # [S, 4, 4] (OpenCV c2w)
    predicted_extrinsics_w2c = se3_inverse(predicted_extrinsics_c2w)  # [S, 4, 4] (OpenCV w2c)

    return se3_to_relative_pose_error(
        pred_se3=predicted_extrinsics_w2c,  # [S, 4, 4] (OpenCV w2c)
        gt_se3=gt_extrinsics_w2c,  # [S, 4, 4] (OpenCV w2c)
        num_frames=len(gt_extrinsics_c2w),  # S
    ), eval_pose_distance_metrics(get_tum_poses(predicted_extrinsics_c2w), get_tum_poses(gt_extrinsics_c2w))
