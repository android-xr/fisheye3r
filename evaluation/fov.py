import numpy as np
import torch
from .utils import compute_auc


def evaluate_fov(gt_points, predicted_points, validity_masks, thresholds, output_filename=None):
    gt_points_np = gt_points.detach().cpu().numpy()  # [S, H, W, 3]
    predicted_points_np = predicted_points.detach().cpu().numpy()  # [S, H, W, 3]
    validity_masks_np = validity_masks.detach().cpu().numpy()  # [S, H, W]
    assert validity_masks_np.any().item(), "No valid pixels"

    def _get_fov_map(cam):  # [S, H, W, 3]
        x = cam[..., 0]  # [S, H, W]
        y = cam[..., 1]  # [S, H, W]
        r = np.sqrt(x ** 2 + y ** 2)  # [S, H, W]
        z = cam[..., 2] + 1e-8  # [S, H, W]
        hfov = np.rad2deg(np.arctan2(x, z))  # [S, H, W]
        vfov = np.rad2deg(np.arctan2(y, z))  # [S, H, W]
        fov = np.rad2deg(np.arctan2(r, z))  # [S, H, W]
        return hfov, vfov, fov

    gt_hfov, gt_vfov, gt_fov = _get_fov_map(gt_points_np)  # [S, H, W] [S, H, W] [S, H, W]
    pred_hfov, pred_vfov, pred_fov = _get_fov_map(predicted_points_np)  # [S, H, W] [S, H, W] [S, H, W]
    error_hfov = np.abs(gt_hfov - pred_hfov)  # [S, H, W]
    error_vfov = np.abs(gt_vfov - pred_vfov)  # [S, H, W]
    error_fov = np.abs(gt_fov - pred_fov)  # [S, H, W]

    if output_filename is not None:
        torch.save((gt_fov, pred_fov, validity_masks_np), f'{output_filename}_fov.pth')

    error_fov = error_fov[validity_masks_np]  # [N,]
    metrics_error = {
        "hFoV": float(np.median(error_hfov[validity_masks_np])),
        "vFoV": float(np.median(error_vfov[validity_masks_np])),
        "FoV": float(np.median(error_fov)),
    }

    metrics_auc = {
        f"AUC@{threshold}": auc
        for threshold, auc in compute_auc(error_fov, thresholds).items()
    }

    metrics = metrics_error | metrics_auc
    return metrics
