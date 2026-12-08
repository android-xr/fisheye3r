import torch
import numpy as np
from .utils import absolute_value_scaling2


def evaluate_depth(gt_depth, predicted_depth, validity_mask, align='median'):
    num_valid_pixels = torch.sum(validity_mask).item()
    assert num_valid_pixels, "No valid pixels"

    predicted_depth = predicted_depth[validity_mask]
    gt_depth = gt_depth[validity_mask]

    if align == 'scale&shift':
        s_init = (torch.median(gt_depth) / torch.median(predicted_depth)).item()
        s, t = absolute_value_scaling2(predicted_depth, gt_depth, s_init=s_init)
        predicted_depth = s * predicted_depth + t
    elif align == 'scale':
        dot_pred_gt = torch.nanmean(gt_depth)
        dot_pred_pred = torch.nanmean(predicted_depth)
        s = dot_pred_gt / dot_pred_pred
        for _ in range(10):
            residuals = s * predicted_depth - gt_depth
            abs_residuals = residuals.abs() + 1e-8
            weights = 1.0 / abs_residuals
            weighted_dot_pred_gt = torch.sum(weights * predicted_depth * gt_depth)
            weighted_dot_pred_pred = torch.sum(weights * predicted_depth**2)
            s = weighted_dot_pred_gt / weighted_dot_pred_pred
        s = s.clamp(min=1e-3)
        s = s.detach()
        predicted_depth = s * predicted_depth
    elif align == 'metric':
        predicted_depth = predicted_depth
    elif align == 'median':
        s = torch.median(gt_depth) / torch.median(predicted_depth)
        predicted_depth *= s
    else:
        raise ValueError(f'Unknown alignment method: {align}')

    abs_rel = torch.mean(torch.abs(predicted_depth - gt_depth) / gt_depth).item()
    sq_rel = torch.mean(((predicted_depth - gt_depth) ** 2) / gt_depth).item()
    mae = torch.mean(torch.abs(predicted_depth - gt_depth)).item()
    rmse = torch.sqrt(torch.mean((predicted_depth - gt_depth) ** 2)).item()
    predicted_depth = torch.clamp(predicted_depth, min=1e-5)
    log_rmse = torch.sqrt(torch.mean((torch.log(predicted_depth) - torch.log(gt_depth)) ** 2)).item()
    max_ratio = torch.maximum(predicted_depth / gt_depth, gt_depth / predicted_depth)
    delta_1 = torch.mean((max_ratio < 1.25).float()).item()
    delta_2 = torch.mean((max_ratio < 1.25 ** 2).float()).item()
    delta_3 = torch.mean((max_ratio < 1.25 ** 3).float()).item()

    return {
        "AbsRel": abs_rel,
        "SqRel": sq_rel,
        "MAE": mae,
        "RMSE": rmse,
        "LogRMSE": log_rmse,
        "Delta1": delta_1,
        "Delta2": delta_2,
        "Delta3": delta_3,
        "valid_pixels": num_valid_pixels,
    }
