import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree as KDTree
from .utils import umeyama


def evaluate_accuracy(gt_points, pd_points, gt_normals=None, pd_normals=None, workers=-1):
    distances, idx = KDTree(gt_points).query(pd_points, workers=workers)
    if gt_normals is not None and pd_normals is not None:
        normal_dot = np.abs(np.sum(gt_normals[idx] * pd_normals, axis=-1))
        return np.mean(distances).item(), np.median(distances).item(), np.mean(normal_dot).item(), np.median(normal_dot).item()
    return np.mean(distances).item(), np.median(distances).item(), 0.0, 0.0

def evaluate_completeness(gt_points, pd_points, gt_normals=None, pd_normals=None, workers=-1):
    distances, idx = KDTree(pd_points).query(gt_points, workers=workers)
    if gt_normals is not None and pd_normals is not None:
        normal_dot = np.abs(np.sum(gt_normals * pd_normals[idx], axis=-1))
        return np.mean(distances).item(), np.median(distances).item(), np.mean(normal_dot).item(), np.median(normal_dot).item()
    return np.mean(distances).item(), np.median(distances).item(), 0.0, 0.0

def evaluate_point(gt_points, pd_points, validity_masks, rank=0, images=None, output_filename=None, eval_normal=False, ray_directions=None, pd_camera_points=None):
    if images is not None and output_filename is not None:
        images = images.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()  # [S, H, W, 3]

    gt_points, pd_points, validity_masks = [tensor.cpu().numpy() for tensor in [gt_points, pd_points, validity_masks]]  # [S, H, W, 3] [S, H, W, 3] [S, H, W]
    assert validity_masks.any().item(), "No valid pixels"
    c, R, t = umeyama(pd_points[validity_masks].T, gt_points[validity_masks].T)  # [] [3, 3] [3, 1]
    pd_points = c * np.einsum('nhwj, ij -> nhwi', pd_points, R) + t.T  # [S, H, W, 3]

    if images is not None and output_filename is not None and ray_directions is not None and 'KITTI360WAI' in output_filename:
        # KITTI-360 GT depth is a sparse; additionally save the dense point cloud
        mask = (ray_directions[..., -1] > 0).cpu().numpy() & (images != 0).any(axis=-1)  # [S, H, W]
        pd_pcd_dense = o3d.geometry.PointCloud()
        pd_pcd_dense.points = o3d.utility.Vector3dVector(pd_points[mask])  # [N, 3]
        pd_pcd_dense.colors = o3d.utility.Vector3dVector(images[mask])  # [N, 3]
        o3d.io.write_point_cloud(f"{output_filename}_point_pd_dense.ply", pd_pcd_dense)

    pd_points = pd_points[validity_masks].reshape(-1, 3)  # [N, 3]
    gt_points = gt_points[validity_masks].reshape(-1, 3)  # [N, 3]

    device = o3d.core.Device(f"CUDA:{rank}" if o3d.core.cuda.is_available() else "CPU:0")
    gt_pcd = o3d.t.geometry.PointCloud(device)
    gt_pcd.point.positions = o3d.core.Tensor(gt_points, o3d.core.float32, device)
    pd_pcd = o3d.t.geometry.PointCloud(device)
    pd_pcd.point.positions = o3d.core.Tensor(pd_points, o3d.core.float32, device)

    pd_pcd = pd_pcd.transform(o3d.t.pipelines.registration.icp(
        pd_pcd, gt_pcd, 0.1, o3d.core.Tensor(np.eye(4), o3d.core.float64, device),
        o3d.t.pipelines.registration.TransformationEstimationPointToPoint()
    ).transformation)
    pd_points = pd_pcd.point.positions.cpu().numpy()

    if eval_normal:
        pd_pcd.estimate_normals()
        gt_pcd.estimate_normals()
        pd_normals = pd_pcd.point.normals.cpu().numpy()  # [N, 3]
        gt_normals = gt_pcd.point.normals.cpu().numpy()  # [N, 3]
    else:
        pd_normals = None
        gt_normals = None

    accuracy, accuracy_median, nc1, nc1_median = evaluate_accuracy(gt_points, pd_points, gt_normals, pd_normals)
    completeness, completeness_median, nc2, nc2_median = evaluate_completeness(gt_points, pd_points, gt_normals, pd_normals)

    if images is not None and output_filename is not None:
        colors = o3d.core.Tensor(images[validity_masks].reshape(-1, 3), o3d.core.float32, device)  # [N, 3]
        gt_pcd.point.colors = colors
        pd_pcd.point.colors = colors
        o3d.io.write_point_cloud(f"{output_filename}_point_gt.ply", gt_pcd.to_legacy())
        o3d.io.write_point_cloud(f"{output_filename}_point_pd.ply", pd_pcd.to_legacy())

    return {
        "Accuracy": accuracy,
        "Accuracy-median": accuracy_median,
        "Completeness": completeness,
        "Completeness-median": completeness_median,
        "ChamferDistance": (accuracy + completeness) / 2,
        "ChamferDistance-median": (accuracy_median + completeness_median) / 2,
        "NormalConsistency1": nc1,
        "NormalConsistency1-median": nc1_median,
        "NormalConsistency2": nc2,
        "NormalConsistency2-median": nc2_median,
        "NormalConsistency": (nc1 + nc2) / 2,
        "NormalConsistency-median": (nc1_median + nc2_median) / 2,
    }
