import gc
from glob import glob
import json
import math
import os
import re
from collections import defaultdict
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from datasets import get_train_data_loader, get_test_data_loader
from models import init_model
from models.adapters.calibration_tokens import CalibrationTokens
from train.losses import *
from utils import train_tools
from utils.inference import loss_of_one_batch_multi_view
from utils.train_tools import NativeScalerWithGradNormCount as NativeScaler, dist_barrier
from omegaconf import OmegaConf
import torch.distributed as dist
from tqdm import tqdm
import matplotlib.pyplot as plt
from evaluation import evaluate_pose, evaluate_depth, evaluate_point, evaluate_fov
from evaluation.utils import calculate_auc_np
from safetensors.torch import load_model


@torch.no_grad()
def test(args, model, test_dataloaders, results, step, rank, world_size, device):
    model.eval()
    local_metrics = []
    local_pose_angular_errors = defaultdict(list)

    output_path = f'{args.output_dir}/output/step{step}'
    if rank == 0:
        os.makedirs(output_path, exist_ok=True)
    dist_barrier()

    for dataset_name, test_dataloader in test_dataloaders.items():
        if hasattr(test_dataloader, "dataset") and hasattr(test_dataloader.dataset, "set_epoch"):
            test_dataloader.dataset.set_epoch(0)
        if hasattr(test_dataloader, "sampler") and hasattr(test_dataloader.sampler, "set_epoch"):
            test_dataloader.sampler.set_epoch(0)
        if hasattr(test_dataloader, "batch_sampler") and hasattr(test_dataloader.batch_sampler, "set_epoch"):
            test_dataloader.batch_sampler.set_epoch(0)

        for batch_index, batch in enumerate(tqdm(test_dataloader, desc=f"Test {dataset_name} [Step {step}]", ncols=100, disable=rank != 0)):
            """
            batch: list of S dict
                dataset [B,]
                label [B,]
                instance [B,]
                idx 3 x [B,]
                is_metric_scale [B,]
                is_synthetic [B,]
                true_shape [B, 2]
                data_norm_type [B,]
                rng [B,]

                camera_model [B,]
                camera_pose [B, 4, 4]
                camera_pose_quats [B, 4]
                camera_pose_trans [B, 3]

                view_{camera}
                    img [B, 3, H, W]
                    img_raw [B, 3, H, W]
                    valid_mask [B, H, W]
                    non_ambiguous_mask [B, H, W]
                    ray_directions_cam [B, H, W, 3]
                    depth_along_ray [B, H, W, 1]
                    depthmap [B, H, W, 1]
                    pts3d_cam [B, H, W, 3]
                    pts3d [B, H, W, 3]

            predictions: list of S dict
                metric_scaling_factor [B, 1]
                cam_trans [B, 3]
                cam_quats [B, 4]

                ray_directions [B, H, W, 3]
                depth_along_ray [B, H, W, 1]
                pts3d_cam [B, H, W, 3]
                pts3d [B, H, W, 3]

                conf [B, H, W]
                non_ambiguous_mask [B, H, W]
                non_ambiguous_mask_logits [B, H, W]
            """
            views_camera = [view.get("view_fisheye") or view["view_perspective"] for view in batch]
            (B, _, H, W), S = views_camera[0]["img"].shape, len(batch)

            images = torch.stack([view['img'] for view in views_camera], dim=1).to(device, non_blocking=True)  # [B, S, 3, H, W]
            images_raw = torch.stack([view['img_raw'] for view in views_camera], dim=1)  # [B, S, 3, H, W]
            validity_masks = torch.stack([view['valid_mask'] for view in views_camera], dim=1).to(device, non_blocking=True)  # [B, S, H, W]
            camera_poses = torch.stack([view['camera_pose'] for view in batch], dim=1).to(device, non_blocking=True)  # [B, S, 4, 4]
            ray_directions_cam = torch.stack([view['ray_directions_cam'] for view in views_camera], dim=1).to(device, non_blocking=True)  # [B, S, H, W, 3]
            depths = torch.stack([view['depth_along_ray'].squeeze(-1) for view in views_camera], dim=1).to(device, non_blocking=True)  # [B, S, H, W]
            camera_points = torch.stack([view['pts3d_cam'] for view in views_camera], dim=1)  # [B, S, H, W, 3]
            world_points = torch.stack([view['pts3d'] for view in views_camera], dim=1)  # [B, S, H, W, 3]

            datasets = np.array([view['dataset'] for view in batch]).T  # [B, S]
            sequences = np.array([view["label"] for view in batch]).T  # [B, S]
            instances = np.array([view["instance"] for view in batch]).T  # [B, S]
            data_norm_types = np.array([view['data_norm_type'] for view in batch]).T  # [B, S]
            camera_models = np.array([view["camera_model"] for view in batch]).T  # [B, S]

            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                predictions = model(
                    views=[{
                        "img": images[:, s],  # [B, 3, H, W]
                        "data_norm_type": data_norm_types[:, s],  # [B,]
                        "dataset": datasets[:, s],  # [B,]
                        "camera_model": camera_models[:, s],  # [B,]
                        "ray_directions_cam": ray_directions_cam[:, s],  # [B, H, W, 3]
                    } for s in range(S)],
                    memory_efficient_inference=True,
                )

            predicted_trans = torch.stack([prediction['cam_trans'] for prediction in predictions], dim=1)  # [B, S, 3]
            predicted_quats = torch.stack([prediction['cam_quats'] for prediction in predictions], dim=1)  # [B, S, 4]
            predicted_poses_c2w = torch.cat([predicted_trans, predicted_quats, torch.zeros((B, S, 2)).to(predicted_trans)], dim=-1)  # [B, S, 9]
            predicted_depths = torch.stack([prediction['depth_along_ray'].squeeze(-1) for prediction in predictions], dim=1)  # [B, S, H, W]
            predicted_camera_points = torch.stack([prediction['pts3d_cam'] for prediction in predictions], dim=1)  # [B, S, H, W, 3]
            predicted_points = torch.stack([prediction['pts3d'] for prediction in predictions], dim=1)  # [B, S, H, W, 3]

            for b in range(B):
                assert len(set(sequences[b])) == 1, 'Frames are from different sequences'
                sequence = sequences[b, 0].item()
                instance = instances[b, 0].item()
                output_filename = f'{output_path}/{dataset_name}_{sequence}_{instance.split(os.sep)[-1]}'
                validity_mask = validity_masks[b]  # [S, H, W]

                pose_distance_metrics = {}

                if S >= 3:
                    (rel_rangle_deg, rel_tangle_deg), pose_distance_metrics = evaluate_pose(
                        gt_extrinsics_c2w=camera_poses[b],  # [S, 4, 4]
                        predicted_poses_c2w=predicted_poses_c2w[b],  # [S, 9]
                    )
                    local_pose_angular_errors[(dataset_name, 'rotation')].extend(rel_rangle_deg)
                    local_pose_angular_errors[(dataset_name, 'translation')].extend(rel_tangle_deg)

                depth_metrics = {
                    f'{align}_{k}': v
                    for align in ['scale', 'scale&shift', 'median']
                    for k, v in evaluate_depth(
                        gt_depth=depths[b],  # [S, H, W]
                        predicted_depth=predicted_depths[b],  # [S, H, W]
                        validity_mask=validity_mask,  # [S, H, W]
                        align=align,
                    ).items()
                }

                if args.test.save_outputs:
                    figsize = 3
                    S_ = min(S, 6)
                    fig, axes = plt.subplots(3, S_, figsize=(S_ * figsize, 3 * figsize))
                    for s in range(S_):
                        image_raw_s = images_raw[b, s].permute(1, 2, 0).detach().cpu()  # [H, W, 3]
                        gt_depth_s = depths[b, s].detach().cpu()  # [H, W]
                        predicted_depth_s = predicted_depths[b, s].detach().cpu()  # [H, W]
                        ax = axes[0, s] if S_ > 1 else axes[0]
                        ax.imshow(image_raw_s)
                        ax = axes[1, s] if S_ > 1 else axes[1]
                        ax.imshow(gt_depth_s, cmap='jet', vmin=torch.quantile(gt_depth_s, 0.01).item(), vmax=torch.quantile(gt_depth_s, 0.99).item())
                        ax = axes[2, s] if S_ > 1 else axes[2]
                        ax.imshow(predicted_depth_s, cmap='jet', vmin=torch.quantile(predicted_depth_s, 0.01).item(), vmax=torch.quantile(predicted_depth_s, 0.99).item())
                    for ax in axes.flatten():
                        ax.axis('off')
                    plt.tight_layout()
                    plt.savefig(f'{output_filename}_depth.jpg', dpi=300)
                    plt.close('all')
                    torch.save((depths[b], predicted_depths[b]), f'{output_filename}_depth.pth')

                point_metrics = evaluate_point(
                    gt_points=world_points[b],  # [S, H, W, 3]
                    pd_camera_points=predicted_camera_points[b],  # [S, H, W, 3]
                    pd_points=predicted_points[b],  # [S, H, W, 3]
                    validity_masks=validity_mask,  # [S, H, W]
                    rank=rank,
                    images=images_raw[b],  # [S, 3, H, W]
                    output_filename=output_filename if args.test.save_outputs else None,
                    eval_normal=True,
                    ray_directions=ray_directions_cam[b],  # [S, H, W, 3]
                )

                fov_metrics = evaluate_fov(
                    gt_points=camera_points[b],  # [S, H, W, 3]
                    predicted_points=predicted_camera_points[b],  # [S, H, W, 3]
                    validity_masks=validity_mask,  # [S, H, W]
                    thresholds=args.test.fov_thresholds,
                )

                local_metrics.append({'dataset_name': dataset_name} | pose_distance_metrics | depth_metrics | point_metrics | fov_metrics)

                with open(f'{output_filename}_instances.json', 'w') as file:
                    json.dump({
                        'dataset': dataset_name,
                        'sequence': sequence,
                        'instances': instances[b].tolist(),  # [S,]
                        'metrics': local_metrics[-1],
                    }, file, indent=4)

    if world_size > 1:
        global_metrics = [None] * world_size
        dist.all_gather_object(global_metrics, local_metrics)
        global_metrics = [metrics for local_metrics in global_metrics for metrics in local_metrics]
    else:
        global_metrics = local_metrics

    dataset_names = set([metrics["dataset_name"] for metrics in global_metrics])

    if world_size > 1:
        global_pose_angular_errors = [None] * world_size
        dist.all_gather_object(global_pose_angular_errors, local_pose_angular_errors)
        all_pose_angular_errors = defaultdict(list)
        for rank_pose_angular_errors in global_pose_angular_errors:
            for key, errors in rank_pose_angular_errors.items():
                all_pose_angular_errors[key].extend(errors)
        global_pose_angular_errors = all_pose_angular_errors
    else:
        global_pose_angular_errors = local_pose_angular_errors

    if rank == 0:
        for dataset_name in dataset_names:
            dataset_metrics = [metrics for metrics in global_metrics if metrics["dataset_name"] == dataset_name]
            eval_pose = bool(global_pose_angular_errors.get((dataset_name, "rotation")))

            pose_angular_metrics = {}
            if eval_pose:
                rotation_errors = np.array(global_pose_angular_errors[(dataset_name, 'rotation')])
                translation_errors = np.array(global_pose_angular_errors[(dataset_name, 'translation')])
                for threshold in args.test.pose_thresholds:
                    pose_angular_metrics[f"RRA@{threshold}"] = np.mean(rotation_errors < threshold).item()
                    pose_angular_metrics[f"RTA@{threshold}"] = np.mean(translation_errors < threshold).item()
                    pose_angular_metrics[f"AUC@{threshold}"] = calculate_auc_np(rotation_errors, translation_errors, max_threshold=threshold)[0]

            pose_distance_metrics = {
                key: np.mean([metrics[key] for metrics in dataset_metrics if key in metrics]).item()
                for key in ["ATE", "RPEt", "RPEr"]
            } if eval_pose else {}

            depth_metrics = {
                f'{align}_{key}': np.average(
                    [metrics[f'{align}_{key}'] for metrics in dataset_metrics],
                    weights=[metrics[f"{align}_valid_pixels"] for metrics in dataset_metrics]
                ).item()
                for align in ['scale', 'scale&shift', 'median']
                for key in ["AbsRel", "MAE", "RMSE", "Delta1", "Delta2", "Delta3"]
            }

            point_metrics = {
                key: np.mean([metrics[key] for metrics in dataset_metrics if key in metrics]).item()
                for key in ["Accuracy", "Completeness", "ChamferDistance", "NormalConsistency"]
            }

            fov_metrics = {
                key: np.mean([metrics[key] for metrics in dataset_metrics if key in metrics]).item()
                for key in ["hFoV", "vFoV", "FoV"] + [f"AUC@{threshold}" for threshold in args.test.fov_thresholds]
            }

            for task, metrics in {
                'pose': pose_angular_metrics | pose_distance_metrics,
                'depth': depth_metrics,
                'point': point_metrics,
                'fov': fov_metrics,
            }.items():
                for metric_name, metric_value in metrics.items():
                    results[f"test/{dataset_name}/{task}/{metric_name}"].append((step, metric_value))

            summary = {
                "AUC@30": pose_angular_metrics.get("AUC@30"), "RRA@5": pose_angular_metrics.get("RRA@5"), "RTA@5": pose_angular_metrics.get("RTA@5"),
                "AbsRel(s)": depth_metrics.get("scale_AbsRel"), "Delta1(s)": depth_metrics.get("scale_Delta1"),
                "Chamfer": point_metrics.get("ChamferDistance"), "FoVerr": fov_metrics.get("FoV"),
            }

        with open(f"{args.output_dir}/results.json", "w") as file:
            json.dump(results, file, sort_keys=True, indent=4)

    model.train()
    dist_barrier()

def adapt(args):
    train_tools.init_distributed_mode(args.distributed)
    rank = train_tools.get_rank()
    world_size = train_tools.get_world_size()

    if rank == 0:
        os.makedirs(f'{args.output_dir}/checkpoints', exist_ok=True)
        OmegaConf.save(config=args, f=f'{args.output_dir}/args.yaml')
        import evo.main_ape as main_ape; import evo.main_rpe as main_rpe; from evo.core import sync; from evo.core.metrics import PoseRelation, Unit
    dist_barrier()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = args.train_params.seed + train_tools.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = not args.train_params.disable_cudnn_benchmark

    train_dataloader = get_train_data_loader(
        dataset=args.dataset.train_datasets,
        max_num_of_imgs_per_gpu=args.train_params.max_num_of_imgs_per_gpu,
        num_workers=args.dataset.num_workers,
        pin_mem=torch.cuda.is_available(), shuffle=True, drop_last=True,
    )
    test_dataloaders = {
        dataset.split("(")[0].strip().split(" @ ")[-1] + (
            " " + dataset.split("camera_ratios=")[-1].split(")")[0] + ")" if 'camera_ratios' in dataset
            else ""
        ): get_test_data_loader(
            dataset=dataset,
            batch_size=args.train_params.max_num_of_imgs_per_gpu // args.dataset.num_views,
            num_workers=args.dataset.num_workers,
            pin_mem=torch.cuda.is_available(),
        )
        for dataset in args.dataset.test_datasets.split("+") if "(" in dataset
    }

    model = init_model(args.model.model_str, args.model.model_config, torch_hub_force_reload=False)
    model.to(device)
    checkpoint_base_path = f'{args.storage}/model/{args.model.model_str}.safetensors'
    assert os.path.exists(checkpoint_base_path), f'Base model missing at: {checkpoint_base_path}'
    missing_keys, unexpected_keys = load_model(model, checkpoint_base_path, strict=True)
    print(f"Loaded from: {checkpoint_base_path}")

    assert args.train.masked_attention or args.train.mode != "self_supervised", "self_supervised needs masked attention (frozen-model pass)"
    model.calib_tokens = CalibrationTokens(
        model,
        args.model.model_str,
        num_calib_tokens=args.train.num_calib_tokens,
        encoder_calib_layers=args.train.encoder_calib_layers,
        masked_attention=args.train.masked_attention,
    )
    if args.model.get("pretrained"):
        checkpoint = torch.load(args.model.pretrained, map_location=device, weights_only=False)
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        assert not unexpected_keys and not any(k.startswith("calib_tokens.") for k in missing_keys), f"{args.model.pretrained}: {unexpected_keys}"
        print(f"Loaded calibration tokens from: {args.model.pretrained}")

    for name, param in model.named_parameters():
        param.requires_grad_("calib_tokens" in name)
    N_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    N = sum(p.numel() for p in model.parameters())
    print(f"Trainable Parameters: {N_trainable:,} / {N:,}")
    keys_trainable = {n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad}

    if args.distributed.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.distributed.gpu], find_unused_parameters=args.train.find_unused_parameters, static_graph=False)
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    start_epoch = 0
    step = 0
    results = defaultdict(list)
    steps_per_epoch = len(train_dataloader)

    resume_checkpoint = None
    if args.train.resume:
        candidates = []
        for path in glob(f"{args.output_dir}/checkpoints/checkpoint_*.pth"):
            match = re.fullmatch(r"checkpoint_(\d+)\.pth", os.path.basename(path))
            if match:
                candidates.append((int(match.group(1)), path))
        for _, path in sorted(candidates, reverse=True):
            try:
                resume_checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                break
            except Exception as e:
                print(f"[RESUME] Failed to load {path}: {e}", flush=True)
        if resume_checkpoint is not None:
            missing_keys, unexpected_keys = model_without_ddp.load_state_dict(resume_checkpoint["model"], strict=False)
            assert not unexpected_keys, f"Unexpected keys in {path}: {unexpected_keys}"
            assert not any(k in missing_keys for k in keys_trainable), f"Trainable params missing in {path}"
            start_epoch = resume_checkpoint["step"] // steps_per_epoch
            step = start_epoch * steps_per_epoch
            if rank == 0 and os.path.isfile(f"{args.output_dir}/results.json"):
                with open(f"{args.output_dir}/results.json") as file:
                    for key, values in json.load(file).items():
                        results[key] = [value for value in values if value[0] <= step]
            print(f"[RESUME] Resumed from {path} (checkpoint step {resume_checkpoint['step']}) -> epoch {start_epoch}, step {step}", flush=True)

    if args.test.test_initially and resume_checkpoint is None:
        test(args, model, test_dataloaders, results, step, rank, world_size, device)
    if args.test.test_initially_only:
        return

    param_groups, param_groups_name_to_idx_map, param_groups_idx_to_name_map = train_tools.get_parameter_groups(
        model_without_ddp,
        args.train_params.lr,
        args.train_params.weight_decay,
        submodule_configs=args.train_params.submodule_configs,
        warn_not_in_submodule=args.train_params.warn_not_in_submodule,
    )
    criterion = eval(args.loss.criterion).to(device)
    optimizer = torch.optim.AdamW(param_groups, lr=args.train_params.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler()
    accum_iter = args.train_params.accum_iter
    print_freq = args.train_params.print_freq
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        loss_scaler.load_state_dict(resume_checkpoint["scaler"])

    for epoch in range(start_epoch, args.train_params.epochs):
        if hasattr(train_dataloader, "dataset") and hasattr(train_dataloader.dataset, "set_epoch"):
            train_dataloader.dataset.set_epoch(epoch)
        if hasattr(train_dataloader, "sampler") and hasattr(train_dataloader.sampler, "set_epoch"):
            train_dataloader.sampler.set_epoch(epoch)
        if hasattr(train_dataloader, "batch_sampler") and hasattr(train_dataloader.batch_sampler, "set_epoch"):
            train_dataloader.batch_sampler.set_epoch(epoch)
        total = len(train_dataloader)

        optimizer.zero_grad()

        pbar = tqdm(train_dataloader, desc=f"Train [Epoch {epoch}]", ncols=100, disable=rank != 0)
        for local_step, batch in enumerate(pbar):
            """
            batch: list of S dict
                dataset [B,]
                label [B,]
                instance [B,]
                idx 3 x [B,]
                is_metric_scale [B,]
                is_synthetic [B,]
                true_shape [B, 2]
                data_norm_type [B,]
                rng [B,]

                camera_model [B,]
                camera_pose [B, 4, 4]
                camera_pose_quats [B, 4]
                camera_pose_trans [B, 3]
                grid_fisheye2perspective [B, H, W, 2]

                view_{camera}
                    img [B, 3, H, W]
                    img_raw [B, 3, H, W]
                    valid_mask [B, H, W]
                    non_ambiguous_mask [B, H, W]
                    ray_directions_cam [B, H, W, 3]
                    depth_along_ray [B, H, W, 1]
                    depthmap [B, H, W, 1]
                    pts3d_cam [B, H, W, 3]
                    pts3d [B, H, W, 3]
            """
            n_views = len(batch)
            if local_step % accum_iter == 0:
                train_tools.adjust_learning_rate(optimizer, epoch + local_step / total, args.train_params, param_groups_idx_to_name_map, args.train_params.submodule_configs)

            loss, loss_details = loss_of_one_batch_multi_view(batch, model, criterion, device, use_amp=bool(args.train_params.amp), amp_dtype=args.train_params.amp_dtype, ret="loss", mode=args.train.mode)
            if n_views > 2:
                loss = loss * (2 / n_views)
            loss /= accum_iter
            if rank == 0:
                pbar.set_postfix(loss=f"{loss.detach().item():.4f}", refresh=False)
            gradient_norm = loss_scaler(loss, optimizer, parameters=model.parameters(), update_grad=(local_step + 1) % accum_iter == 0, clip_grad=1.0)

            if (local_step + 1) % accum_iter == 0:
                optimizer.zero_grad()

            step += 1
            if step % (accum_iter * print_freq) == 0:
                loss = train_tools.all_reduce_mean(loss.item())
                assert math.isfinite(loss) and loss <= args.train_params.max_loss_value, f"Loss is {loss}, stopping training"
                if rank == 0:
                    results["train/loss"].append((step, loss))
                    for name, val in loss_details.items():
                        results[f"train/loss/{name}"].append((step, val))
                    if torch.is_tensor(gradient_norm) and gradient_norm.numel() == 1:
                        results["train/gradient_norm"].append((step, gradient_norm.item()))
                    for name in param_groups_name_to_idx_map:
                        results[f"train/lr/{name}"].append((step, optimizer.param_groups[param_groups_name_to_idx_map[name][0]]["lr"]))
                    max_mem_gib = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                    results["time/max_mem_gib"].append((step, max_mem_gib))

            del loss, loss_details, batch
            if step % args.train_params.clean_freq == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if step % args.train_params.eval_freq == 0 or step == args.train_params.epochs * total:
                if rank == 0:
                    checkpoint_path = f'{args.output_dir}/checkpoints/checkpoint_{step}.pth'
                    torch.save({
                        "model": {k: v for k, v in model_without_ddp.state_dict().items() if k in keys_trainable},
                        "optimizer": optimizer.state_dict(),
                        "scaler": loss_scaler.state_dict(),
                        "args": args,
                        "epoch": epoch,
                        "step": step,
                    }, checkpoint_path)
                test(args, model, test_dataloaders, results, step, rank, world_size, device)
