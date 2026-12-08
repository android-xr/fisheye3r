#!/bin/bash
# Usage: bash scripts/adapt.sh [model] [mode] [hydra overrides...]
#   model: mapanything (default) | pi3 | vggt
#   mode: slp / supervised_plus (default) | sl / supervised | ssl / self_supervised
set -e

export HYDRA_FULL_ERROR=1
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONUNBUFFERED=1
export PYTHONNODEBUGRANGES=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export OMP_NUM_THREADS=1

ROOT=$(cd $(dirname ${BASH_SOURCE[0]})/.. && pwd)
cd $ROOT
export PYTHONPATH=$ROOT:${PYTHONPATH:-}

model=${1:-mapanything}
mode_arg=${2:-slp}
if [ $# -ge 2 ]; then
    shift 2
elif [ $# -eq 1 ]; then
    shift 1
fi

case "$model" in
    mapanything|pi3|vggt) ;;
    *) echo "Unknown model: $model (expected: mapanything | pi3 | vggt)" >&2; exit 1 ;;
esac

case "$mode_arg" in
    ssl|self_supervised) mode=self_supervised ;;
    sl|supervised) mode=supervised ;;
    slp|supervised_plus) mode=supervised_plus ;;
    *) echo "Unknown mode: $mode_arg (expected: ssl | sl | slp | self_supervised | supervised | supervised_plus)" >&2; exit 1 ;;
esac

storage=${STORAGE:-$HOME/storage/local/camera3r}

if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
    GPUs=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | sed '/^$/d' | wc -l)
else
    GPUs=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo 0)
fi

pretrained=
lr=2e-5
min_lr=1e-6
warmup_epochs=0.2
epochs=20
num_calib_tokens=64

if [ $GPUs -gt 0 ]; then
    experiment=${EXPERIMENT:-output/$model/${mode}_$num_calib_tokens}
    test_initially=true
    max_num_of_imgs_per_gpu=16
    num_views=16
    num_workers=4
    print_freq=50
    eval_freq=1000
    amp=1
    if [ $GPUs -gt 1 ]; then
        launcher="torchrun --standalone --nproc_per_node=$GPUs"
        nodist=""
    else
        launcher=python
        nodist=+distributed.nodist=true
    fi
else
    experiment=${EXPERIMENT:-output/$model/debug}
    test_initially=false
    max_num_of_imgs_per_gpu=6
    num_views=3
    num_workers=2
    print_freq=1
    eval_freq=1
    amp=0
    launcher=python
    nodist=+distributed.nodist=true
fi

MODEL_ARGS=(model=$model loss=$model)
if [ "$model" = mapanything ]; then
    MODEL_ARGS+=(
        model/task=images_only
        model.encoder.gradient_checkpointing=true
        model.info_sharing.module_args.gradient_checkpointing=true
        model.pred_head.gradient_checkpointing=true
    )
else
    MODEL_ARGS+=(
        dataset.principal_point_centered=true
    )
fi

echo "Running $model adaptation ($mode) | GPUs=$GPUs | storage=$storage | experiment=$experiment"

$launcher scripts/adapt.py \
    +storage=$storage \
    $nodist \
    "${MODEL_ARGS[@]}" \
    model.pretrained=$pretrained \
    train.mode=$mode \
    test.test_initially=$test_initially \
    test.test_initially_only=false \
    train_params.epochs=$epochs \
    train_params.warmup_epochs=$warmup_epochs \
    train_params.lr=$lr \
    train_params.min_lr=$min_lr \
    train_params.max_num_of_imgs_per_gpu=$max_num_of_imgs_per_gpu \
    train_params.print_freq=$print_freq \
    train_params.eval_freq=$eval_freq \
    train_params.amp=$amp \
    dataset.num_views=$num_views \
    dataset.num_workers=$num_workers \
    train.num_calib_tokens=$num_calib_tokens \
    hydra.run.dir=$storage/$experiment \
    "$@"
