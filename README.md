<div align="center">
<h1>Fisheye3R: Adapting Unified 3D Feed-Forward<br>Foundation Models to Fisheye Lenses</h1>
<a href="https://arxiv.org/abs/2603.28896"><img src="https://img.shields.io/badge/arXiv-2603.28896-b31b1b" alt="arXiv"></a>
<br>
<strong>
<a href="https://scholar.google.com/citations?hl=en&user=QHxJoWEAAAAJ">Ruxiao Duan<sup>1,2</sup></a>
&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?user=WgLBXmQAAAAJ">Erin Hong<sup>2</sup></a>
&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?user=Mq62ylYAAAAJ">Dongxu Zhao<sup>2</sup></a>
&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?user=fQjTKnYAAAAJ">Eric Turner<sup>2</sup></a>
&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?user=K9_XuM8AAAAJ">Alex Wong<sup>1</sup></a>
&nbsp;&nbsp;
<a href="https://scholar.google.com/citations?user=y6lWwh4AAAAJ">Yunwen Zhou<sup>2</sup></a>
<br>
<sup>1</sup> Yale University &nbsp;&nbsp;
<sup>2</sup> Google
<br>
ECCV 2026
</strong>
</div>

## Overview

**Fisheye3R** adapts frozen feed-forward 3D foundation reconstruction models (e.g., VGGT, $\pi^3$, MapAnything) to wide field-of-view fisheye cameras by injecting lightweight learnable calibration tokens. It fully preserves the original model's performance on perspective inputs while extending them to fisheye images. Three adaptation schemes are supported: self-supervised (SSL), supervised with synthetic fisheye (SL), and supervised with mixed real and synthetic fisheye images (SL+).

## Quick Start

### Installation

```bash
git clone https://github.com/android-xr/fisheye3r.git
cd fisheye3r

# Install PyTorch for your CUDA version
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Install Fisheye3R
pip install -e .
```

### Inference

```python
import os
import torch
from safetensors.torch import load_model
from hydra import initialize_config_dir, compose
from omegaconf import OmegaConf
from models import init_model
from models.adapters.calibration_tokens import CalibrationTokens

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_str = "vggt"  # "vggt" | "pi3" | "mapanything"

# 1. Load frozen base model
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("configs")):
    cfg = compose(config_name="train", overrides=[f"model={model_str}", "+storage=/path/to/storage"])
    cfg = OmegaConf.structured(OmegaConf.to_yaml(cfg))
model = init_model(model_str, cfg.model.model_config).to(device).eval()
load_model(model, f"/path/to/storage/model/{model_str}.safetensors", strict=True)

# 2. Attach and load Fisheye3R calibration tokens
model.calib_tokens = CalibrationTokens(model, model_str, num_calib_tokens=64, encoder_calib_layers=[20, 21, 22, 23])
ckpt = torch.load("/path/to/calibration_tokens_vggt.pth", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)

# 3. Run multi-view inference (camera_model != "PINHOLE" activates calibration tokens)
views = [
    {"img": img_tensor, "data_norm_type": [cfg.model.data_norm_type], "camera_model": ["OPENCV_FISHEYE"]}
    for img_tensor in imgs  # each [1, 3, H, W]
]
with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
    predictions = model(views, memory_efficient_inference=True)
```

## Checkpoints

The lightweight calibration tokens can be downloaded from the [release](https://github.com/android-xr/fisheye3r/releases/tag/v1.0.0).

| Backbone | Size | Download |
|---|---|---|
| **VGGT** | 13.0 MB | [`calibration_tokens_vggt.pth`](https://github.com/android-xr/fisheye3r/releases/download/v1.0.0/calibration_tokens_vggt.pth) |
| **$\pi^3$** | 10.0 MB | [`calibration_tokens_pi3.pth`](https://github.com/android-xr/fisheye3r/releases/download/v1.0.0/calibration_tokens_pi3.pth) |
| **MapAnything v1.1** | 7.5 MB | [`calibration_tokens_ma.pth`](https://github.com/android-xr/fisheye3r/releases/download/v1.0.0/calibration_tokens_ma.pth) |

Download [VGGT](https://github.com/facebookresearch/vggt), [$\pi^3$](https://github.com/yyfz/Pi3), and [MapAnything](https://github.com/facebookresearch/map-anything) following their instructions and place their checkpoints as `${STORAGE}/model/{vggt,pi3,mapanything}.safetensors`.

## Data Preparation

Follow [`data_processing/README.md`](data_processing/README.md) to prepare the training and evaluation datasets (MegaDepth, ScanNet++, TartanAirV2-WB, ASE, ADT, KITTI-360) under `${STORAGE}/data`.

## Training & Evaluation

### Training

Use [`scripts/adapt.sh`](scripts/adapt.sh) to train any of the 3 backbones (`vggt`, `pi3`, `mapanything`) under any of the 3 supervision regimes (`ssl` / `self_supervised`, `sl` / `supervised`, `slp` / `supervised_plus`):

```bash
# Usage: STORAGE=/path/to/storage bash scripts/adapt.sh [model] [mode] [hydra overrides...]
STORAGE=/path/to/storage bash scripts/adapt.sh vggt slp
STORAGE=/path/to/storage bash scripts/adapt.sh pi3 ssl
STORAGE=/path/to/storage bash scripts/adapt.sh mapanything sl
```

Checkpoints are saved under `${STORAGE}/${EXPERIMENT}/checkpoints/checkpoint_{step}.pth`, and training can be resumed via flag `train.resume=true`.

### Evaluation

To evaluate a saved calibration-token checkpoint on the test benchmarks without training:

```bash
STORAGE=/path/to/storage bash scripts/adapt.sh vggt slp \
    model.pretrained=/path/to/calibration_tokens_vggt.pth \
    test.test_initially=true \
    test.test_initially_only=true
```

## Acknowledgments

This codebase is built on top of [MapAnything](https://github.com/facebookresearch/map-anything). We also thank the authors of [VGGT](https://github.com/facebookresearch/vggt), [$\pi^3$](https://github.com/yyfz/Pi3) for their open-source models.

## Citation

```bibtex
@article{duan2026fisheye3r,
  title={Fisheye3R: Adapting Unified 3D Feed-Forward Foundation Models to Fisheye Lenses},
  author={Duan, Ruxiao and Hong, Erin and Zhao, Dongxu and Turner, Eric and Wong, Alex and Zhou, Yunwen},
  booktitle={European Conference on Computer Vision},
  year={2026},
  organization={Springer}
}
```
