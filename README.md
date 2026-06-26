<div align="center">

  # Fisheye3R: Adapting Unified 3D Feed-Forward Foundation Models</br>to Fisheye Lenses for Active Domain Adaptation

</div>

## Overview

- [ ] Write overview.

## Paper

Official implementation of 

<b>Fisheye3R: Adapting Unified 3D Feed-Forward Foundation Models to Fisheye Lenses</b> 
<br/>
[Ruxiao Duan](https://scholar.google.com/citations?hl=en&user=QHxJoWEAAAAJ)<sup>1,2</sup>,
[Erin Hong](https://scholar.google.com/citations?user=WgLBXmQAAAAJ)<sup>2</sup>,
[Dongxu Zhao](https://scholar.google.com/citations?user=Mq62ylYAAAAJ)<sup>2</sup>,
[Eric Turner](https://scholar.google.com/citations?user=fQjTKnYAAAAJ)<sup>2</sup>,
[Alex Wong](https://scholar.google.com/citations?user=K9_XuM8AAAAJ)<sup>1</sup>,
[Yunwen Zhou](https://scholar.google.com/citations?user=y6lWwh4AAAAJ)<sup>2</sup>
<br/>
<sup>1</sup>Yale University,
<sup>2</sup>Google

[paper](https://arxiv.org/abs/2603.28896)
| [code](https://github.com/android-xr/fisheye3r)

## Datasets
- [Office-Home](https://www.hemanthdv.org/officeHomeDataset.html)
- [Visda-2017](http://ai.bu.edu/visda-2017)

## Main Files
- [src/config.py](src/config.py): parameter configurations.
- [src/data.py](src/data.py): data preprocessing and loading.
- [src/loss.py](src/loss.py): loss functions.
- [src/model.py](src/model.py): model architecture.
- [src/sampling.py](src/sampling.py): uncertainty and certainty sampling strategies.
- [src/train.py](src/train.py): model training.
- [src/transforms.py](src/transforms.py): image transformations.
- [src/uncertainty.py](src/uncertainty.py): uncertainty quantification.
- [src/utils.py](src/utils.py): utility functions.

## Getting Started

TODO

## Citation

```
@article{duan2026fisheye3r,
  title={Fisheye3R: Adapting Unified 3D Feed-Forward Foundation Models to Fisheye Lenses},
  author={Duan, Ruxiao and Hong, Erin and Zhao, Dongxu and Turner, Eric and Wong, Alex and Zhou, Yunwen},
  jounal={arXiv preprint arXiv:2603.28896},
  year={2026},
  eprint={2603.28896},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  doi={10.48550/arXiv.2603.28896},
  url={https://arxiv.org/abs/2603.28896}
}
```

