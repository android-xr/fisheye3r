# Data Preprocessing Steps

We process perspective and fisheye datasets into [WorldAI (WAI) format](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md). All processed datasets are saved into `$STORAGE/data`, where `$STORAGE` is the storage folder.

## ADT

1. Download [ADT](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/dataset_download) to `$STORAGE/data_raw/adt`.
2. Run the setup script to process each scene:
    ```
    cd data_processing/adt
    python setup.py \
        --root_path=$STORAGE/data_raw/adt \
        --output_dir=$STORAGE/data/adt \
        --scene_name=$scene_name
    ```
3. Run [covisibility script](https://github.com/facebookresearch/map-anything/blob/main/data_processing/wai_processing/scripts/covisibility.py) on ADT.

Final structure of `$STORAGE/data/adt`:
```
$STORAGE/data/adt/<scene_name>/
├── covisibility/v0/
│   └── pairwise_covisibility--<N>x<N>.npy
├── images/
│   └── <frame_name>.jpg
├── images_distorted/
│   └── <frame_name>.jpg
├── depth/
│   └── <frame_name>.exr
├── depth_distorted/
│   └── <frame_name>.exr
├── rays_distorted.exr
├── scene_meta.json
└── scene_meta_distorted.json
```

## ASE

1. Download [ASE](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset/ase_download_dataset) to `$STORAGE/data_raw/ase`.
2. Run the setup script to process each scene:
    ```
    cd data_processing/ase
    python setup.py \
        --root_path=$STORAGE/data_raw/ase \
        --output_dir=$STORAGE/data/ase \
        --scene_name=$scene_name
    ```
3. Download covisibility data from [HuggingFace](https://huggingface.co/datasets/facebook/map-anything/tree/main/wai_data/ase) and save them to corresponding folders in `$STORAGE/data/ase`.

Final structure of `$STORAGE/data/ase`:
```
$STORAGE/data/ase/<scene_name>/
├── covisibility/v0/
│   └── pairwise_covisibility--<N>x<N>.npy
├── images/
│   └── <frame_name>.jpg
├── images_distorted/
│   └── <frame_name>.jpg
├── depth/
│   └── <frame_name>.exr
├── depth_distorted/
│   └── <frame_name>.exr
├── rays_distorted.exr
├── scene_meta.json
└── scene_meta_distorted.json
```

## KITTI360

1. Download [KITTI360](https://www.cvlibs.net/datasets/kitti-360) to `$STORAGE/data_raw/kitti360`.
2. For each scene `$seq` and camera `$cam`, render Euclidean depth and save to `$STORAGE/data_raw/kitti360`:
    ```
    cd data_processing/kitti360/kitti360Scripts
    export KITTI360_DATASET=$STORAGE/data_raw/kitti360
    python render.py --seq $seq --cam $cam
    ```
3. Run the setup script:
    ```
    cd data_processing/kitti360
    python setup.py \
        --root-path=$STORAGE/data_raw/kitti360 \
        --output-dir=$STORAGE/data/kitti360
    ```
4. Generate ray directions:
    ```
    cd data_processing/kitti360
    python generate_rays.py --output-dir $STORAGE/data/kitti360
    ```

Final structure of `$STORAGE/data/kitti360`:
```
$STORAGE/data/kitti360/
├── <sequence>/
│   ├── images/
│   │   └── <frame>_<camera>.jpg
│   ├── depth/
│   │   └── <frame>_<camera>.exr
│   └── scene_meta.json
├── rays_distorted_02.exr
└── rays_distorted_03.exr
```

## MegaDepth

Follow [instructions](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md) to prepare MegaDepth.

Final structure of `$STORAGE/data/megadepth`:
```
$STORAGE/data/megadepth/<scene_name>/
├── covisibility/v0/
│   └── pairwise_covisibility--<N>x<N>.npy
├── images/
│   └── <frame_name>.JPG
├── depth/
│   └── <frame_name>.exr
├── moge/v0/mask/moge2/
│   └── <frame_name>.png
└── scene_meta.json
```

## ScanNet++

1. Download [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) to `$STORAGE/data_raw/scannetppv2`.
2. Follow [steps](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md) to process ScanNet++ and save to `$STORAGE/data/scannetppv2`.
3. Configure `data_processing/scannetppv2/common/configs/render.yml` and then render fisheye depth maps following [ScanNet++](https://github.com/scannetpp/scannetpp) with [renderpy](https://github.com/liu115/renderpy). Run the rendering script to generate fisheye depth and ray directions:
    ```bash
    cd data_processing/scannetppv2
    pip install -e renderpy
    python -m common.render common/configs/render.yml
    ```
4. Add links to `rendered_depth_distorted` files to `scene_meta_distorted.json` per scene.

Final structure of `$STORAGE/data/scannetppv2`:
```
$STORAGE/data/scannetppv2/<scene_name>/
├── covisibility/v0/
│   └── pairwise_covisibility--<N>,<N>.npy
├── images/
│   └── <frame_name>.jpg
├── images_distorted/
│   └── <frame_name>.jpg
├── rendered_depth/
│   └── <frame_name>.exr
├── rendered_depth_distorted/
│   └── <frame_name>.exr
├── rays_distorted.exr
├── scene_meta.json
└── scene_meta_distorted.json
```

## TartanAirV2-WB

Follow [instructions](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md) to prepare the perspective TartanAirV2-WB dataset.

Final structure of `$STORAGE/data/tav2_wb`:
```
$STORAGE/data/tav2_wb/<scene_name>/
├── covisibility/v0/
│   └── pairwise_covisibility--<N>x<N>.npy
├── images/
│   └── <frame_name>.png
├── depth/
│   └── <frame_name>.exr
├── moge/v0/mask/moge2/
│   └── <frame_name>.png
└── scene_meta.json
```
