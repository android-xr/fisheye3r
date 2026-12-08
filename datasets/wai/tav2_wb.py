from datasets.base.base_dataset import BaseDataset


class TartanAirV2WBWAI(BaseDataset):
    def __init__(self, *args, k=0.1, scale=(0.7, 1.3), shift=10.0, **kwargs):
        super().__init__(
            dataset_name="tav2_wb",
            is_metric_scale=True,
            is_synthetic=True,
            *args,
            **kwargs,
        )
        self.k = k
        self.scale = scale
        self.shift = shift
        self.clip_depth_percentile = 95
