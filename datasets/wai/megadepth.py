from datasets.base.base_dataset import BaseDataset


class MegaDepthWAI(BaseDataset):
    def __init__(self, *args, k=0.1, scale=(0.7, 1.3), shift=10.0, **kwargs):
        super().__init__(
            dataset_name="megadepth",
            is_metric_scale=False,
            is_synthetic=False,
            *args,
            **kwargs,
        )
        self.k = k
        self.scale = scale
        self.shift = shift
