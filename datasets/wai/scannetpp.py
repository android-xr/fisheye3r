from datasets.base.base_dataset import BaseDataset


class ScanNetPPWAI(BaseDataset):
    def __init__(self, *args, k=0.1, scale=(0.7, 1.3), shift=10.0, **kwargs):
        super().__init__(
            dataset_name="scannetppv2",
            is_metric_scale=True,
            is_synthetic=False,
            *args,
            **kwargs,
        )
        self.k = k
        self.scale = scale
        self.shift = shift
