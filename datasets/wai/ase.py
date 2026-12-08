from datasets.base.base_dataset import BaseDataset


class ASEWAI(BaseDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(
            dataset_name="ase",
            is_metric_scale=True,
            is_synthetic=True,
            *args,
            **kwargs,
        )
        self.depth_max = 20.0
