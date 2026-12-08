from datasets.base.base_dataset import BaseDataset


class ADTWAI(BaseDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(
            dataset_name="adt",
            is_metric_scale=True,
            is_synthetic=True,
            *args,
            **kwargs,
        )
        self.ray_z_min = 0.6
