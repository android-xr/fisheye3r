import logging
import sys
import hydra
from omegaconf import DictConfig, OmegaConf
from train.adaptation import adapt
import torch.distributed as dist

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def execute_adaptation(cfg: DictConfig):
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    cfg = OmegaConf.structured(OmegaConf.to_yaml(cfg))
    adapt(cfg)
    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    execute_adaptation()
