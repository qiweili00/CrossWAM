"""Train CrossWAM models: `python scripts/train.py task=<crosswam_wam|crosswam_refiner> [overrides]`.

Multi-GPU / multi-node training is launched through scripts/train.sh.
"""
import hydra
from omegaconf import DictConfig

from crosswam.runtime import run_training
from crosswam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    run_training(cfg)


if __name__ == "__main__":
    main()
