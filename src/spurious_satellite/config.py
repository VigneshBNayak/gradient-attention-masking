from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class ExperimentConfig:
    seed: int = 42
    data_dir: Path = Path("Dataset")
    output_dir: Path = Path("outputs")

    image_size: int = 224
    batch_size: int = 32
    baseline_epochs: int = 10
    robust_epochs: int = 10
    learning_rate: float = 1e-4
    lambda_attention: float = 0.05
    freeze_backbone: bool = False

    num_workers: int = 0
    gradcam_samples: int = 60
    xai_metric_samples: int = 50
    sample_fraction: float = 1.0

    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    valid_extensions: tuple = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm")


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
