"""TorchHarness — A general-purpose PyTorch training harness."""

__version__ = "0.1.0"

from torchharness.config import TrainerConfig
from torchharness.trainer import Trainer
from torchharness.callbacks import (
    Callback,
    ProgressCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
    LRSchedulerCallback,
    WandbCallback,
    TensorBoardCallback,
)
from torchharness.metrics import (
    Metric,
    Accuracy,
    F1Score,
    Precision,
    Recall,
    MeanSquaredError,
    MeanAbsoluteError,
)
from torchharness.data import create_dataloaders
from torchharness.utils import (
    seed_everything,
    detect_device,
    count_parameters,
    compute_grad_norm,
)

__all__ = [
    "Trainer",
    "TrainerConfig",
    "Callback",
    "ProgressCallback",
    "CheckpointCallback",
    "EarlyStoppingCallback",
    "LRSchedulerCallback",
    "WandbCallback",
    "TensorBoardCallback",
    "Metric",
    "Accuracy",
    "F1Score",
    "Precision",
    "Recall",
    "MeanSquaredError",
    "MeanAbsoluteError",
    "create_dataloaders",
    "seed_everything",
    "detect_device",
    "count_parameters",
    "compute_grad_norm",
]
