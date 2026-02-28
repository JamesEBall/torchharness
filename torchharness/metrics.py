"""Metrics for TorchHarness.

All metrics follow a simple protocol: implement `update()` to accumulate
batch results and `compute()` to return the final value. Call `reset()`
between epochs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch


class Metric(ABC):
    """Base class for all metrics.

    Subclass this and implement `update()` and `compute()` to create
    custom metrics compatible with TorchHarness.
    """

    def __init__(self, name: Optional[str] = None):
        self.name = name or self.__class__.__name__.lower()

    @abstractmethod
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate a batch of predictions and targets."""

    @abstractmethod
    def compute(self) -> float:
        """Compute the metric from accumulated state."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state for a new epoch."""


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


class Accuracy(Metric):
    """Classification accuracy (top-1)."""

    def __init__(self, name: str = "accuracy"):
        super().__init__(name)
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        if preds.dim() > 1:
            preds = preds.argmax(dim=-1)
        self.correct += (preds == targets).sum().item()
        self.total += targets.numel()

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total

    def reset(self) -> None:
        self.correct = 0
        self.total = 0


class _BinaryStats(Metric):
    """Base for precision / recall / F1 with micro averaging."""

    def __init__(self, name: str, num_classes: Optional[int] = None):
        super().__init__(name)
        self.num_classes = num_classes
        self._tp = 0
        self._fp = 0
        self._fn = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        if preds.dim() > 1:
            preds = preds.argmax(dim=-1)
        # Micro-average across all classes
        for c in range(self.num_classes or int(targets.max().item()) + 1):
            pred_c = preds == c
            true_c = targets == c
            self._tp += (pred_c & true_c).sum().item()
            self._fp += (pred_c & ~true_c).sum().item()
            self._fn += (~pred_c & true_c).sum().item()

    def reset(self) -> None:
        self._tp = 0
        self._fp = 0
        self._fn = 0


class Precision(_BinaryStats):
    """Micro-averaged precision."""

    def __init__(self, num_classes: Optional[int] = None, name: str = "precision"):
        super().__init__(name, num_classes)

    def compute(self) -> float:
        denom = self._tp + self._fp
        return self._tp / denom if denom > 0 else 0.0


class Recall(_BinaryStats):
    """Micro-averaged recall."""

    def __init__(self, num_classes: Optional[int] = None, name: str = "recall"):
        super().__init__(name, num_classes)

    def compute(self) -> float:
        denom = self._tp + self._fn
        return self._tp / denom if denom > 0 else 0.0


class F1Score(_BinaryStats):
    """Micro-averaged F1 score."""

    def __init__(self, num_classes: Optional[int] = None, name: str = "f1"):
        super().__init__(name, num_classes)

    def compute(self) -> float:
        prec = self._tp / (self._tp + self._fp) if (self._tp + self._fp) > 0 else 0.0
        rec = self._tp / (self._tp + self._fn) if (self._tp + self._fn) > 0 else 0.0
        if prec + rec == 0:
            return 0.0
        return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------


class MeanSquaredError(Metric):
    """Mean Squared Error."""

    def __init__(self, name: str = "mse"):
        super().__init__(name)
        self._sum = 0.0
        self._count = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self._sum += ((preds - targets) ** 2).sum().item()
        self._count += targets.numel()

    def compute(self) -> float:
        if self._count == 0:
            return 0.0
        return self._sum / self._count

    def reset(self) -> None:
        self._sum = 0.0
        self._count = 0


class MeanAbsoluteError(Metric):
    """Mean Absolute Error."""

    def __init__(self, name: str = "mae"):
        super().__init__(name)
        self._sum = 0.0
        self._count = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self._sum += (preds - targets).abs().sum().item()
        self._count += targets.numel()

    def compute(self) -> float:
        if self._count == 0:
            return 0.0
        return self._sum / self._count

    def reset(self) -> None:
        self._sum = 0.0
        self._count = 0
