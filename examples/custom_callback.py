"""Custom callback example with TorchHarness.

Demonstrates how to write a callback that logs gradient norms and
learning rates to a CSV file.

Usage:
    python examples/custom_callback.py
"""

import csv
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchharness import Trainer, TrainerConfig, Callback, MeanSquaredError
from torchharness.utils import compute_grad_norm


class GradientLoggerCallback(Callback):
    """Log gradient norms and learning rate to a CSV file after each batch."""

    def __init__(self, filepath: str = "gradient_log.csv"):
        self.filepath = filepath
        self._file = None
        self._writer = None

    def on_train_start(self, state: Dict[str, Any]) -> None:
        self._file = open(self.filepath, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["step", "loss", "grad_norm", "lr"])

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        grad_norm = compute_grad_norm(state["model"])
        lr = state["optimizer"].param_groups[0]["lr"]
        self._writer.writerow([
            state["global_step"],
            f"{state.get('loss', 0):.6f}",
            f"{grad_norm:.6f}",
            f"{lr:.8f}",
        ])

    def on_train_end(self, state: Dict[str, Any]) -> None:
        if self._file is not None:
            self._file.close()
            print(f"Gradient log saved to {self.filepath}")


class EpochTimerCallback(Callback):
    """Print the wall-clock time for each epoch."""

    def __init__(self):
        self._epoch_start = 0.0

    def on_epoch_start(self, state: Dict[str, Any]) -> None:
        import time
        self._epoch_start = time.time()

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        import time
        elapsed = time.time() - self._epoch_start
        epoch = state["epoch"] + 1
        metrics = state.get("metrics", {})
        print(f"  Epoch {epoch} took {elapsed:.2f}s | metrics: {metrics}")


# --- Simple regression model for demonstration ---
class LinearRegression(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.linear(x)


def main():
    # Synthetic regression data
    torch.manual_seed(42)
    X = torch.randn(1000, 5)
    w = torch.tensor([1.0, -2.0, 3.0, -0.5, 0.8])
    y = X @ w + 0.1 * torch.randn(1000)
    y = y.unsqueeze(-1)

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

    trainer = Trainer(
        model=LinearRegression(in_features=5),
        config=TrainerConfig(
            epochs=30,
            learning_rate=0.01,
            lr_scheduler="cosine",
            save_best=False,  # no checkpointing for this demo
            progress_bar=False,  # we use our own logging
        ),
        train_loader=train_loader,
        loss_fn=nn.MSELoss(),
        callbacks=[
            GradientLoggerCallback("gradient_log.csv"),
            EpochTimerCallback(),
        ],
    )
    history = trainer.fit()
    print(f"\nFinal train loss: {history[-1]['train_loss']:.6f}")


if __name__ == "__main__":
    main()
