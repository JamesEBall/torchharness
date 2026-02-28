"""CIFAR-10 image classification with TorchHarness.

Trains a small CNN on CIFAR-10 in ~20 lines of meaningful code.

Usage:
    python examples/cifar10.py
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from torchharness import Trainer, TrainerConfig, Accuracy, create_dataloaders


# --- Model ---
class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def main():
    # Data
    transform = T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    train_data = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform)
    val_data = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
    train_loader, val_loader = create_dataloaders(
        train_data, val_dataset=val_data, batch_size=128
    )

    # Train
    trainer = Trainer(
        model=SmallCNN(),
        config=TrainerConfig(
            epochs=10,
            learning_rate=1e-3,
            lr_scheduler="cosine",
            early_stopping=True,
            early_stopping_patience=5,
        ),
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=nn.CrossEntropyLoss(),
        metrics=[Accuracy()],
    )
    history = trainer.fit()
    print(f"\nBest val accuracy: {max(h.get('accuracy', 0) for h in history):.4f}")


if __name__ == "__main__":
    main()
