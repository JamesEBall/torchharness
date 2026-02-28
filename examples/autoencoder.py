"""Autoencoder example with TorchHarness.

Trains a simple convolutional autoencoder on MNIST using a custom training
step (since the target is the input itself, not a separate label).

Usage:
    python examples/autoencoder.py
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from torchharness import Trainer, TrainerConfig, MeanSquaredError, create_dataloaders


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def autoencoder_step(model, batch, device):
    """Custom step: input IS the target."""
    if isinstance(batch, (list, tuple)):
        x = batch[0].to(device)
    else:
        x = batch.to(device)
    recon = model(x)
    loss = nn.functional.mse_loss(recon, x)
    return loss, recon


def main():
    transform = T.Compose([T.ToTensor()])
    train_data = torchvision.datasets.MNIST("./data", train=True, download=True, transform=transform)
    val_data = torchvision.datasets.MNIST("./data", train=False, download=True, transform=transform)
    train_loader, val_loader = create_dataloaders(
        train_data, val_dataset=val_data, batch_size=256
    )

    trainer = Trainer(
        model=ConvAutoencoder(latent_dim=16),
        config=TrainerConfig(
            epochs=20,
            learning_rate=1e-3,
            lr_scheduler="cosine",
            checkpoint_dir="checkpoints_ae",
        ),
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=autoencoder_step,
        custom_step=True,
    )
    history = trainer.fit()
    print(f"\nFinal val loss: {history[-1]['val_loss']:.6f}")


if __name__ == "__main__":
    main()
