# TorchHarness

A general-purpose PyTorch training harness. Any model, any data, any loss.

TorchHarness gives you a production-quality training loop without the framework lock-in. Everything is explicit, nothing is magic.

## Quick Start

Train a CNN on CIFAR-10 in ~20 lines:

```python
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from torchharness import Trainer, TrainerConfig, Accuracy, create_dataloaders

# Your model — any nn.Module
model = MyCNN()

# Your data — any DataLoader
transform = T.Compose([T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)])
train_data = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transform)
val_data = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform)
train_loader, val_loader = create_dataloaders(train_data, val_dataset=val_data, batch_size=128)

# Train
trainer = Trainer(
    model=model,
    config=TrainerConfig(epochs=10, learning_rate=1e-3, lr_scheduler="cosine"),
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=nn.CrossEntropyLoss(),
    metrics=[Accuracy()],
)
history = trainer.fit()
```

## Installation

```bash
pip install -e .

# With optional dependencies:
pip install -e ".[wandb]"       # Weights & Biases logging
pip install -e ".[tensorboard]" # TensorBoard logging
pip install -e ".[all]"         # Everything
```

## Features

- **Any model, any data, any loss** — no base classes to inherit from, no special data formats
- **Gradient clipping** — by norm or by value
- **Mixed precision (AMP)** — automatic on CUDA
- **Gradient accumulation** — train with effective batch sizes larger than memory allows
- **Learning rate scheduling** — cosine annealing, linear warmup, step decay, cyclic (all built in)
- **Early stopping** — configurable patience, metric, and min_delta
- **Checkpointing** — best model, periodic, resume from checkpoint
- **Callbacks** — extensible hook system for logging, custom logic, etc.
- **Device auto-detection** — cuda > mps > cpu
- **Reproducibility** — seed everything in one call
- **Custom training steps** — full control over the forward pass for generative models, multi-loss setups, etc.

## API Reference

### `Trainer`

```python
Trainer(
    model,                    # Any nn.Module
    config=TrainerConfig(),   # All hyperparameters
    train_loader=None,        # Training DataLoader
    val_loader=None,          # Validation DataLoader
    loss_fn=None,             # (output, target) -> loss
    optimizer=None,           # Built automatically if None
    metrics=[],               # List of Metric instances
    callbacks=[],             # List of Callback instances
    custom_step=False,        # Use loss_fn(model, batch, device) -> (loss, preds)
)
```

**Methods:**

| Method | Description |
|--------|-------------|
| `fit(train_loader?, val_loader?)` | Run full training loop. Returns list of per-epoch metric dicts. |
| `evaluate(dataloader, metrics?)` | Run evaluation. Returns metric dict. |
| `predict(dataloader)` | Run inference. Returns concatenated outputs. |
| `save_checkpoint(path)` | Save model + optimizer + scheduler state. |
| `load_checkpoint(path)` | Resume from a checkpoint file. |

### `TrainerConfig`

All hyperparameters in one dataclass. Supports YAML/JSON serialization and CLI argument parsing.

```python
config = TrainerConfig(
    # Training
    epochs=100,
    learning_rate=1e-3,
    weight_decay=0.0,
    optimizer="adam",              # adam, adamw, sgd, rmsprop

    # Gradients
    grad_clip_norm=None,          # Max gradient norm (None=disabled)
    grad_clip_value=None,         # Max gradient value (None=disabled)
    gradient_accumulation_steps=1,

    # Mixed precision
    mixed_precision=False,        # AMP (CUDA only)

    # LR scheduling
    lr_scheduler=None,            # cosine, linear_warmup, step, cyclic
    lr_warmup_steps=0,
    lr_step_size=30,
    lr_gamma=0.1,
    lr_min=1e-6,

    # Early stopping
    early_stopping=False,
    early_stopping_patience=10,
    early_stopping_metric="val_loss",
    early_stopping_min_delta=0.0,
    early_stopping_mode="min",    # min or max

    # Checkpointing
    checkpoint_dir="checkpoints",
    save_best=True,
    save_every_n_epochs=0,        # 0=disabled
    best_metric="val_loss",
    best_metric_mode="min",
    resume_from=None,             # Path to checkpoint

    # Device / reproducibility
    device="auto",                # auto, cuda, mps, cpu
    seed=42,

    # Logging
    log_every_n_steps=10,
    progress_bar=True,
)
```

**Serialization:**

```python
config.save_yaml("config.yaml")
config.save_json("config.json")
config = TrainerConfig.from_yaml("config.yaml")
config = TrainerConfig.from_json("config.json")
config = TrainerConfig.from_cli()  # Parse from sys.argv
```

### Callbacks

Built-in callbacks:

| Callback | Description |
|----------|-------------|
| `ProgressCallback` | tqdm progress bars (added automatically if `progress_bar=True`) |
| `EarlyStoppingCallback` | Stop when metric plateaus (added if `early_stopping=True`) |
| `CheckpointCallback` | Save best/periodic checkpoints (added if `save_best=True`) |
| `LRSchedulerCallback` | Step the LR scheduler (added if `lr_scheduler` is set) |
| `WandbCallback` | Log to Weights & Biases (requires `pip install wandb`) |
| `TensorBoardCallback` | Log to TensorBoard (requires `pip install tensorboard`) |

**Custom callbacks:**

```python
from torchharness import Callback

class MyCallback(Callback):
    def on_epoch_end(self, state):
        print(f"Epoch {state['epoch']+1}: {state['metrics']}")

    def on_train_end(self, state):
        print("Done!")

trainer = Trainer(..., callbacks=[MyCallback()])
```

**Available hooks:** `on_train_start`, `on_train_end`, `on_epoch_start`, `on_epoch_end`, `on_batch_start`, `on_batch_end`, `on_validation_start`, `on_validation_end`

### Metrics

Built-in metrics:

| Metric | Task |
|--------|------|
| `Accuracy` | Classification |
| `Precision` | Classification |
| `Recall` | Classification |
| `F1Score` | Classification |
| `MeanSquaredError` | Regression |
| `MeanAbsoluteError` | Regression |

**Custom metrics:**

```python
from torchharness import Metric

class MyMetric(Metric):
    def __init__(self):
        super().__init__(name="my_metric")
        self.total = 0.0
        self.count = 0

    def update(self, preds, targets):
        self.total += (preds - targets).abs().mean().item()
        self.count += 1

    def compute(self):
        return self.total / max(self.count, 1)

    def reset(self):
        self.total = 0.0
        self.count = 0
```

### Custom Training Steps

For models where the standard `loss_fn(model(x), y)` pattern does not apply (autoencoders, GANs, multi-loss setups), use `custom_step=True`:

```python
def my_step(model, batch, device):
    x = batch[0].to(device)
    output = model(x)
    loss = my_complex_loss(output, x)
    return loss, output  # (loss, predictions_or_None)

trainer = Trainer(
    model=model,
    loss_fn=my_step,
    custom_step=True,
    ...
)
```

### Data Utilities

```python
from torchharness import create_dataloaders

# Auto-split a dataset
train_loader, val_loader = create_dataloaders(
    dataset, val_split=0.1, batch_size=64
)

# With pre-split datasets
train_loader, val_loader, test_loader = create_dataloaders(
    train_dataset,
    val_dataset=val_dataset,
    test_dataset=test_dataset,
    batch_size=64,
)
```

### Utilities

```python
from torchharness import seed_everything, detect_device, count_parameters, compute_grad_norm

seed_everything(42)
device = detect_device()  # cuda > mps > cpu
n_params = count_parameters(model)
grad_norm = compute_grad_norm(model)
```

## Examples

See the `examples/` directory:

- `examples/cifar10.py` — Image classification
- `examples/autoencoder.py` — Unsupervised learning with custom step
- `examples/custom_callback.py` — Writing custom callbacks

## Design Principles

1. **Zero magic** — everything is explicit, no hidden behavior
2. **Any model, any data, any loss** — no framework lock-in
3. **Minimal dependencies** — torch, numpy, tqdm, pyyaml (wandb/tensorboard optional)
4. **Python 3.9+** compatible
5. **Works on cuda, mps, and cpu**

## License

MIT
