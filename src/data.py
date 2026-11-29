"""Data loading with FIXED splits and the FIXED probe set (docs/PROTOCOL.md).

FULLY IMPLEMENTED. The probe set (2,048 held-out samples, seed 1234) must be
identical across every measurement in the project — never resample it.

PERFORMANCE NOTE (2026-06-28): training was found to be CPU/data-loader bound,
not GPU bound — the tiny autoencoders left the GPU idle while the CPU re-decoded
images every epoch. The datasets are small, so each input is now decoded ONCE
into an in-memory tensor and cached per process (`_CACHE`); training then iterates
preloaded tensors instead of re-decoding. This is a PURE SPEED change: the
train/val/probe indices, the probe set, and the per-epoch batch composition are
identical to before (same seeds, same `Subset` indices, same shuffle generator),
so results are unchanged. `num_workers` is exposed as a speed knob (default 0,
which is fastest once data is preloaded, since worker IPC is pure overhead here).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

PROBE_SEED = 1234
PROBE_SIZE = 2048
SPLIT_SEED = 5678
VAL_FRACTION = 0.1

_TFMS = {
    "mnist": transforms.Compose([transforms.Pad(2), transforms.ToTensor()]),        # 28->32
    "fashionmnist": transforms.Compose([transforms.Pad(2), transforms.ToTensor()]),
    "cifar10": transforms.ToTensor(),
}

_CLASSES = {
    "mnist": datasets.MNIST,
    "fashionmnist": datasets.FashionMNIST,
    "cifar10": datasets.CIFAR10,
}

# Process-level cache of decoded inputs: name -> (train_inputs, test_inputs).
# Inputs only (autoencoder targets == inputs); labels are not needed.
_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}


def _materialize(name: str, data_root: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode the train and test inputs once into tensors; cache per process.

    Applies the same transform as before, exactly once per sample, so the values
    are identical to the per-item path.
    """
    if name not in _CACHE:
        cls, tfm = _CLASSES[name], _TFMS[name]
        train_ds = cls(root=data_root, train=True, download=True, transform=tfm)
        test_ds = cls(root=data_root, train=False, download=True, transform=tfm)
        stack = lambda ds: torch.stack([ds[i][0] for i in range(len(ds))])
        _CACHE[name] = (stack(train_ds), stack(test_ds))
    return _CACHE[name]


def get_dataloaders(name: str, batch_size: int, data_root: str = "./data",
                    num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Returns (train, val, test, probe) loaders.

    - train/val: deterministic split of the official train set (SPLIT_SEED).
    - probe: PROBE_SIZE samples drawn deterministically (PROBE_SEED) from the
      validation split, so probe data is never trained on.
    """
    name = name.lower()
    if name not in _CLASSES:
        raise ValueError(f"Unknown dataset '{name}'. Options: {sorted(_CLASSES)}")
    train_X, test_X = _materialize(name, data_root)

    n_total = train_X.shape[0]
    n_val = int(n_total * VAL_FRACTION)
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(SPLIT_SEED))
    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()

    probe_perm = torch.randperm(len(val_idx), generator=torch.Generator().manual_seed(PROBE_SEED))
    probe_idx = [val_idx[i] for i in probe_perm[:PROBE_SIZE].tolist()]

    full_train_ds, test_ds = TensorDataset(train_X), TensorDataset(test_X)
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                        num_workers=num_workers, pin_memory=True)
    return (
        mk(Subset(full_train_ds, train_idx), True),
        mk(Subset(full_train_ds, val_idx), False),
        mk(test_ds, False),
        mk(Subset(full_train_ds, probe_idx), False),
    )
