"""Canonical measurement primitives for the rank-sizing project.

This module is the scientific core of the codebase. It is FULLY IMPLEMENTED
and covered by tests/test_probes.py. Per docs/PROTOCOL.md, do NOT rewrite or
"refactor" this file without explicit justification — every downstream result
depends on these exact definitions (docs/PROTOCOL.md).

Conventions:
- Activation matrices are shaped (n_samples, n_features).
- All spectral computations are done in float64 on centered matrices.
"""

from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Effective-rank estimators (docs/PROTOCOL.md, canonical definitions)
# --------------------------------------------------------------------------- #

def _centered_svdvals(A: torch.Tensor) -> torch.Tensor:
    """Singular values of the column-centered activation matrix, in float64."""
    if A.ndim != 2:
        raise ValueError(f"Expected 2-D activation matrix, got shape {tuple(A.shape)}")
    A64 = A.detach().to(torch.float64)
    A64 = A64 - A64.mean(dim=0, keepdim=True)  # center each feature
    return torch.linalg.svdvals(A64)


def participation_ratio(A: torch.Tensor) -> float:
    """PR = (sum s_i^2)^2 / sum s_i^4 on the centered matrix."""
    s2 = _centered_svdvals(A) ** 2
    denom = (s2**2).sum()
    if denom == 0:
        return 0.0
    return float(s2.sum() ** 2 / denom)


def stable_rank(A: torch.Tensor) -> float:
    """||A||_F^2 / ||A||_2^2 = sum s_i^2 / s_1^2 on the centered matrix."""
    s2 = _centered_svdvals(A) ** 2
    if s2.numel() == 0 or s2[0] == 0:
        return 0.0
    return float(s2.sum() / s2[0])


def energy_threshold_rank(A: torch.Tensor, energy: float = 0.99) -> int:
    """Smallest r with sum_{i<=r} s_i^2 >= energy * sum s_i^2 (centered matrix)."""
    if not (0.0 < energy <= 1.0):
        raise ValueError("energy must be in (0, 1].")
    s2 = _centered_svdvals(A) ** 2
    total = s2.sum()
    if total == 0:
        return 0
    cumulative = torch.cumsum(s2, dim=0) / total
    return int(torch.searchsorted(cumulative, torch.tensor(energy, dtype=torch.float64)).item()) + 1


def all_rank_estimates(A: torch.Tensor) -> Dict[str, float]:
    """All three canonical estimators plus appendix-sensitivity thresholds."""
    return {
        "participation_ratio": participation_ratio(A),
        "stable_rank": stable_rank(A),
        "energy_rank_0.99": float(energy_threshold_rank(A, 0.99)),
        "energy_rank_0.95": float(energy_threshold_rank(A, 0.95)),
        "energy_rank_0.999": float(energy_threshold_rank(A, 0.999)),
    }


# --------------------------------------------------------------------------- #
# Linear CKA (Kornblith et al., 2019) — used only for RQ4 (docs/PROTOCOL.md)
# --------------------------------------------------------------------------- #

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA between two activation matrices with matched samples.

    X: (n, p), Y: (n, q). Returns a value in [0, 1].
    """
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample counts differ: {X.shape[0]} vs {Y.shape[0]}")
    X64 = X.detach().to(torch.float64)
    Y64 = Y.detach().to(torch.float64)
    X64 = X64 - X64.mean(dim=0, keepdim=True)
    Y64 = Y64 - Y64.mean(dim=0, keepdim=True)

    xty = (X64.T @ Y64).norm() ** 2          # ||X^T Y||_F^2 = HSIC numerator
    xtx = (X64.T @ X64).norm()
    yty = (Y64.T @ Y64).norm()
    denom = xtx * yty
    if denom == 0:
        return 0.0
    return float(xty / denom)


# --------------------------------------------------------------------------- #
# Activation collection
# --------------------------------------------------------------------------- #

class ActivationCollector:
    """Collects per-layer activations on a fixed probe set via forward hooks.

    Usage:
        collector = ActivationCollector(model, layer_names)
        acts = collector.collect(probe_loader, device)   # {name: (n, features)}
        collector.remove()

    Conv feature maps (n, c, h, w) are flattened to (n, c*h*w). Activations are
    gathered on CPU to keep GPU memory flat.
    """

    def __init__(self, model: nn.Module, layer_names: Iterable[str]):
        self.model = model
        self._buffers: Dict[str, list] = {}
        self._handles = []
        named = dict(model.named_modules())
        for name in layer_names:
            if name not in named:
                raise KeyError(f"Layer '{name}' not found in model. "
                               f"Available: {sorted(named.keys())}")
            self._buffers[name] = []
            self._handles.append(
                named[name].register_forward_hook(self._make_hook(name))
            )

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            out = output.detach()
            if out.ndim > 2:
                out = out.flatten(start_dim=1)
            self._buffers[name].append(out.cpu())
        return hook

    @torch.no_grad()
    def collect(self, probe_loader, device: str = "cpu") -> Dict[str, torch.Tensor]:
        for name in self._buffers:
            self._buffers[name] = []
        was_training = self.model.training
        self.model.eval()
        for batch in probe_loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            self.model(x.to(device))
        if was_training:
            self.model.train()
        return {name: torch.cat(chunks, dim=0) for name, chunks in self._buffers.items()}

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False
