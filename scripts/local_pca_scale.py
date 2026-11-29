"""EXPLORATORY: does local PCA's high count come from too-large patches? (docs/PROTOCOL.md §6.2)

Keeps k=50, 90% energy and the same 1,000 Rule-2 anchors; searches their
neighbours among growing N. Denser data -> smaller patch. Prediction: if patch
size is the cause, the median count falls as N grows.

Usage:  python scripts/local_pca_scale.py mnist fashionmnist [--n 10000 20000 40000 0]
        (0 = all training images)
Output: results/poster_id/<dataset>_local_pca_scale.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from intrinsic_dim import (LPCA_ANCHORS, LPCA_ENERGY, LPCA_K, N_POINTS,  # noqa: E402
                           RNG_SEED, OUT_DIR, provenance)
from src.data import get_dataloaders  # noqa: E402


def train_points(dataset: str) -> torch.Tensor:
    sub = get_dataloaders(dataset, batch_size=256, data_root=str(ROOT / "data"))[0].dataset
    return sub.dataset.tensors[0][sub.indices].flatten(1).double()


def anchor_patches(X: torch.Tensor, anchors: np.ndarray):
    A = X[torch.from_numpy(anchors)]
    d2 = (A * A).sum(1, keepdim=True) + (X * X).sum(1)[None] - 2 * A @ X.T
    d2.clamp_(min=0)
    d2[torch.arange(len(anchors)), torch.from_numpy(anchors)] = float("inf")  # exclude self
    d, i = torch.topk(d2, LPCA_K, dim=1, largest=False)
    counts = []
    for row in i:
        nb = X[row] - X[row].mean(0, keepdim=True)
        s2 = torch.linalg.svdvals(nb) ** 2
        cum = torch.cumsum(s2, 0) / s2.sum()
        counts.append(int((cum < LPCA_ENERGY).sum()) + 1)
    return float(np.median(counts)), float(d[:, -1].sqrt().median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--n", type=int, nargs="+", default=[10_000, 20_000, 40_000, 0])
    args = ap.parse_args()
    # Same anchors as Rule 2 (no duplicates were dropped there, so indices match).
    anchors = np.random.default_rng(RNG_SEED).choice(N_POINTS, LPCA_ANCHORS, replace=False)
    for ds in args.datasets:
        X_all = train_points(ds)
        rows = []
        for n in args.n:
            n = X_all.shape[0] if n == 0 else n
            count, radius = anchor_patches(X_all[:n], anchors)
            rows.append({"n_points": n, "median_count": count, "median_patch_radius": radius})
            print(f"[{ds}] N={n:>6}  median count={count:5.1f}  patch radius={radius:.3f}", flush=True)
        out = {"dataset": ds, "label": "EXPLORATORY (designed after seeing Rule 2 results)",
               "provenance": provenance(), "k": LPCA_K, "energy": LPCA_ENERGY, "rows": rows}
        (OUT_DIR / f"{ds}_local_pca_scale.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
