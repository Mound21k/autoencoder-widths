"""Predict the denoising-AE knee from the CLEAN data spectrum (RQ1, Phase B).

WHY THIS EXISTS
---------------
For a denoising AE the target is the clean image, so the CLEAN manifold is what
the bottleneck must carry. But input noise makes weak directions worthless.

For a LINEAR autoencoder with squared loss the accounting is exact. Let the
clean data have PCA variances lambda_1 >= lambda_2 >= ... along its principal
directions, and let the input noise have variance sigma^2 per pixel. Keeping
direction i in the code reduces the error by

    gain_i = lambda_i^2 / (lambda_i + sigma^2)

  - lambda_i >> sigma^2  ->  gain_i ~= lambda_i        (worth keeping)
  - lambda_i << sigma^2  ->  gain_i ~= lambda_i^2/sigma^2  (squashed; not worth it)

So the noise acts as a cutoff on the clean spectrum at about lambda = sigma^2,
and the predicted latent width is the number of clean directions above it.

This is EXACT only for a linear AE. Our model is ReLU and nonlinear, so this is
a PREDICTION to test, not a law. Report it beside the measured oracle width.

Usage:
    python -m scripts.clean_spectrum --dataset mnist
"""

from __future__ import annotations

import argparse

import torch

from src.data import _materialize


def clean_eigenvalues(dataset: str, data_root: str = "./data") -> torch.Tensor:
    """PCA variances of the clean TRAIN split, largest first (float64)."""
    train_X, _ = _materialize(dataset.lower(), data_root)
    X = train_X.flatten(start_dim=1).double()
    X = X - X.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(X)
    return svals.pow(2) / (X.shape[0] - 1)


def predict_width(eigs: torch.Tensor, sigma: float) -> int:
    """Number of clean directions whose variance exceeds the noise variance."""
    return int((eigs > sigma ** 2).sum().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--sigmas", type=float, nargs="+",
                    default=[0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0])
    args = ap.parse_args()

    eigs = clean_eigenvalues(args.dataset)
    total = eigs.sum().item()

    print(f"dataset            : {args.dataset}")
    print(f"ambient dimension  : {eigs.numel()}")
    print(f"total variance     : {total:.4f}")
    # Energy-threshold rank of the raw data, for reference (docs/PROTOCOL.md).
    csum = torch.cumsum(eigs, dim=0) / total
    for thr in (0.90, 0.95, 0.99, 0.999):
        print(f"  dirs for {thr:.3f} of variance: "
              f"{int((csum < thr).sum().item()) + 1}")

    print("\nsigma   noise var   predicted latent width (lambda_i > sigma^2)")
    print("-" * 62)
    for s in args.sigmas:
        w = predict_width(eigs, s) if s > 0 else eigs.numel()
        note = "  <- no cutoff (plain AE)" if s == 0 else ""
        print(f"{s:5.2f}   {s ** 2:9.5f}   {w:5d}{note}")


if __name__ == "__main__":
    main()
