"""Training-free intrinsic-dimension estimates of a dataset (docs/PROTOCOL.md §6).

RQ1 (reframed, poster study): does the size of the data's local basis match the
bottleneck bend? This script is the DATA side. No network is trained or loaded.

Estimators (pre-registered, do not change without a dated entry in docs/PROTOCOL.md):
  - TwoNN (Facco et al. 2017)          -- PRIMARY
  - Levina-Bickel MLE, k=10 and k=20   (MacKay-Ghahramani averaging)
  - Local PCA, 50 neighbours, 90% variance, median over 1,000 anchors

Usage:
  python scripts/intrinsic_dim.py --selftest          # synthetic gate only
  python scripts/intrinsic_dim.py mnist fashionmnist  # gate, then real data
Output: results/poster_id/<dataset>.json (+ selftest.json)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

N_POINTS = 10_000
TWONN_DISCARD = 0.10
LB_KS = (10, 20)
LPCA_K = 50
LPCA_ANCHORS = 1_000
LPCA_ENERGY = 0.90
RNG_SEED = 0
GATE_TOL = 0.25
OUT_DIR = ROOT / "results" / "poster_id"


# ---------------------------------------------------------------- neighbours
def knn(X: torch.Tensor, k: int, chunk: int = 1024):
    """Distances and indices of the k nearest neighbours (self excluded)."""
    X = X.double()
    sq = (X * X).sum(1)
    dists, idxs = [], []
    for s in range(0, X.shape[0], chunk):
        blk = X[s:s + chunk]
        d2 = sq[s:s + chunk, None] + sq[None, :] - 2.0 * blk @ X.T
        d2.clamp_(min=0.0)
        rows = torch.arange(blk.shape[0])
        d2[rows, rows + s] = float("inf")          # exclude self
        d, i = torch.topk(d2, k, dim=1, largest=False)
        dists.append(d.sqrt())
        idxs.append(i)
    return torch.cat(dists).numpy(), torch.cat(idxs).numpy()


def drop_duplicates(X: torch.Tensor):
    """Drop points whose nearest-neighbour distance is 0 (keep one copy)."""
    d, i = knn(X, 1)
    keep = np.ones(X.shape[0], dtype=bool)
    for a in np.where(d[:, 0] == 0)[0]:
        if keep[a] and keep[i[a, 0]]:
            keep[a] = False
    return X[torch.from_numpy(keep)], int((~keep).sum())


# ---------------------------------------------------------------- estimators
def twonn(d: np.ndarray) -> float:
    mu = d[:, 1] / d[:, 0]
    mu = np.sort(mu)
    n = len(mu)
    n_keep = int(math.floor(n * (1 - TWONN_DISCARD)))
    mu = mu[:n_keep]
    F = np.arange(1, n_keep + 1) / n                 # empirical CDF on the full n
    x = np.log(mu)
    y = -np.log(1.0 - F)
    return float((x @ y) / (x @ x))                  # slope through origin


def levina_bickel(d: np.ndarray, k: int) -> float:
    T = d[:, :k]
    logs = np.log(T[:, k - 1:k] / T[:, :k - 1])      # log(T_k / T_j), j < k
    inv_m = logs.sum(1) / (k - 1)                    # = 1 / m_k(x)
    return float(1.0 / inv_m.mean())                 # MacKay-Ghahramani


def local_pca(X: torch.Tensor, idx: np.ndarray, anchors: np.ndarray) -> float:
    counts = []
    Xd = X.double()
    for a in anchors:
        nb = Xd[torch.from_numpy(idx[a, :LPCA_K])]
        nb = nb - nb.mean(0, keepdim=True)
        s2 = torch.linalg.svdvals(nb) ** 2
        cum = torch.cumsum(s2, 0) / s2.sum()
        counts.append(int(torch.searchsorted(cum, torch.tensor(LPCA_ENERGY, dtype=cum.dtype)).item()) + 1)
    return float(np.median(counts))


def estimate(X: torch.Tensor) -> dict:
    X, n_dup = drop_duplicates(X)
    kmax = max(max(LB_KS), LPCA_K)
    d, idx = knn(X, kmax)
    anchors = np.random.default_rng(RNG_SEED).choice(X.shape[0], LPCA_ANCHORS, replace=False)
    out = {"n_points": int(X.shape[0]), "n_duplicates_dropped": n_dup,
           "ambient_dim": int(X.shape[1]), "twonn": twonn(d)}
    for k in LB_KS:
        out[f"levina_bickel_k{k}"] = levina_bickel(d, k)
    out["local_pca_k50_e90"] = local_pca(X, idx, anchors)
    return out


# ---------------------------------------------------------------- synthetic gate
def _embed(Z: np.ndarray, ambient: int, rng) -> torch.Tensor:
    Q, _ = np.linalg.qr(rng.standard_normal((ambient, Z.shape[1])))
    return torch.from_numpy(Z @ Q.T)


def synthetic_sets(n: int = N_POINTS, ambient: int = 1024):
    rng = np.random.default_rng(RNG_SEED)
    flat5 = _embed(rng.uniform(size=(n, 5)), ambient, rng)
    u = rng.uniform(size=(n, 10))                    # 10-D curved: product of half-circles
    curved = np.concatenate([np.cos(np.pi * u), np.sin(np.pi * u)], axis=1)
    curved10 = _embed(curved, ambient, rng)
    return {"linear_5d": (flat5, 5), "curved_10d": (curved10, 10)}


def selftest() -> dict:
    report = {}
    for name, (X, true_d) in synthetic_sets().items():
        est = estimate(X)
        verdict = {k: abs(v - true_d) / true_d <= GATE_TOL
                   for k, v in est.items() if k not in ("n_points", "n_duplicates_dropped", "ambient_dim")}
        report[name] = {"true_dim": true_d, "estimates": est, "passes": verdict}
    return report


# ---------------------------------------------------------------- real data
def load_points(dataset: str) -> torch.Tensor:
    from src.data import get_dataloaders
    train_loader = get_dataloaders(dataset, batch_size=256, data_root=str(ROOT / "data"))[0]
    sub = train_loader.dataset                       # Subset in split order
    idx = sub.indices[:N_POINTS]
    X = sub.dataset.tensors[0][idx]
    return X.flatten(1)


def provenance() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "rule": "docs/PROTOCOL.md §6",
            "params": {"N_POINTS": N_POINTS, "TWONN_DISCARD": TWONN_DISCARD, "LB_KS": LB_KS,
                       "LPCA_K": LPCA_K, "LPCA_ANCHORS": LPCA_ANCHORS,
                       "LPCA_ENERGY": LPCA_ENERGY, "RNG_SEED": RNG_SEED}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gate = selftest()
    (OUT_DIR / "selftest.json").write_text(json.dumps({"provenance": provenance(), **gate}, indent=2))
    usable = {k for k in next(iter(gate.values()))["passes"]
              if all(r["passes"][k] for r in gate.values())}
    for name, r in gate.items():
        print(f"[gate] {name} (true {r['true_dim']}): " +
              ", ".join(f"{k}={v:.2f}{'' if r['passes'][k] else ' FAIL'}"
                        for k, v in r["estimates"].items() if k in r["passes"]))
    print(f"[gate] usable estimators: {sorted(usable)}")
    if args.selftest:
        return

    for ds in args.datasets:
        est = estimate(load_points(ds))
        out = {"dataset": ds, "provenance": provenance(), "estimates": est,
               "gate_passed": {k: (k in usable) for k in est
                               if k not in ("n_points", "n_duplicates_dropped", "ambient_dim")}}
        (OUT_DIR / f"{ds}.json").write_text(json.dumps(out, indent=2))
        print(f"[{ds}] " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in est.items()))


if __name__ == "__main__":
    main()
