"""Bottleneck bend with bootstrap interval, and agreement verdicts (docs/PROTOCOL.md §6).

RQ1 (reframed, poster study). Reads the sweep curve (results/bn_oracle_<ds>_mlp_wide/
curve.csv), fits a continuous two-segment line to log10(mean loss) vs log2(width),
breakpoint searched on a 0.01 grid over [log2 6, log2 32]. Bend = 2^b.
90% interval from 2,000 seed bootstraps (RNG seed 0).

If results/poster_id/<ds>.json and results/poster_jacobian/<ds>.json exist, each
estimate gets an agree / close / disagree verdict (Rule 4).

Usage:  python scripts/bend.py mnist
Output: results/poster_bend/<ds>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B_LO, B_HI, B_STEP = np.log2(6), np.log2(32), 0.01
N_BOOT, RNG_SEED = 2000, 0
CLOSE_FACTOR = 1.5
PRIMARY = {"data": "twonn", "network": "energy99"}


def load_curve(ds: str):
    rows = list(csv.DictReader(open(ROOT / "results" / f"bn_oracle_{ds}_mlp_wide" / "curve.csv")))
    widths = np.array([int(r["width"]) for r in rows])
    seeds = sorted(k for k in rows[0] if k.startswith("seed"))
    losses = np.array([[float(r[s]) for s in seeds if r[s] != ""] for r in rows])
    order = np.argsort(widths)
    return widths[order], losses[order]


def hinge_fit(x: np.ndarray, y: np.ndarray):
    """Continuous two-segment least squares; returns (b, sse)."""
    best = (None, np.inf)
    for b in np.arange(B_LO, B_HI + 1e-9, B_STEP):
        A = np.column_stack([np.ones_like(x), np.minimum(x - b, 0), np.maximum(x - b, 0)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ coef - y) ** 2).sum())
        if sse < best[1]:
            best = (float(b), sse)
    return best


def bend(widths, losses):
    x = np.log2(widths)
    b, _ = hinge_fit(x, np.log10(losses.mean(1)))
    rng = np.random.default_rng(RNG_SEED)
    boots = []
    for _ in range(N_BOOT):
        res = np.array([row[rng.integers(0, len(row), len(row))].mean() for row in losses])
        boots.append(2 ** hinge_fit(x, np.log10(res))[0])
    lo, hi = np.percentile(boots, [5, 95])
    return {"bend": 2 ** b, "ci90": [float(lo), float(hi)]}


def verdict(v: float, lo: float, hi: float) -> str:
    if lo <= v <= hi:
        return "agree"
    if lo / CLOSE_FACTOR <= v <= hi * CLOSE_FACTOR:
        return "close"
    return "disagree"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ds = ap.parse_args().dataset
    widths, losses = load_curve(ds)
    out = {"dataset": ds, "widths": widths.tolist(), "n_seeds": [len(r) for r in losses],
           **bend(widths, losses)}
    lo, hi = out["ci90"]
    estimates = {}
    idf = ROOT / "results" / "poster_id" / f"{ds}.json"
    if idf.exists():
        for k, v in json.loads(idf.read_text())["estimates"].items():
            if k not in ("n_points", "n_duplicates_dropped", "ambient_dim"):
                estimates[f"data:{k}"] = v
    jf = ROOT / "results" / "poster_jacobian" / f"{ds}.json"
    if jf.exists():
        plat = json.loads(jf.read_text())["plateau"]
        estimates["network:energy99_plateau"] = plat["energy99"]
        estimates["network:pr_plateau"] = plat["pr"]
    out["verdicts"] = {k: {"value": v, "verdict": verdict(v, lo, hi),
                           "primary": k in (f"data:{PRIMARY['data']}", "network:energy99_plateau")}
                       for k, v in estimates.items() if v is not None}
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out["provenance"] = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                         "rule": "docs/PROTOCOL.md §6"}
    d = ROOT / "results" / "poster_bend"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{ds}.json").write_text(json.dumps(out, indent=2))
    print(f"[{ds}] bend = {out['bend']:.2f}, 90% interval = [{lo:.2f}, {hi:.2f}]")
    for k, v in out["verdicts"].items():
        print(f"  {k:<32} {v['value']:7.2f}  {v['verdict']}{'  (PRIMARY)' if v['primary'] else ''}")


if __name__ == "__main__":
    main()
