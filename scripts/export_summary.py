"""Export the small summary data behind the poster and report into results_summary/.

results/ holds ~500 run directories with checkpoints and is not version-controlled.
This script copies only the per-seed losses and analysis outputs (< 1 MB) that the
figures and tables need, so they can be regenerated without retraining.

Usage:  python scripts/export_summary.py
"""
from __future__ import annotations

import csv
import glob
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results"
DST = ROOT / "results_summary"

COPY = [
    "bn_oracle_mnist_mlp_wide/curve.csv",
    "bn_oracle_mnist_mlp_wide/oracle.json",
    "bn_oracle_fashionmnist_mlp_wide/curve.csv",
    "bn_oracle_fashionmnist_mlp_wide/oracle.json",
    "oracle_cascade_mnist_mlp_wide/curves.csv",
    "oracle_cascade_mnist_mlp_wide/oracle.json",
    "oracle_cascade_fashionmnist_mlp_wide/curves.csv",
    "oracle_cascade_fashionmnist_mlp_wide/oracle.json",
    "seed_topup_mnist_mlp_wide/topup.json",
    "poster_id/selftest.json",
    "poster_id/mnist.json",
    "poster_id/fashionmnist.json",
    "poster_id/mnist_local_pca_scale.json",
    "poster_id/fashionmnist_local_pca_scale.json",
    "poster_jacobian/mnist.json",
    "poster_jacobian/fashionmnist.json",
    "poster_bend/mnist.json",
    "poster_bend/fashionmnist.json",
]


def export_enc0_marginal():
    """First-encoder-layer sweep with the decoder pinned at full width (MNIST, 3 seeds)."""
    rows = []
    for d in sorted(glob.glob(str(SRC / "oracle_mnist_mlp_wide_enc_0_w*_seed*"))):
        cfg = yaml.safe_load(open(Path(d) / "config.yaml"))
        if "decoder_widths" not in cfg["model"]:          # symmetric variant: skip
            continue
        prov = json.load(open(Path(d) / "provenance.json"))
        rows.append({"enc0_width": cfg["model"]["widths"][0],
                     "seed": int(d.rsplit("seed", 1)[1]),
                     "test_loss": prov["test_loss"]})
    out = DST / "enc0_marginal_mnist_mlp_wide.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["enc0_width", "seed", "test_loss"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["enc0_width"], r["seed"])))
    return len(rows)


def main():
    for rel in COPY:
        src, dst = SRC / rel, DST / rel
        if not src.exists():
            print(f"MISSING  {rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    n = export_enc0_marginal()
    size = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"exported {len(COPY)} files + {n} enc_0 rows to {DST.name}/ ({size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
