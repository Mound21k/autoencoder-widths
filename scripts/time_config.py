"""Measure what a full config costs to train, before committing compute.

Long jobs should be priced BEFORE they start, not after. This runs two short probe trainings in a temp directory
and extrapolates.

Why two runs: rank logging happens on only 7 of 100 epochs ({1,2,5,10,20,50,
final}), but a naive 3-epoch probe would log ranks on all 3 and overstate the
cost badly. So we measure plain training speed and rank-logging overhead
separately, then recombine.

Usage:
    python -m scripts.time_config configs/mnist_mlp_wide_dae025.yaml
    python -m scripts.time_config configs/mnist_mlp_wide.yaml --grid 8 --seeds 10
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import median

import yaml

from src.train import RANK_LOG_EPOCHS, run

REPO_ROOT = Path(__file__).resolve().parents[1]


def _probe_run(cfg: dict, name: str, epochs: int, log_ranks: bool,
               sandbox: Path, device: str | None) -> float:
    """Train a few epochs in the sandbox; return median seconds per epoch.

    The FIRST epoch is discarded: it carries CUDA context setup and kernel
    autotuning, which do not repeat. Including it over a 3-epoch probe roughly
    doubled the estimate against a real 100-epoch run measured on this machine.
    Median over the rest is robust to a single slow epoch.
    """
    probe_cfg = json.loads(json.dumps(cfg))
    probe_cfg["name"] = name
    probe_cfg["train"]["epochs"] = epochs
    probe_cfg["train"]["early_stop_patience"] = 10 ** 6   # never stop early here
    probe_cfg["log_ranks"] = log_ranks
    path = sandbox / f"{name}.yaml"
    path.write_text(yaml.safe_dump(probe_cfg))
    out = run(str(path), seed=0, device=device)
    per_epoch = [e["seconds"] for e in json.loads((out / "history.json").read_text())]
    return median(per_epoch[1:] or per_epoch)


def fmt(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--epochs", type=int, default=3,
                    help="probe epochs for the plain-speed measurement")
    ap.add_argument("--grid", type=int, default=8,
                    help="latent widths in the oracle grid (for the sweep cost)")
    ap.add_argument("--seeds", type=int, default=10,
                    help="seeds per width (docs/PROTOCOL.md: 10 for headline numbers)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    full_epochs = cfg["train"]["epochs"]
    n_rank_epochs = len([e for e in RANK_LOG_EPOCHS if e <= full_epochs]) + 1

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp)
        (sandbox / "data").symlink_to(REPO_ROOT / "data")
        cwd = os.getcwd()
        os.chdir(sandbox)
        try:
            base = _probe_run(cfg, "probe_norank", args.epochs, False,
                              sandbox, args.device)
            # 3 epochs so epoch 1 can be dropped and 2 rank-logged epochs remain.
            withrank = _probe_run(cfg, "probe_rank", 3, True,
                                  sandbox, args.device)
        finally:
            os.chdir(cwd)

    rank_overhead = max(withrank - base, 0.0)
    one_run = full_epochs * base + n_rank_epochs * rank_overhead

    print(f"config              : {args.config}")
    print(f"model               : {cfg['model']['kind']} "
          f"widths={cfg['model'].get('widths')} latent={cfg['model']['latent_dim']}")
    print(f"input_noise (sigma) : {cfg['train'].get('input_noise', 0.0)}")
    print(f"l1_latent (lambda)  : {cfg['train'].get('l1_latent', 0.0)}")
    print()
    print(f"measured: {fmt(base)}/epoch training, "
          f"+{fmt(rank_overhead)} on each of {n_rank_epochs} rank-logging epochs")
    print()
    print(f"ONE RUN ({full_epochs} epochs, no early stop) : {fmt(one_run)}")
    print(f"  early stopping usually cuts this; treat it as the worst case.")
    print()
    seeds, grid = args.seeds, args.grid
    print(f"SWEEP COST at {seeds} seeds (docs/PROTOCOL.md):")
    print(f"  reference only,      {seeds} runs      : {fmt(one_run * seeds)}")
    print(f"  bisection (~3 widths + ref), {4 * seeds} runs : "
          f"{fmt(one_run * seeds * 4)}")
    print(f"  full grid of {grid} widths + ref, {(grid + 1) * seeds} runs : "
          f"{fmt(one_run * seeds * (grid + 1))}")
    print()
    print("Runs are independent — divide by however many you launch in parallel.")


if __name__ == "__main__":
    main()
