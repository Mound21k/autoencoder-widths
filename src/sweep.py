"""Bottleneck-oracle sweep — the ground truth for RQ1 (docs/PROTOCOL.md, Phase B).

WHAT THIS MEASURES
------------------
The bottleneck is the narrow middle layer; its size is the latent width. The
"bottleneck oracle" is the smallest latent width whose mean test loss over
`seeds` runs stays within delta = 2% of the over-parameterized reference model.

This is the ONLY oracle in the protocol. `src/oracle.py` sweeps ENCODER layer
widths and is a dead path (docs/PROTOCOL.md, dead paths 1-3) kept frozen as Part 1
evidence. Nothing here touches encoder widths.

THE TWO PROTOCOL CHECKS (docs/PROTOCOL.md Phase B) — both are reported, never
silently applied, and a failure means STOP and show the researcher (docs/PROTOCOL.md):

(a) SELF-CONSISTENCY. The reference must pass its own 2% rule under fresh seeds
    at least 90% of the time. If the reference model cannot reliably match
    itself, the 2% rule cannot decide anything about smaller models either. On
    2026-07-03 a 3-seed reference failed its own rule ~44% of the time, which is
    what killed the v1 oracle — so this check runs before any width is judged.

(b) KNEE RESOLVABILITY. The loss rise at the next-smaller width must exceed 2
    standard errors of that rise. Otherwise the "elbow" is inside the noise and
    the oracle is reported as a RANGE, and the setting is excluded from the
    headline correlation, openly.

A third condition is reported alongside them: the oracle width must be INTERIOR
(below the ceiling). A knee at the top of the grid means the ceiling was set too
low and the setting measures nothing (docs/PROTOCOL.md).

DESIGN
------
- Every run goes through `src.train.run`, never a parallel loop (docs/PROTOCOL.md).
- Runs are cached on disk by config hash and are resumable: interrupt and rerun
  freely. Caching is reused from `src.oracle._train_or_load`, which is generic
  (config -> directory) and frozen, so it cannot drift.
- Sweep points set `log_ranks: false` (the oracle needs only loss). The
  REFERENCE keeps rank logging on, because RQ1 correlates the reference model's
  early bottleneck rank against the oracle width found here.
- The top grid point equals the reference and is never retrained.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence

import yaml

from .oracle import _train_or_load, bisect_smallest_passing
from .train import config_hash

LATENT_GRID = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
DELTA = 0.02
SWEEP_SEEDS = list(range(10))          # docs/PROTOCOL.md: 10 seeds for boundaries
SELF_CONSISTENCY_MIN = 0.90
N_BOOTSTRAP = 1000


# --------------------------------------------------------------------------- #
# Pure helpers — no training, unit-tested in tests/test_sweep.py
# --------------------------------------------------------------------------- #

def latent_grid(ceiling: int) -> List[int]:
    """Candidate latent widths up to and including the ceiling."""
    if ceiling <= 0:
        raise ValueError("ceiling must be positive")
    g = [w for w in LATENT_GRID if w <= ceiling]
    if ceiling not in g:
        g.append(ceiling)
    return sorted(set(g))


def stats_of(losses: Sequence[float]) -> dict:
    """mean, sample std and standard error of a set of per-seed losses.

    The standard error is the std divided by sqrt(n): roughly how far the mean
    of n runs is expected to sit from the true mean. It is what the knee check
    below compares against.
    """
    n = len(losses)
    mean = statistics.mean(losses)
    std = statistics.stdev(losses) if n > 1 else 0.0
    return {"mean": mean, "std": std, "se": std / math.sqrt(n) if n else 0.0,
            "n": n, "losses": list(losses)}


def self_consistency_rate(losses: Sequence[float], delta: float = DELTA,
                          n_seeds: int | None = None, n_boot: int = N_BOOTSTRAP,
                          rng_seed: int = 0) -> float:
    """How often the reference passes its OWN tolerance rule (docs/PROTOCOL.md).

    Draws two independent bootstrap samples from the reference's per-seed
    losses: one stands in for the reference mean, the other for a fresh set of
    seeds. Reports the fraction of trials where the fresh mean lands within
    delta of the reference mean. 1.0 means always; the gate is 0.90.

    LIMITATION, state it in the paper: resampling can only show structure that
    the observed seeds already contain. The 2026-07-03 finding was that final
    losses cluster into distinct optimization basins, so a 10-seed pool may
    under-represent how bad the spread really is. This estimate is therefore
    optimistic, not conservative.
    """
    if len(losses) < 2:
        raise ValueError("self-consistency needs at least 2 reference seeds")
    n_seeds = n_seeds or len(losses)
    rng = random.Random(rng_seed)
    passed = 0
    for _ in range(n_boot):
        ref = statistics.mean(rng.choices(losses, k=n_seeds))
        fresh = statistics.mean(rng.choices(losses, k=n_seeds))
        if fresh <= ref * (1.0 + delta):
            passed += 1
    return passed / n_boot


def knee_resolvable(at_oracle: dict, at_smaller: dict, n_se: float = 2.0) -> dict:
    """Is the loss rise below the oracle width bigger than the noise?

    Compares the rise against `n_se` standard errors OF THE RISE. The standard
    error of a difference combines both sides: sqrt(se_a^2 + se_b^2). Using only
    one side would understate the noise and make weak knees look real.
    """
    rise = at_smaller["mean"] - at_oracle["mean"]
    se_diff = math.hypot(at_smaller["se"], at_oracle["se"])
    threshold = n_se * se_diff
    return {"rise": rise, "se_of_rise": se_diff, "threshold": threshold,
            "resolvable": rise > threshold}


def oracle_from_curve(grid: Sequence[int], means: Dict[int, float],
                      reference_mean: float, delta: float = DELTA) -> int:
    """Smallest grid width whose mean loss is within delta of the reference."""
    limit = reference_mean * (1.0 + delta)
    for w in grid:
        if w in means and means[w] <= limit:
            return w
    return grid[-1]


# --------------------------------------------------------------------------- #
# Config builders
# --------------------------------------------------------------------------- #

def reference_cfg(base_cfg: dict) -> dict:
    """The over-parameterized reference. Rank logging ON — RQ1 reads it here."""
    cfg = deepcopy(base_cfg)
    cfg["log_ranks"] = True
    cfg["name"] = f"bn_{base_cfg['name']}_reference"
    return cfg


def latent_cfg(base_cfg: dict, latent: int) -> dict:
    """One sweep point. Only latent_dim changes; encoder widths are untouched."""
    if latent <= 0:
        raise ValueError("latent width must be positive")
    cfg = deepcopy(base_cfg)
    cfg["model"]["latent_dim"] = latent
    cfg["log_ranks"] = False           # the oracle needs loss only
    cfg["name"] = f"bn_{base_cfg['name']}_lat{latent}"
    return cfg


def planned_runs(base_cfg: dict, seeds: Sequence[int]) -> List[tuple]:
    """(config, seed, result_dir, cached?) for every run a DENSE sweep needs."""
    ceiling = base_cfg["model"]["latent_dim"]
    cfgs = [reference_cfg(base_cfg)]
    cfgs += [latent_cfg(base_cfg, w) for w in latent_grid(ceiling) if w < ceiling]
    out = []
    for cfg in cfgs:
        for s in seeds:
            d = Path("results") / f"{cfg['name']}_{config_hash(cfg)}_seed{s}"
            out.append((cfg, s, d, (d / "provenance.json").exists()))
    return out


# --------------------------------------------------------------------------- #
# The driver
# --------------------------------------------------------------------------- #

def run_bottleneck_oracle(config_path: str, seeds: Sequence[int] | None = None,
                          delta: float = DELTA, dense: bool = True,
                          device: str | None = None) -> dict:
    """Find the bottleneck oracle width for ONE setting. Resumable.

    dense=True evaluates every grid width (gives the full curve for the paper's
    figure). dense=False bisects — about half the runs, but no curve.
    """
    seeds = list(seeds if seeds is not None else SWEEP_SEEDS)
    base_cfg = yaml.safe_load(Path(config_path).read_text())
    ceiling = base_cfg["model"]["latent_dim"]
    grid = latent_grid(ceiling)

    def evaluate(cfg: dict) -> dict:
        losses, dirs = [], []
        for s in seeds:
            loss, d = _train_or_load(cfg, s, device)
            losses.append(loss)
            dirs.append(str(d))
        return {**stats_of(losses), "dirs": dirs}

    # --- the reference, and check (a) before judging any smaller width -------
    ref = evaluate(reference_cfg(base_cfg))
    sc_rate = self_consistency_rate(ref["losses"], delta, len(seeds))
    limit = ref["mean"] * (1.0 + delta)

    # --- the sweep ----------------------------------------------------------
    cache: Dict[int, dict] = {ceiling: ref}

    def at(width: int) -> dict:
        if width not in cache:
            cache[width] = evaluate(latent_cfg(base_cfg, width))
        return cache[width]

    if dense:
        for w in grid:
            at(w)
        oracle_w = oracle_from_curve(grid, {w: at(w)["mean"] for w in grid},
                                     ref["mean"], delta)
    else:
        idx = bisect_smallest_passing(grid, lambda w: at(w)["mean"] <= limit)
        oracle_w = grid[idx]
        if idx > 0:
            at(grid[idx - 1])          # the boundary below must be measured

    # --- check (b) and the interior condition --------------------------------
    below = [w for w in grid if w < oracle_w and w in cache]
    knee = (knee_resolvable(cache[oracle_w], cache[max(below)]) if below else
            {"rise": None, "se_of_rise": None, "threshold": None,
             "resolvable": False})
    interior = oracle_w < ceiling

    summary = {
        "config": config_path,
        "setting": base_cfg["name"],
        "latent_ceiling": ceiling,
        "delta": delta,
        "seeds": seeds,
        "dense": dense,
        "input_noise": base_cfg["train"].get("input_noise", 0.0),
        "l1_latent": base_cfg["train"].get("l1_latent", 0.0),
        "reference": ref,
        "self_consistency": {
            "rate": sc_rate, "minimum": SELF_CONSISTENCY_MIN,
            "passes": sc_rate >= SELF_CONSISTENCY_MIN,
        },
        "oracle_width": oracle_w,
        "knee": knee,
        "interior": interior,
        "curve": [{"width": w, **{k: v for k, v in cache[w].items() if k != "dirs"}}
                  for w in grid if w in cache],
        "gate_passes": bool(sc_rate >= SELF_CONSISTENCY_MIN
                            and knee["resolvable"] and interior),
        "run_dirs": [d for c in cache.values() for d in c["dirs"]],
    }

    out_dir = Path("results") / f"bn_oracle_{base_cfg['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "oracle.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "curve.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["width", "mean", "std", "se", "n"] +
                   [f"seed{s}" for s in seeds])
        for row in summary["curve"]:
            w.writerow([row["width"], row["mean"], row["std"], row["se"],
                        row["n"]] + row["losses"])
    summary["out_dir"] = str(out_dir)
    return summary


def format_report(s: dict) -> str:
    """Plain-language summary for the reader (docs/PROTOCOL.md)."""
    L = []
    tag = (f"noise={s['input_noise']}" if s["input_noise"] else
           f"l1={s['l1_latent']}" if s["l1_latent"] else "plain AE")
    L.append(f"SETTING            : {s['setting']}  ({tag})")
    L.append(f"latent ceiling     : {s['latent_ceiling']}")
    L.append(f"seeds              : {len(s['seeds'])}")
    r = s["reference"]
    L.append(f"reference loss     : {r['mean']:.6f} +- {r['std']:.6f} "
             f"(std), standard error {r['se']:.6f}")
    L.append(f"2% band is         : {r['mean'] * s['delta']:.6f} in loss")
    L.append(f"seed spread is     : {r['std']:.6f}  <- if this is bigger than "
             f"the band, the rule cannot decide")
    L.append("")
    sc = s["self_consistency"]
    L.append(f"(a) self-consistency: {sc['rate'] * 100:.1f}% "
             f"(need >= {sc['minimum'] * 100:.0f}%)  "
             f"{'PASS' if sc['passes'] else 'FAIL'}")
    k = s["knee"]
    if k["rise"] is None:
        L.append("(b) knee resolvable : NO WIDTH BELOW THE ORACLE  FAIL")
    else:
        L.append(f"(b) knee resolvable : rise {k['rise']:.6f} vs "
                 f"2 standard errors {k['threshold']:.6f}  "
                 f"{'PASS' if k['resolvable'] else 'FAIL'}")
    L.append(f"    interior knee   : oracle {s['oracle_width']} < ceiling "
             f"{s['latent_ceiling']}  {'PASS' if s['interior'] else 'FAIL'}")
    L.append("")
    L.append(f"ORACLE WIDTH       : {s['oracle_width']}"
             + ("" if s["gate_passes"] else "   (NOT USABLE — see failures above)"))
    L.append(f"GATE               : {'PASS' if s['gate_passes'] else 'FAIL'}")
    L.append("")
    L.append("width   mean loss     std          n")
    for row in s["curve"]:
        L.append(f"{row['width']:5d}   {row['mean']:.6f}    "
                 f"{row['std']:.6f}    {row['n']}")
    L.append("")
    L.append(f"written to: {s.get('out_dir')}")
    if not s["gate_passes"]:
        L.append("")
        L.append("Gate failed: stop and inspect the raw "
                 "numbers. Do NOT change delta or the definition to force a knee.")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bottleneck-oracle sweep (Phase B).")
    ap.add_argument("config")
    ap.add_argument("--seeds", type=int, default=len(SWEEP_SEEDS),
                    help="number of seeds per width (docs/PROTOCOL.md: 10)")
    ap.add_argument("--bisect", action="store_true",
                    help="bisect instead of a dense sweep (about half the runs, "
                         "but no curve for the figure)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="list the runs a dense sweep needs and what is cached")
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    if args.dry_run:
        base_cfg = yaml.safe_load(Path(args.config).read_text())
        runs = planned_runs(base_cfg, seeds)
        todo = [r for r in runs if not r[3]]
        print(f"dense sweep: {len(runs)} runs, {len(runs) - len(todo)} cached, "
              f"{len(todo)} to train")
        for cfg, s, d, cached in runs:
            print(f"  [{'cached' if cached else '  TODO'}] {cfg['name']} seed{s}")
        return

    print(format_report(
        run_bottleneck_oracle(args.config, seeds, DELTA,
                              dense=not args.bisect, device=args.device)))


if __name__ == "__main__":
    main()
