"""Oracle-width sweep (docs/PROTOCOL.md). Phase 1 deliverable.

The oracle width of a layer is the operational ground truth of the project:
holding all other layers at full width, the smallest width w such that a model
trained FROM SCRATCH with the standard recipe reaches within delta=2% relative
test loss of the full model, averaged over 3 seeds.

Design (agreed 2026-06-28; the original plan document is in git
history — docs/oracle_plan.md, removed in the v2 housekeeping):
- Symmetric-pair sizing: the MLP decoder mirrors the encoder, and rank is probed
  only on the encoder + latent, so shrinking encoder layer i also shrinks its
  decoder partner. The oracle sizes the symmetric pair. Scope = encoder + latent.
- Search = "dense once, then bisection": densely sweep enc_0 to confirm the curve
  is monotone with a clear knee (the Phase 1 gate), then bisect the other layers.
- Reuse src.train.run for every run (never a parallel loop). log_ranks is off:
  the oracle needs only loss. Runs are cached on disk and resumable.
- The full-width grid point equals the full model, so the reference is reused
  there instead of retrained.

If enc_0's dense curve is not monotone or shows no knee: STOP and report it.
Do not change delta or the definition to force a knee (docs/PROTOCOL.md).

Amendment (2026-07-03): the STOP fired — the marginal definition
above assumes loss is monotone in width, which fails for any layer that is not
the narrowest in the network (see docs/PROTOCOL.md §5). The ground truth is
now the CASCADING oracle (`run_cascade_oracle`): layers deepest-first, each
finished deeper layer held at its own oracle width, each grid floored at the
deeper neighbor's oracle width, decoder pinned at full width. Definition:
docs/PROTOCOL.md §5.
`run_oracle` (marginal) is kept for history and comparison.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import yaml

from .train import config_hash, run as train_run

WIDTH_GRID = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
DELTA = 0.02
ORACLE_SEEDS = [0, 1, 2]


# ----------------------------------------------------------------------------
# Pure helpers (no training) — unit-tested in tests/test_oracle.py
# ----------------------------------------------------------------------------

def grid_for(full_width: int) -> List[int]:
    """Grid clipped to a layer's full width, with the full width always present."""
    g = [w for w in WIDTH_GRID if w <= full_width]
    if full_width not in g:
        g.append(full_width)
    return sorted(set(g))


def bisect_smallest_passing(grid: Sequence[int], passes: Callable[[int], bool]) -> int:
    """Index of the smallest width that passes, assuming `passes` is monotone
    (once true, true for all larger widths). The top of the grid is assumed to
    pass (it is the full-width reference), so it is never evaluated here.
    """
    lo, hi = 0, len(grid) - 1  # grid[hi] = full width, assumed to pass
    while lo < hi:
        mid = (lo + hi) // 2
        if passes(grid[mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


def monotonicity_violations(grid: Sequence[int], mean: Dict[int, float],
                            std: Dict[int, float]) -> List[tuple]:
    """Widths where loss clearly rises as width grows, beyond seed noise.
    Returns (width_small, width_large, mean_small, mean_large) for each violation.
    """
    out = []
    evald = [w for w in grid if w in mean]
    for a, b in zip(evald, evald[1:]):
        tol = max(std.get(a) or 0.0, std.get(b) or 0.0)
        if mean[b] > mean[a] + tol:  # bigger width, clearly worse
            out.append((a, b, mean[a], mean[b]))
    return out


# ----------------------------------------------------------------------------
# Model-specific layer enumeration (MLP-AE; conv comes later)
# ----------------------------------------------------------------------------

def enumerate_layers(base_cfg: dict) -> List[dict]:
    kind = base_cfg["model"]["kind"]
    if kind != "mlp_ae":
        raise NotImplementedError(
            f"Oracle scope is encoder+latent for mlp_ae; got '{kind}'. "
            "This module is frozen Part 1 evidence (docs/PROTOCOL.md) and will "
            "not gain conv_ae support; the v2 bottleneck oracle is separate.")
    widths = base_cfg["model"]["widths"]
    layers = [{"id": f"enc_{i}", "kind": "encoder", "pos": i, "full": widths[i]}
              for i in range(len(widths))]
    layers.append({"id": "latent", "kind": "latent", "pos": None,
                   "full": base_cfg["model"]["latent_dim"]})
    return layers


def _variant_cfg(base_cfg: dict, layer: dict, width: int) -> dict:
    cfg = deepcopy(base_cfg)
    cfg["log_ranks"] = False  # the oracle needs only loss; ranks are Phase 2
    if layer["kind"] == "encoder":
        # Pin the decoder to full width so only the encoder layer is swept.
        # Without this, changing enc_i also shrinks its decoder mirror, creating
        # a coupled bottleneck that prevents compression of intermediate layers.
        full_dec_widths = list(reversed(base_cfg["model"]["widths"]))
        cfg["model"]["decoder_widths"] = full_dec_widths
        cfg["model"]["widths"][layer["pos"]] = width
    else:
        cfg["model"]["latent_dim"] = width
    cfg["name"] = f"oracle_{base_cfg['name']}_{layer['id']}_w{width}"
    return cfg


def _reference_cfg(base_cfg: dict) -> dict:
    cfg = deepcopy(base_cfg)
    cfg["log_ranks"] = False
    cfg["name"] = f"oracle_{base_cfg['name']}_reference"
    return cfg


# ----------------------------------------------------------------------------
# Training with on-disk caching (resumable)
# ----------------------------------------------------------------------------

def _result_dir(cfg: dict, seed: int) -> Path:
    return Path("results") / f"{cfg['name']}_{config_hash(cfg)}_seed{seed}"


def _train_or_load(cfg: dict, seed: int, device: str | None) -> tuple:
    """Return (test_loss, run_dir). Reuse a finished run on disk if present."""
    cfg = yaml.safe_load(yaml.safe_dump(cfg))  # canonical form == what run() loads
    out_dir = _result_dir(cfg, seed)
    prov_path = out_dir / "provenance.json"
    if prov_path.exists():
        prov = json.loads(prov_path.read_text())
        if "test_loss" in prov and "finished" in prov:
            return prov["test_loss"], out_dir
    fd, path = tempfile.mkstemp(suffix=".yaml")
    os.close(fd)
    Path(path).write_text(yaml.safe_dump(cfg))
    try:
        out_dir = train_run(path, seed, device)
    finally:
        os.unlink(path)
    prov = json.loads((out_dir / "provenance.json").read_text())
    return prov["test_loss"], out_dir


def _evaluate(cfg: dict, seeds: Sequence[int], device: str | None) -> dict:
    losses, dirs = [], []
    for s in seeds:
        loss, d = _train_or_load(cfg, s, device)
        losses.append(loss)
        dirs.append(str(d))
    std = statistics.pstdev(losses) if len(losses) > 1 else 0.0
    return {"mean": statistics.mean(losses), "std": std,
            "losses": losses, "dirs": dirs}


# ----------------------------------------------------------------------------
# One layer's sweep
# ----------------------------------------------------------------------------

def _sweep_layer(base_cfg: dict, layer: dict, reference: float, threshold: float,
                 seeds: Sequence[int], device: str | None, dense: bool) -> dict:
    grid = grid_for(layer["full"])
    cache: Dict[int, dict] = {}

    def mean_at(width: int) -> float:
        if width == layer["full"]:
            # full width == the full model == the reference; do not retrain
            cache.setdefault(width, {"mean": reference, "std": None,
                                     "losses": None, "dirs": None})
            return reference
        if width not in cache:
            cache[width] = _evaluate(_variant_cfg(base_cfg, layer, width),
                                     seeds, device)
        return cache[width]["mean"]

    def passes(width: int) -> bool:
        return mean_at(width) <= threshold

    if dense:
        for w in grid:
            mean_at(w)
        idx = next(i for i, w in enumerate(grid) if passes(w))
    else:
        idx = bisect_smallest_passing(grid, passes)
        if idx > 0:               # verify the boundary: the step below must fail
            mean_at(grid[idx - 1])

    oracle_w = grid[idx]
    mean_at(oracle_w)  # bisection never evaluates the full-width point; ensure it is in cache
    entry = cache[oracle_w]
    gap = entry["mean"] - reference
    uncertain = entry["std"] is not None and entry["std"] > abs(gap)

    means = {w: c["mean"] for w, c in cache.items()}
    stds = {w: c["std"] for w, c in cache.items()}
    violations = monotonicity_violations(grid, means, stds) if dense else []

    curve = [(w, cache[w]["mean"], cache[w]["std"]) for w in grid if w in cache]
    run_dirs = [d for c in cache.values() if c["dirs"] for d in c["dirs"]]
    return {"layer": layer["id"], "full_width": layer["full"],
            "oracle_width": oracle_w, "curve": curve, "uncertain": uncertain,
            "monotone": (len(violations) == 0) if dense else None,
            "violations": violations, "evaluated": cache, "run_dirs": run_dirs}


def oracle_width_for_layer(base_config_path: str, layer_index: int,
                           reference: float | None = None,
                           threshold: float | None = None,
                           seeds: Sequence[int] | None = None,
                           device: str | None = None,
                           dense: bool | None = None) -> dict:
    """Sweep one layer; return its oracle-width result dict.

    Keys: layer, oracle_width, curve [(width, mean, std)], uncertain, monotone,
    run_dirs (and evaluated/violations for the orchestrator).
    """
    base_cfg = yaml.safe_load(Path(base_config_path).read_text())
    layers = enumerate_layers(base_cfg)
    layer = layers[layer_index]
    seeds = list(seeds or ORACLE_SEEDS)
    if reference is None:
        reference = _evaluate(_reference_cfg(base_cfg), seeds, device)["mean"]
    if threshold is None:
        threshold = reference * (1 + DELTA)
    if dense is None:
        dense = layer["id"] == "enc_0"
    return _sweep_layer(base_cfg, layer, reference, threshold, seeds, device, dense)


# ----------------------------------------------------------------------------
# Orchestration over all encoder+latent layers
# ----------------------------------------------------------------------------

def _plot_layer(plot_dir: Path, res: dict, threshold: float, reference: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plotting is optional; never block the sweep
        print(f"[warn] skipping plot for {res['layer']}: {exc}", flush=True)
        return
    widths = [w for w, _, _ in res["curve"]]
    means = [m for _, m, _ in res["curve"]]
    errs = [s if s is not None else 0.0 for _, _, s in res["curve"]]
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(widths, means, yerr=errs, marker="o", capsize=3)
    ax.axhline(threshold, ls="--", color="gray", label=f"+{DELTA:.0%} line")
    ax.axvline(res["oracle_width"], ls=":", color="C3",
               label=f"oracle width = {res['oracle_width']}")
    ax.set_xlabel("layer width")
    ax.set_ylabel("test loss")
    title = f"{res['layer']} (full={res['full_width']})"
    if res["uncertain"]:
        title += " — UNCERTAIN knee"
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{res['layer']}.png", dpi=120)
    plt.close(fig)


def run_oracle(base_config_path: str, device: str | None = None) -> dict:
    """Full encoder+latent oracle for one config. Writes CSV, JSON, and per-layer
    plots under results/oracle_<name>/, and prints a gate summary.
    """
    base_cfg = yaml.safe_load(Path(base_config_path).read_text())
    layers = enumerate_layers(base_cfg)
    seeds = ORACLE_SEEDS

    ref = _evaluate(_reference_cfg(base_cfg), seeds, device)
    reference, threshold = ref["mean"], ref["mean"] * (1 + DELTA)
    print(f"reference (full model) loss = {reference:.6f}; "
          f"+{DELTA:.0%} threshold = {threshold:.6f}", flush=True)

    out_base = Path("results") / f"oracle_{base_cfg['name']}"
    out_base.mkdir(parents=True, exist_ok=True)
    rows = [("layer", "width", "seed", "test_loss", "run_dir")]
    full_w = max(grid_for(layers[0]["full"]))  # any full width; reference rows
    for s, loss, d in zip(seeds, ref["losses"], ref["dirs"]):
        rows.append(("reference", full_w, s, loss, d))

    summary = {"reference": {"mean": reference, "std": ref["std"],
                             "threshold": threshold, "seeds": list(seeds)},
               "layers": {}}
    flags = {"uncertain": [], "non_monotone": [], "no_knee": []}

    for idx, layer in enumerate(layers):
        dense = layer["id"] == "enc_0"
        res = oracle_width_for_layer(base_config_path, idx, reference=reference,
                                     threshold=threshold, seeds=seeds,
                                     device=device, dense=dense)
        summary["layers"][layer["id"]] = {
            "full_width": res["full_width"], "oracle_width": res["oracle_width"],
            "uncertain": res["uncertain"], "monotone": res["monotone"],
            "curve": res["curve"]}
        for w, c in res["evaluated"].items():
            if not c["dirs"]:
                continue
            for s, loss, d in zip(seeds, c["losses"], c["dirs"]):
                rows.append((layer["id"], w, s, loss, d))
        _plot_layer(out_base / "plots", res, threshold, reference)

        if res["uncertain"]:
            flags["uncertain"].append(layer["id"])
        if res["monotone"] is False:
            flags["non_monotone"].append(layer["id"])
        if res["oracle_width"] == res["full_width"]:
            flags["no_knee"].append(layer["id"])
        tag = " [UNCERTAIN]" if res["uncertain"] else ""
        print(f"{layer['id']:>8} (full={res['full_width']:>3}): "
              f"oracle width = {res['oracle_width']}{tag}", flush=True)

    with (out_base / "curves.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    (out_base / "oracle.json").write_text(json.dumps(summary, indent=2))

    print("\n=== gate summary ===", flush=True)
    if flags["non_monotone"]:
        print(f"STOP: non-monotone curve(s): {flags['non_monotone']} "
              "— report it before trusting bisection.")
    if flags["no_knee"]:
        print(f"NOTE: no compression (oracle == full width): {flags['no_knee']}")
    if flags["uncertain"]:
        print(f"NOTE: uncertain knee (seed noise > gap): {flags['uncertain']}")
    if not any(flags.values()):
        print("all layers: clear knee, monotone, knee sharp vs seed noise.")
    print(f"\nwrote {out_base/'curves.csv'}, {out_base/'oracle.json'}, "
          f"{out_base/'plots'}/", flush=True)
    return summary


# ----------------------------------------------------------------------------
# Cascading oracle — docs/PROTOCOL.md as amended 2026-07-03
# ----------------------------------------------------------------------------

def cascade_order(layers: List[dict]) -> List[dict]:
    """Deepest-first processing order: latent, then enc_{n-1} ... enc_0."""
    encoders = [l for l in layers if l["kind"] == "encoder"]
    latents = [l for l in layers if l["kind"] == "latent"]
    return latents + list(reversed(encoders))


def grid_with_floor(full_width: int, floor: int | None) -> List[int]:
    """Layer grid with no candidate below the deeper neighbor's oracle width.

    A funnel cannot have a layer narrower than the layer after it, so widths
    below the floor are not valid candidates. The floor itself always is one.
    """
    if floor is None:
        return grid_for(full_width)
    if floor > full_width:
        raise ValueError(
            f"floor {floor} > full width {full_width}: the deeper layer's "
            "oracle exceeds this layer's full width — not a funnel")
    g = [w for w in grid_for(full_width) if w >= floor]
    if floor not in g:
        g.append(floor)
    return sorted(set(g))


def chain_variant_cfg(base_cfg: dict, layer: dict, width: int,
                      assignments: Dict[str, int]) -> dict:
    """Config for one cascade run: the swept layer at `width`, every already-
    sized deeper layer at its own oracle width, decoder at full width.

    When every assignment equals its layer's full width, the output is
    bit-identical (same name, same content hash) to `_variant_cfg`, so the
    finished marginal runs of 2026-07-01 are loaded from disk, not retrained.
    """
    fulls = {l["id"]: l["full"] for l in enumerate_layers(base_cfg)}
    chained = any(w != fulls[lid] for lid, w in assignments.items())
    cfg = deepcopy(base_cfg)
    cfg["log_ranks"] = False
    for lid, w in assignments.items():
        if lid == "latent":
            cfg["model"]["latent_dim"] = w
        else:
            cfg["model"]["widths"][int(lid.rsplit("_", 1)[1])] = w
    if layer["kind"] == "encoder":
        cfg["model"]["decoder_widths"] = list(reversed(base_cfg["model"]["widths"]))
        cfg["model"]["widths"][layer["pos"]] = width
    else:
        cfg["model"]["latent_dim"] = width
    prefix = "oraclechain" if chained else "oracle"
    cfg["name"] = f"{prefix}_{base_cfg['name']}_{layer['id']}_w{width}"
    return cfg


def _sweep_stage(base_cfg: dict, layer: dict, assignments: Dict[str, int],
                 floor: int | None, reference: float, threshold: float,
                 seeds: Sequence[int], device: str | None) -> dict:
    """One cascade stage, always dense: the revised method is new, so every
    stage keeps its full curve for the monotonicity gate (no bisection yet)."""
    grid = grid_with_floor(layer["full"], floor)
    fulls = {l["id"]: l["full"] for l in enumerate_layers(base_cfg)}
    top_is_reference = all(fulls[lid] == w for lid, w in assignments.items())
    cache: Dict[int, dict] = {}

    def mean_at(width: int) -> float:
        if width == layer["full"] and top_is_reference:
            # whole chain at full width == the full model; reuse the reference
            cache.setdefault(width, {"mean": reference, "std": None,
                                     "losses": None, "dirs": None})
            return reference
        if width not in cache:
            cache[width] = _evaluate(
                chain_variant_cfg(base_cfg, layer, width, assignments),
                seeds, device)
        return cache[width]["mean"]

    for w in grid:
        mean_at(w)

    saturated = mean_at(layer["full"]) > threshold
    if saturated:
        idx = len(grid) - 1  # deeper layers used the delta budget; hold at full
    else:
        idx = next(i for i, w in enumerate(grid) if mean_at(w) <= threshold)

    oracle_w = grid[idx]
    entry = cache[oracle_w]
    gap = entry["mean"] - reference
    uncertain = entry["std"] is not None and entry["std"] > abs(gap)
    means = {w: c["mean"] for w, c in cache.items()}
    stds = {w: c["std"] for w, c in cache.items()}
    violations = monotonicity_violations(grid, means, stds)
    curve = [(w, cache[w]["mean"], cache[w]["std"]) for w in grid if w in cache]
    run_dirs = [d for c in cache.values() if c["dirs"] for d in c["dirs"]]
    return {"layer": layer["id"], "full_width": layer["full"], "floor": floor,
            "oracle_width": oracle_w, "curve": curve, "uncertain": uncertain,
            "monotone": len(violations) == 0, "violations": violations,
            "chain_saturated": saturated, "evaluated": cache,
            "run_dirs": run_dirs}


def run_cascade_oracle(base_config_path: str, device: str | None = None) -> dict:
    """Cascading oracle over encoder+latent (docs/PROTOCOL.md).

    Deepest layer first; each stage holds the already-sized deeper layers at
    their oracle widths and floors its grid at the deeper neighbor's oracle.
    Writes CSV, JSON, and plots under results/oracle_cascade_<name>/.
    """
    base_cfg = yaml.safe_load(Path(base_config_path).read_text())
    order = cascade_order(enumerate_layers(base_cfg))
    seeds = ORACLE_SEEDS

    ref = _evaluate(_reference_cfg(base_cfg), seeds, device)
    reference, threshold = ref["mean"], ref["mean"] * (1 + DELTA)
    print(f"reference (full model) loss = {reference:.6f}; "
          f"+{DELTA:.0%} threshold = {threshold:.6f}", flush=True)

    out_base = Path("results") / f"oracle_cascade_{base_cfg['name']}"
    out_base.mkdir(parents=True, exist_ok=True)
    rows = [("layer", "width", "seed", "test_loss", "run_dir")]
    for s, loss, d in zip(seeds, ref["losses"], ref["dirs"]):
        rows.append(("reference", order[-1]["full"], s, loss, d))

    summary = {"reference": {"mean": reference, "std": ref["std"],
                             "threshold": threshold, "seeds": list(seeds)},
               "order": [l["id"] for l in order], "stages": {}}
    flags = {"uncertain": [], "non_monotone": [], "no_knee": [], "saturated": []}
    assignments: Dict[str, int] = {}
    floor = None
    last = None

    for layer in order:
        res = _sweep_stage(base_cfg, layer, assignments, floor, reference,
                           threshold, seeds, device)
        summary["stages"][layer["id"]] = {
            "full_width": res["full_width"], "floor": res["floor"],
            "oracle_width": res["oracle_width"], "uncertain": res["uncertain"],
            "monotone": res["monotone"],
            "chain_saturated": res["chain_saturated"], "curve": res["curve"]}
        for w, c in res["evaluated"].items():
            if not c["dirs"]:
                continue
            for s, loss, d in zip(seeds, c["losses"], c["dirs"]):
                rows.append((layer["id"], w, s, loss, d))
        _plot_layer(out_base / "plots", res, threshold, reference)

        if res["uncertain"]:
            flags["uncertain"].append(layer["id"])
        if not res["monotone"]:
            flags["non_monotone"].append(layer["id"])
        if res["oracle_width"] == res["full_width"]:
            flags["no_knee"].append(layer["id"])
        if res["chain_saturated"]:
            flags["saturated"].append(layer["id"])
        tags = "".join(t for t, on in ((" [UNCERTAIN]", res["uncertain"]),
                                       (" [SATURATED]", res["chain_saturated"]))
                       if on)
        print(f"{layer['id']:>8} (full={res['full_width']:>4}, "
              f"floor={res['floor']}): oracle width = "
              f"{res['oracle_width']}{tags}", flush=True)
        assignments[layer["id"]] = res["oracle_width"]
        floor = res["oracle_width"]
        last = res

    # the last stage's winning config IS the complete sized chain
    chain_entry = last["evaluated"][last["oracle_width"]]
    summary["final_chain"] = {
        "assignments": dict(assignments), "loss_mean": chain_entry["mean"],
        "loss_std": chain_entry["std"],
        "rel_gap_vs_reference": (chain_entry["mean"] - reference) / reference}

    with (out_base / "curves.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    (out_base / "oracle.json").write_text(json.dumps(summary, indent=2))

    print("\n=== cascade gate summary ===", flush=True)
    if flags["non_monotone"]:
        print(f"STOP: non-monotone stage(s): {flags['non_monotone']} "
              "— report it (Phase 1 gate).")
    if flags["saturated"]:
        print(f"REPORT: chain_saturated stage(s): {flags['saturated']} "
              "— deeper layers used up the 2% budget; held at full width.")
    if flags["no_knee"]:
        print(f"NOTE: no compression (oracle == full width): {flags['no_knee']}")
    if flags["uncertain"]:
        print(f"NOTE: uncertain knee (seed noise > gap): {flags['uncertain']}")
    if not any(flags.values()):
        print("all stages: monotone, clear knee, sharp vs seed noise.")
    print(f"\nfinal chain: {assignments} — loss {chain_entry['mean']:.6f} "
          f"({summary['final_chain']['rel_gap_vs_reference']:+.2%} vs reference)")
    print(f"wrote {out_base/'curves.csv'}, {out_base/'oracle.json'}, "
          f"{out_base/'plots'}/", flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--device", default=None)
    p.add_argument("--cascade", action="store_true",
                   help="run the cascading oracle (docs/PROTOCOL.md)")
    args = p.parse_args()
    if args.cascade:
        run_cascade_oracle(args.config, args.device)
    else:
        run_oracle(args.config, args.device)
