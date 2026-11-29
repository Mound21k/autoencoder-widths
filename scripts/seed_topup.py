"""Seed top-up at the cascade's decision-critical widths (Phase 1, RQ1).

The 2026-07-03 cascade on mnist_mlp_wide failed the Phase 1 gate. Diagnosis
(docs/PROTOCOL.md §5): the delta=2% band (0.000137 in
loss) is at or below the 3-seed noise floor, so pass/fail decisions at the
knee are coin flips.

This script adds seeds 3-9 to the six decision-critical configurations and
reports mean +- std at n=10, so one can judge whether the 2% band is
resolvable at all. It is diagnostic only: no oracle definition changes, no
new constructs. Every run goes through src.train.run (via
src.oracle._train_or_load), is cached on disk, and is never repeated — the
script is safe to interrupt and rerun.

Usage:
    python scripts/seed_topup.py             # ~42 new runs, ~1 h
    python scripts/seed_topup.py --dry-run   # list configs + cache state only
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.oracle import (_reference_cfg, _result_dir, _train_or_load,  # noqa: E402
                        chain_variant_cfg, enumerate_layers)

BASE_CONFIG = "configs/mnist_mlp_wide.yaml"
CASCADE_JSON = Path("results/oracle_cascade_mnist_mlp_wide/oracle.json")
SEEDS = list(range(10))  # 0-2 are cached from the sweep; 3-9 are new
DELTA = 0.02


def build_targets(base_cfg: dict, chain: dict, order: list) -> list:
    """The six configs whose means decide the gate verdict."""
    layers = {l["id"]: l for l in enumerate_layers(base_cfg)}

    def deeper(lid):  # already-sized deeper layers, exactly as in the cascade
        return {k: chain[k] for k in order[:order.index(lid)]}

    def variant(lid, w):
        return chain_variant_cfg(base_cfg, layers[lid], w, deeper(lid))

    return [
        ("reference", _reference_cfg(base_cfg)),
        ("enc_3 w=64 (chain baseline)", variant("enc_3", 64)),
        ("enc_3 w=96 (bump)", variant("enc_3", 96)),
        ("enc_1 w=384 (boundary, failed by 0.03 std)", variant("enc_1", 384)),
        ("enc_0 w=512 (boundary, failed by 0.2 std)", variant("enc_0", 512)),
        ("enc_0 w=768 (bump)", variant("enc_0", 768)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="only list the configs and which seeds are cached")
    args = ap.parse_args()

    base_cfg = yaml.safe_load(Path(BASE_CONFIG).read_text())
    cascade = json.loads(CASCADE_JSON.read_text())
    targets = build_targets(base_cfg, cascade["final_chain"]["assignments"],
                            cascade["order"])

    if args.dry_run:
        for label, cfg in targets:
            cfg = yaml.safe_load(yaml.safe_dump(cfg))
            cached = [s for s in SEEDS
                      if (_result_dir(cfg, s) / "provenance.json").exists()]
            print(f"{label:>44}: {cfg['name']}  cached seeds={cached}")
        return

    results = {}
    for label, cfg in targets:
        losses = []
        for s in SEEDS:
            loss, d = _train_or_load(cfg, s, args.device)
            losses.append(loss)
            print(f"  {label}: seed {s} -> {loss:.6f}", flush=True)
        mean = statistics.mean(losses)
        std = statistics.pstdev(losses)
        results[label] = {"config_name": cfg["name"], "n": len(losses),
                          "losses": losses, "mean": mean, "std": std,
                          "se": std / len(losses) ** 0.5}
        print(f"{label}: mean={mean:.6f} std={std:.6f}", flush=True)

    ref = results["reference"]
    threshold = ref["mean"] * (1 + DELTA)
    print(f"\n=== verdicts at n={len(SEEDS)} ===")
    print(f"reference: {ref['mean']:.6f} (se {ref['se']:.6f}); "
          f"+{DELTA:.0%} threshold = {threshold:.6f}; "
          f"band width = {threshold - ref['mean']:.6f}")

    print("\n--- boundary calls (gap to threshold, in standard errors) ---")
    for label, r in results.items():
        if label == "reference":
            continue
        gap = r["mean"] - threshold
        sep = gap / max(r["se"], 1e-12)
        call = "FAILS" if gap > 0 else "passes"
        resolvable = "resolved" if abs(sep) >= 2 else "STILL A COIN FLIP"
        print(f"{label}: gap={gap:+.6f} ({sep:+.1f} se) -> {call} [{resolvable}]")

    print("\n--- bump checks (is loss really higher at the larger width?) ---")
    for small, large in (("enc_3 w=64 (chain baseline)", "enc_3 w=96 (bump)"),
                         ("enc_0 w=512 (boundary, failed by 0.2 std)",
                          "enc_0 w=768 (bump)")):
        a, b = results[small], results[large]
        diff = b["mean"] - a["mean"]
        se = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
        verdict = "REAL BUMP (non-monotone)" if diff > 2 * se else "within noise"
        print(f"{large} vs {small}: diff={diff:+.6f} (se {se:.6f}) -> {verdict}")

    out_dir = Path("results") / "seed_topup_mnist_mlp_wide"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seeds": SEEDS, "delta": DELTA, "threshold": threshold,
               "results": results}
    (out_dir / "topup.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir / 'topup.json'}", flush=True)


if __name__ == "__main__":
    main()
