"""Network-side count of the local basis: decoder Jacobian rank (docs/PROTOCOL.md §6).

RQ1 (reframed, poster study). For each trained bottleneck checkpoint, encode the
2,048 probe images, take the decoder Jacobian J(z) (1024 x width) in float64,
and count its singular values with the docs/PROTOCOL.md §2 formulas:
  - energy-99% rank   -- PRIMARY
  - participation ratio (sum s^2)^2 / sum s^4
Median over images per checkpoint; median over seeds per width.
Plateau value = median over all checkpoints of widths 32, 48, 64.

No training. Reads only results/. Runs on CPU so it does not disturb a sweep.

Usage:  python scripts/decoder_jacobian.py mnist
Output: results/poster_jacobian/<dataset>.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.func import jacfwd, vmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_dataloaders  # noqa: E402
from src.models import build_model    # noqa: E402

ENERGY = 0.99
PLATEAU_WIDTHS = (32, 48, 64)
CHUNK = 128
OUT_DIR = ROOT / "results" / "poster_jacobian"


def counts_from_singular_values(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """s: (n_images, k) singular values. Returns energy-99% rank and PR per image."""
    s2 = s ** 2
    tot = s2.sum(1, keepdim=True)
    cum = torch.cumsum(s2, 1) / tot
    energy = (cum < ENERGY).sum(1) + 1
    pr = tot.squeeze(1) ** 2 / (s2 ** 2).sum(1)
    return energy.double(), pr


def run_dirs(dataset: str):
    """Plain (no DAE / sparse) bottleneck-sweep runs of <dataset>_mlp_wide."""
    for d in sorted((ROOT / "results").glob(f"bn_{dataset}_mlp_wide_*_seed*")):
        if any(t in d.name for t in ("dae", "sparse")) or not (d / "best.pt").exists():
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        tr = cfg.get("train", {})
        if tr.get("input_noise") or tr.get("l1_latent"):
            continue
        yield d, cfg


@torch.no_grad()
def probe_codes(model, probe_loader) -> torch.Tensor:
    xs = torch.cat([b[0] for b in probe_loader]).flatten(1).double()
    return model.encoder(xs)


def checkpoint_counts(d: Path, cfg: dict, probe_loader) -> dict:
    model = build_model(cfg)
    model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
    model = model.double().eval()
    z = probe_codes(model, probe_loader)
    jac = vmap(jacfwd(lambda v: model.decoder(v)))
    energy, pr = [], []
    for s in range(0, z.shape[0], CHUNK):
        J = jac(z[s:s + CHUNK])                       # (b, 1024, width)
        sv = torch.linalg.svdvals(J)
        e, p = counts_from_singular_values(sv)
        energy.append(e)
        pr.append(p)
    energy, pr = torch.cat(energy).detach().numpy(), torch.cat(pr).detach().numpy()
    return {"run": d.name, "width": int(cfg["model"]["latent_dim"]),
            "seed": int(d.name.rsplit("seed", 1)[1]),
            "energy99_median": float(np.median(energy)),
            "pr_median": float(np.median(pr))}


def summarize(rows: list[dict]) -> dict:
    by_w = {}
    for r in rows:
        by_w.setdefault(r["width"], []).append(r)
    per_width = {}
    for w in sorted(by_w):
        e = [r["energy99_median"] for r in by_w[w]]
        p = [r["pr_median"] for r in by_w[w]]
        per_width[w] = {"n_seeds": len(e),
                        "energy99": {"median": float(np.median(e)), "min": min(e), "max": max(e)},
                        "pr": {"median": float(np.median(p)), "min": min(p), "max": max(p)}}
    plat = [r for r in rows if r["width"] in PLATEAU_WIDTHS]
    plateau = {"widths": list(PLATEAU_WIDTHS), "n_checkpoints": len(plat),
               "energy99": float(np.median([r["energy99_median"] for r in plat])) if plat else None,
               "pr": float(np.median([r["pr_median"] for r in plat])) if plat else None}
    return {"per_width": per_width, "plateau": plateau}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    args = ap.parse_args()
    torch.set_grad_enabled(True)
    probe = get_dataloaders(args.dataset, batch_size=256, data_root=str(ROOT / "data"))[3]
    rows = []
    for d, cfg in run_dirs(args.dataset):
        r = checkpoint_counts(d, cfg, probe)
        rows.append(r)
        print(f"  w={r['width']:>3} seed={r['seed']}  energy99={r['energy99_median']:.1f}  "
              f"pr={r['pr_median']:.2f}", flush=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"dataset": args.dataset,
           "provenance": {"git_commit": git("rev-parse", "HEAD"),
                          "git_dirty": bool(git("status", "--porcelain")),
                          "rule": "docs/PROTOCOL.md §6",
                          "params": {"ENERGY": ENERGY, "PLATEAU_WIDTHS": PLATEAU_WIDTHS}},
           "checkpoints": rows, **summarize(rows)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.dataset}.json").write_text(json.dumps(out, indent=2))
    s = out["per_width"]
    print("\nwidth  energy99 (median [min,max])   PR (median)")
    for w, v in s.items():
        print(f"{w:>5}  {v['energy99']['median']:6.1f} [{v['energy99']['min']:.0f},{v['energy99']['max']:.0f}]"
              f"   {v['pr']['median']:6.2f}")
    print(f"plateau (widths {PLATEAU_WIDTHS}): energy99={out['plateau']['energy99']}, pr={out['plateau']['pr']}")


if __name__ == "__main__":
    main()
