"""Config-driven training with rank-trajectory logging (docs/PROTOCOL.md).

FULLY IMPLEMENTED single training loop. One config = one run = one results
directory named by config hash + seed. Hyperparameters are FIXED across all
runs (docs/PROTOCOL.md) — vary architecture via the config, never the recipe.

AE VARIANTS (added 2026-08-10, serves RQ1 Phase B). Two optional
config knobs turn the plain AE into a regularized variant. They are treated as
INDEPENDENT VARIABLES of a setting, not as tunable hyperparameters — fix the
value in the config and never tune it to improve a result (docs/PROTOCOL.md).

    train.input_noise: sigma    denoising AE — Gaussian noise on the INPUT only;
                                the target stays the clean image.
    train.l1_latent:   lambda   sparse AE — lambda * mean(|z|) added to the loss.

NOISE PROTOCOL (the part that protects us from the Part 1 seed-noise failure):
  - TRAINING noise is redrawn every batch. That is the whole point of denoising.
  - EVALUATION noise (val / test / the secondary noisy probe) is drawn from a
    FIXED seed and is identical for every width, every model seed and every
    config. Fresh eval noise would add a random term to the test loss that has
    nothing to do with the model, and the bottleneck oracle compares test losses
    across widths. Freezing it removes that term entirely.
  - The RANK PROBE is fed CLEAN inputs. The rank must describe how the encoder
    represents real data, not the noise we injected; clean probes also keep the
    number comparable to the plain AE on the identical 2,048 images. The
    noisy-probe rank is recorded separately as a secondary number.
  - Noisy inputs are NOT clipped back into [0, 1]. Clipping is a nonlinearity
    that would distort the noise distribution.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from .data import get_dataloaders
from .models import build_model, count_parameters
from .probes import ActivationCollector, all_rank_estimates

RANK_LOG_EPOCHS = {1, 2, 5, 10, 20, 50}  # plus the final epoch, added at runtime

# Frozen evaluation-noise seeds. NEVER make these depend on the model seed or
# the config — that is exactly what they exist to prevent. Distinct bases keep
# val / test / probe from sharing a noise pattern.
EVAL_NOISE_SEED_VAL = 4321
EVAL_NOISE_SEED_TEST = 54321
PROBE_NOISE_SEED = 8765


def set_all_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "NO_GIT"  # invalid for headline results per docs/PROTOCOL.md


def _batch_x(batch) -> torch.Tensor:
    return batch[0] if isinstance(batch, (list, tuple)) else batch


def _frozen_noise(shape, sigma: float, seed: int) -> torch.Tensor:
    """Deterministic Gaussian noise. Same seed -> byte-identical tensor."""
    g = torch.Generator().manual_seed(seed)
    return sigma * torch.randn(shape, generator=g)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str, noise_sigma: float = 0.0,
             noise_seed: int = EVAL_NOISE_SEED_VAL) -> float:
    """Mean per-pixel MSE against the CLEAN target.

    With noise_sigma > 0 the input is corrupted with FROZEN noise (see the
    module docstring) — this is the denoising loss, the quantity the bottleneck
    oracle uses for a DAE. With noise_sigma = 0 it is the plain clean-in loss.
    """
    model.eval()
    crit, total, n = nn.MSELoss(reduction="sum"), 0.0, 0
    for i, batch in enumerate(loader):
        x = _batch_x(batch).to(device)
        inp = x
        if noise_sigma > 0:
            # Per-batch seed: loaders are shuffle=False, so batch order — and
            # therefore the noise each image receives — is fully reproducible.
            inp = x + _frozen_noise(x.shape, noise_sigma, noise_seed + i).to(device)
        total += crit(model(inp), x).item()
        n += x.numel()
    return total / n


def _noisy_probe_loader(probe_dl, sigma: float, batch_size: int) -> DataLoader:
    """A copy of the probe set with FROZEN noise, for the secondary rank read.

    Built as a plain loader so `probes.ActivationCollector` (frozen module) is
    used unchanged.
    """
    X = torch.cat([_batch_x(b) for b in probe_dl], dim=0)
    Xn = X + _frozen_noise(X.shape, sigma, PROBE_NOISE_SEED)
    return DataLoader(TensorDataset(Xn), batch_size=batch_size, shuffle=False)


@torch.no_grad()
def latent_diagnostics(model: nn.Module, loader, device: str) -> dict:
    """Sparsity read-out for the L1 variant (and a free descriptor otherwise).

    `hoyer` is the scale-free sparsity of the code: 0 = every unit equally
    active, 1 = a single unit carries everything. It compares the L1 and L2
    norms of z, so multiplying the whole code by any constant leaves it
    unchanged. That matters because an L1 penalty on the code can be defeated by
    rescaling — the encoder shrinks z, the decoder's input weight grows to
    compensate, the reconstruction is identical and the penalty goes to ~0.
    `mean_abs_z` together with `latent_in_weight_norm` detects exactly that
    failure: if the first falls while the second rises, the penalty is not
    changing the representation, only its scale.
    """
    model.eval()
    zs = []
    for batch in loader:
        zs.append(model.forward_with_latent(_batch_x(batch).to(device))[1].cpu())
    Z = torch.cat(zs, dim=0).double()
    k = Z.shape[1]
    l1 = Z.abs().sum(dim=1)
    l2 = Z.pow(2).sum(dim=1).sqrt().clamp_min(1e-12)
    hoyer = ((k ** 0.5) - l1 / l2) / ((k ** 0.5) - 1) if k > 1 else torch.zeros_like(l1)
    return {
        "hoyer_sparsity": hoyer.mean().item(),
        "mean_abs_z": Z.abs().mean().item(),
        "latent_in_weight_norm": model.latent_in_weight.detach().norm().item(),
    }


def run(config_path: str, seed: int, device: str | None = None) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(config_path).read_text())
    set_all_seeds(seed)

    out_dir = Path("results") / f"{cfg['name']}_{config_hash(cfg)}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    provenance = {"git_commit": git_commit(), "seed": seed, "device": device,
                  "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    train_dl, val_dl, test_dl, probe_dl = get_dataloaders(
        cfg["data"]["dataset"], cfg["train"]["batch_size"],
        num_workers=cfg["train"].get("num_workers", 0))
    model = build_model(cfg).to(device)
    provenance["n_parameters"] = count_parameters(model)

    epochs = cfg["train"]["epochs"]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.MSELoss()
    patience = cfg["train"].get("early_stop_patience", 15)
    log_ranks = cfg.get("log_ranks", True)

    # AE variant knobs (0 = plain autoencoder, the default for every prior run).
    sigma = float(cfg["train"].get("input_noise", 0.0))
    l1_latent = float(cfg["train"].get("l1_latent", 0.0))
    if sigma < 0 or l1_latent < 0:
        raise ValueError("input_noise and l1_latent must be >= 0.")
    provenance.update({"input_noise": sigma, "l1_latent": l1_latent})

    noisy_probe_dl = (_noisy_probe_loader(probe_dl, sigma, cfg["train"]["batch_size"])
                      if (sigma > 0 and log_ranks) else None)

    history, rank_log, latent_log = [], {}, {}
    best_val, best_epoch, since_best = math.inf, -1, 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        model.train()
        for batch in train_dl:
            x = _batch_x(batch).to(device)
            # Denoising: corrupt the INPUT, keep the CLEAN target. Fresh noise
            # every batch, reproducible via the global seed set above.
            inp = x + sigma * torch.randn_like(x) if sigma > 0 else x
            opt.zero_grad()
            if l1_latent > 0:
                recon, z = model.forward_with_latent(inp)
                loss = crit(recon, x) + l1_latent * z.abs().mean()
            else:
                loss = crit(model(inp), x)
            loss.backward()
            opt.step()
        sched.step()

        # Model selection and the oracle metric both use the variant's own task:
        # for a DAE that is the denoising loss (frozen noise in, clean target).
        val_loss = evaluate(model, val_dl, device, sigma, EVAL_NOISE_SEED_VAL)
        history.append({"epoch": epoch, "val_loss": val_loss,
                        "lr": sched.get_last_lr()[0],
                        "seconds": round(time.time() - t_epoch, 3)})

        if log_ranks and (epoch in RANK_LOG_EPOCHS or epoch == epochs):
            with ActivationCollector(model, model.probe_layer_names) as col:
                acts = col.collect(probe_dl, device)          # CLEAN probe (primary)
            rank_log[str(epoch)] = {name: all_rank_estimates(A)
                                    for name, A in acts.items()}
            latent_log[str(epoch)] = latent_diagnostics(model, probe_dl, device)

        if val_loss < best_val - 1e-9:
            best_val, best_epoch, since_best = val_loss, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            since_best += 1
            if since_best >= patience:
                provenance["early_stopped_at"] = epoch
                break

    # Final-state rank snapshot at the best checkpoint
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    if log_ranks:
        with ActivationCollector(model, model.probe_layer_names) as col:
            acts = col.collect(probe_dl, device)
        rank_log["best"] = {name: all_rank_estimates(A) for name, A in acts.items()}
        latent_log["best"] = latent_diagnostics(model, probe_dl, device)
        if noisy_probe_dl is not None:
            # Secondary read only: how the encoder sees CORRUPTED data. Never
            # used for RQ1 — kept because reviewers will ask for it.
            with ActivationCollector(model, model.probe_layer_names) as col:
                nacts = col.collect(noisy_probe_dl, device)
            rank_log["best_noisy_probe"] = {name: all_rank_estimates(A)
                                            for name, A in nacts.items()}

    n_epochs_run = len(history)
    total_s = time.time() - t_start
    provenance.update({
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        # Primary oracle metric: the variant's own task (denoising loss if sigma>0).
        "test_loss": evaluate(model, test_dl, device, sigma, EVAL_NOISE_SEED_TEST),
        # Secondary, free: the plain clean-in / clean-target loss, so a DAE can
        # also be compared on the task a plain AE is trained for.
        "test_loss_clean_input": evaluate(model, test_dl, device),
        "epochs_run": n_epochs_run,
        "total_seconds": round(total_s, 1),
        "mean_epoch_seconds": round(total_s / max(n_epochs_run, 1), 3),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "ranks.json").write_text(json.dumps(rank_log, indent=2))
    (out_dir / "latent_stats.json").write_text(json.dumps(latent_log, indent=2))
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return out_dir


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    print(run(args.config, args.seed))
