"""Smoke tests for the AE variants: denoising (DAE) and sparse L1 (RQ1, Phase B).

These run REAL short trainings on MNIST with a tiny model, so they check the
wiring end to end rather than the arithmetic in isolation. They are the guard
against the two ways this could silently produce garbage:

  1. Evaluation noise that is not frozen. The bottleneck oracle compares test
     losses across widths and seeds; fresh eval noise would add a random term
     that has nothing to do with the model. Part 1 already died from noise of
     that size, so this is tested directly.
  2. An L1 penalty that does not bite. L1 on the code can be defeated by
     rescaling (see configs/mnist_mlp_wide_sparse1e3.yaml), which would leave a
     penalty that shows up in the loss but changes no representation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from src.models import build_model
from src.train import (EVAL_NOISE_SEED_TEST, EVAL_NOISE_SEED_VAL, _frozen_noise,
                       evaluate, latent_diagnostics, run)

REPO_ROOT = Path(__file__).resolve().parents[1]

TINY_CFG = {
    "name": "tiny",
    "data": {"dataset": "mnist"},
    "model": {"kind": "mlp_ae", "input_dim": 1024, "widths": [64, 32],
              "latent_dim": 8},
    "train": {"batch_size": 512, "lr": 0.001, "epochs": 2,
              "early_stop_patience": 15},
    "log_ranks": True,
}


def _write_cfg(sandbox: Path, name: str, **train_overrides) -> str:
    cfg = json.loads(json.dumps(TINY_CFG))  # deep copy
    cfg["name"] = name
    cfg["train"].update(train_overrides)
    path = sandbox / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Isolated cwd so runs write to tmp_path/results, reusing the real data."""
    (tmp_path / "data").symlink_to(REPO_ROOT / "data")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------- #
# The frozen-noise contract
# --------------------------------------------------------------------------- #

def test_frozen_noise_is_reproducible_and_seed_dependent():
    a = _frozen_noise((4, 3), 0.5, 4321)
    b = _frozen_noise((4, 3), 0.5, 4321)
    c = _frozen_noise((4, 3), 0.5, 4322)
    assert torch.equal(a, b), "same seed must give byte-identical noise"
    assert not torch.equal(a, c), "different seed must give different noise"
    assert a.std().item() == pytest.approx(0.5, rel=0.6)


def test_frozen_noise_scales_with_sigma():
    big = _frozen_noise((512, 16), 1.0, 7)
    small = _frozen_noise((512, 16), 0.25, 7)
    assert torch.allclose(big * 0.25, small, atol=1e-6)


def test_eval_noise_is_deterministic_across_calls(sandbox):
    """Two evaluations of the SAME model must agree exactly, not approximately."""
    from src.data import get_dataloaders
    _, val_dl, _, _ = get_dataloaders("mnist", 512)
    model = build_model(TINY_CFG)

    first = evaluate(model, val_dl, "cpu", 0.3, EVAL_NOISE_SEED_VAL)
    second = evaluate(model, val_dl, "cpu", 0.3, EVAL_NOISE_SEED_VAL)
    assert first == second, "eval noise is not frozen — the oracle would be unusable"

    other = evaluate(model, val_dl, "cpu", 0.3, EVAL_NOISE_SEED_TEST)
    assert other != first, "val and test must not share a noise pattern"

    clean = evaluate(model, val_dl, "cpu")
    assert clean != first, "noise_sigma>0 must actually corrupt the input"
    assert first > clean, "denoising loss should exceed the clean-input loss here"


# --------------------------------------------------------------------------- #
# Denoising AE
# --------------------------------------------------------------------------- #

def test_dae_run_records_both_losses_and_noisy_probe(sandbox):
    out = run(_write_cfg(sandbox, "dae", input_noise=0.3), seed=0, device="cpu")
    prov = json.loads((out / "provenance.json").read_text())
    ranks = json.loads((out / "ranks.json").read_text())

    assert prov["input_noise"] == 0.3
    assert prov["l1_latent"] == 0.0
    # Primary metric is the denoising loss; the clean-input loss is secondary.
    assert prov["test_loss"] > prov["test_loss_clean_input"]
    # The secondary noisy-probe rank read must exist for a DAE, and must differ
    # from the primary CLEAN-probe read (RQ1 uses the clean one).
    assert "best_noisy_probe" in ranks
    clean_pr = ranks["best"]["encoder.latent"]["participation_ratio"]
    noisy_pr = ranks["best_noisy_probe"]["encoder.latent"]["participation_ratio"]
    assert clean_pr != noisy_pr


def test_plain_ae_has_no_noisy_probe_and_matching_losses(sandbox):
    out = run(_write_cfg(sandbox, "plain"), seed=0, device="cpu")
    prov = json.loads((out / "provenance.json").read_text())
    ranks = json.loads((out / "ranks.json").read_text())

    assert prov["input_noise"] == 0.0
    assert "best_noisy_probe" not in ranks
    # With sigma = 0 the two metrics are the same measurement.
    assert prov["test_loss"] == pytest.approx(prov["test_loss_clean_input"])


def test_stronger_noise_raises_the_loss_floor(sandbox):
    """More input noise must cost more reconstruction error, not less."""
    weak = run(_write_cfg(sandbox, "n_weak", input_noise=0.2), 0, "cpu")
    strong = run(_write_cfg(sandbox, "n_strong", input_noise=0.6), 0, "cpu")
    lw = json.loads((weak / "provenance.json").read_text())["test_loss"]
    ls = json.loads((strong / "provenance.json").read_text())["test_loss"]
    assert ls > lw


# --------------------------------------------------------------------------- #
# Sparse AE — does the L1 penalty actually bite?
# --------------------------------------------------------------------------- #

def test_latent_diagnostics_shape_and_bounds(sandbox):
    from src.data import get_dataloaders
    _, _, _, probe_dl = get_dataloaders("mnist", 512)
    stats = latent_diagnostics(build_model(TINY_CFG), probe_dl, "cpu")
    assert set(stats) == {"hoyer_sparsity", "mean_abs_z", "latent_in_weight_norm"}
    assert 0.0 <= stats["hoyer_sparsity"] <= 1.0
    assert stats["mean_abs_z"] > 0


def test_l1_penalty_increases_scale_free_sparsity(sandbox):
    """hoyer_sparsity is immune to rescaling, so a rise here is a real effect.

    This is the test that tells us whether the sparse-AE path is worth compute
    at all. If a strong lambda cannot move it, the penalty is being defeated.
    """
    plain = run(_write_cfg(sandbox, "l1_off"), seed=0, device="cpu")
    sparse = run(_write_cfg(sandbox, "l1_on", l1_latent=0.5), seed=0, device="cpu")

    h_plain = json.loads((plain / "latent_stats.json").read_text())["best"]
    h_sparse = json.loads((sparse / "latent_stats.json").read_text())["best"]

    assert h_sparse["hoyer_sparsity"] > h_plain["hoyer_sparsity"], (
        "a strong L1 did not raise scale-free sparsity — the penalty is being "
        "defeated by rescaling; see configs/mnist_mlp_wide_sparse1e3.yaml"
    )
    assert h_sparse["mean_abs_z"] < h_plain["mean_abs_z"]


# --------------------------------------------------------------------------- #
# Timing fields (used by scripts/time_config.py to cost a full run)
# --------------------------------------------------------------------------- #

def test_run_records_wall_clock_timing(sandbox):
    out = run(_write_cfg(sandbox, "timed"), seed=0, device="cpu")
    hist = json.loads((out / "history.json").read_text())
    prov = json.loads((out / "provenance.json").read_text())

    assert all("seconds" in e and e["seconds"] > 0 for e in hist)
    assert prov["epochs_run"] == len(hist) == TINY_CFG["train"]["epochs"]
    assert prov["total_seconds"] > 0
    assert prov["mean_epoch_seconds"] == pytest.approx(
        prov["total_seconds"] / prov["epochs_run"], rel=0.05)
