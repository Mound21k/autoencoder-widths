"""Unit tests for the bottleneck-oracle search logic (no training).

Same discipline as tests/test_oracle.py: the decision rules are tested on
synthetic numbers so that when real runs arrive, only the numbers are in
question, not the logic that judges them. These tests cover the two protocol
checks that decide whether a Phase B setting is usable at all.
"""

from __future__ import annotations

import pytest

from src.sweep import (DELTA, knee_resolvable, latent_cfg, latent_grid,
                       oracle_from_curve, planned_runs, reference_cfg,
                       self_consistency_rate, stats_of)

BASE = {
    "name": "demo",
    "data": {"dataset": "mnist"},
    "model": {"kind": "mlp_ae", "input_dim": 1024,
              "widths": [1024, 512, 256, 128], "latent_dim": 64},
    "train": {"batch_size": 256, "lr": 0.001, "epochs": 100},
    "log_ranks": True,
}


# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #

def test_grid_stops_at_ceiling_and_includes_it():
    g = latent_grid(64)
    assert g[-1] == 64
    assert all(w <= 64 for w in g)
    assert g == sorted(set(g))


def test_grid_adds_a_ceiling_not_on_the_standard_ladder():
    assert latent_grid(40)[-1] == 40


def test_grid_rejects_nonpositive_ceiling():
    with pytest.raises(ValueError):
        latent_grid(0)


# --------------------------------------------------------------------------- #
# Config builders — the sweep must change ONLY the latent width
# --------------------------------------------------------------------------- #

def test_latent_cfg_changes_only_the_bottleneck():
    cfg = latent_cfg(BASE, 16)
    assert cfg["model"]["latent_dim"] == 16
    # Encoder widths are a dead path (docs/PROTOCOL.md) — they must never move.
    assert cfg["model"]["widths"] == BASE["model"]["widths"]
    assert cfg["train"] == BASE["train"]
    assert cfg["log_ranks"] is False          # sweep points need loss only
    assert BASE["model"]["latent_dim"] == 64  # base config untouched


def test_reference_cfg_keeps_rank_logging_on():
    """RQ1 reads the early bottleneck rank from the reference run."""
    assert reference_cfg(BASE)["log_ranks"] is True
    assert reference_cfg(BASE)["model"]["latent_dim"] == 64


def test_reference_and_sweep_points_get_distinct_names():
    names = {reference_cfg(BASE)["name"], latent_cfg(BASE, 16)["name"],
             latent_cfg(BASE, 32)["name"]}
    assert len(names) == 3


def test_planned_runs_counts_reference_plus_widths_below_ceiling():
    runs = planned_runs(BASE, seeds=[0, 1])
    expected_cfgs = len(latent_grid(64))      # widths below ceiling + reference
    assert len(runs) == expected_cfgs * 2
    assert all(not cached for *_, cached in runs)  # nothing on disk in a test


# --------------------------------------------------------------------------- #
# stats_of
# --------------------------------------------------------------------------- #

def test_stats_of_reports_mean_std_and_standard_error():
    s = stats_of([1.0, 2.0, 3.0, 4.0])
    assert s["mean"] == pytest.approx(2.5)
    assert s["std"] == pytest.approx(1.2909944, rel=1e-5)   # sample std
    assert s["se"] == pytest.approx(s["std"] / 2.0)          # sqrt(4) = 2
    assert s["n"] == 4


def test_stats_of_single_seed_has_zero_spread():
    s = stats_of([0.01])
    assert s["std"] == 0.0 and s["se"] == 0.0


# --------------------------------------------------------------------------- #
# Check (a) — self-consistency
# --------------------------------------------------------------------------- #

def test_self_consistency_is_high_when_seeds_agree():
    """Tight seeds -> the reference reliably matches itself."""
    losses = [0.0100, 0.0101, 0.0100, 0.0099, 0.0100,
              0.0101, 0.0100, 0.0100, 0.0099, 0.0101]
    assert self_consistency_rate(losses, DELTA) > 0.95


def test_self_consistency_fails_when_spread_exceeds_the_band():
    """This is the 2026-07-03 failure: seed spread far wider than the 2% band."""
    losses = [0.008, 0.012, 0.0085, 0.0125, 0.009,
              0.013, 0.0082, 0.0128, 0.0095, 0.0115]
    assert self_consistency_rate(losses, DELTA) < 0.90


def test_self_consistency_is_deterministic():
    losses = [0.010, 0.011, 0.009, 0.012, 0.0105]
    a = self_consistency_rate(losses, DELTA, rng_seed=7)
    b = self_consistency_rate(losses, DELTA, rng_seed=7)
    assert a == b


def test_self_consistency_improves_with_more_seeds_per_draw():
    """Averaging more seeds shrinks the spread of the mean, so the rate rises."""
    losses = [0.008, 0.012, 0.0085, 0.0125, 0.009,
              0.013, 0.0082, 0.0128, 0.0095, 0.0115]
    few = self_consistency_rate(losses, DELTA, n_seeds=2, rng_seed=1)
    many = self_consistency_rate(losses, DELTA, n_seeds=10, rng_seed=1)
    assert many > few


def test_self_consistency_needs_at_least_two_seeds():
    with pytest.raises(ValueError):
        self_consistency_rate([0.01], DELTA)


# --------------------------------------------------------------------------- #
# Check (b) — knee resolvability
# --------------------------------------------------------------------------- #

def test_knee_resolvable_when_rise_clears_the_noise():
    at_oracle = stats_of([0.0100, 0.0101, 0.0099, 0.0100, 0.0100])
    at_smaller = stats_of([0.0200, 0.0201, 0.0199, 0.0200, 0.0200])
    k = knee_resolvable(at_oracle, at_smaller)
    assert k["resolvable"] and k["rise"] == pytest.approx(0.01, rel=1e-3)


def test_knee_not_resolvable_when_rise_is_inside_the_noise():
    """A tiny rise buried in wide seed spread must NOT count as an elbow."""
    at_oracle = stats_of([0.008, 0.012, 0.009, 0.013, 0.010])
    at_smaller = stats_of([0.0085, 0.0125, 0.0095, 0.0135, 0.0105])
    assert not knee_resolvable(at_oracle, at_smaller)["resolvable"]


def test_knee_uses_the_standard_error_of_the_difference():
    """Both sides contribute noise; using one side alone would overstate the knee."""
    a = stats_of([0.010, 0.011, 0.009, 0.012, 0.008])
    b = stats_of([0.020, 0.021, 0.019, 0.022, 0.018])
    k = knee_resolvable(a, b)
    assert k["se_of_rise"] > max(a["se"], b["se"])
    assert k["se_of_rise"] == pytest.approx((a["se"] ** 2 + b["se"] ** 2) ** 0.5)


def test_knee_rejects_a_fall_instead_of_a_rise():
    """If the smaller width is BETTER, there is no knee here at all."""
    at_oracle = stats_of([0.020, 0.020, 0.020])
    at_smaller = stats_of([0.010, 0.010, 0.010])
    assert not knee_resolvable(at_oracle, at_smaller)["resolvable"]


# --------------------------------------------------------------------------- #
# Picking the oracle width off the curve
# --------------------------------------------------------------------------- #

def test_oracle_is_the_smallest_width_inside_the_band():
    grid = [4, 8, 16, 32, 64]
    means = {4: 0.030, 8: 0.020, 16: 0.0102, 32: 0.0100, 64: 0.0100}
    # band = 0.0100 * 1.02 = 0.0102 -> width 16 is the smallest that fits
    assert oracle_from_curve(grid, means, 0.0100, DELTA) == 16


def test_oracle_falls_back_to_the_ceiling_when_nothing_passes():
    grid = [4, 8, 16, 32, 64]
    means = {4: 0.9, 8: 0.8, 16: 0.7, 32: 0.6, 64: 0.5}
    assert oracle_from_curve(grid, means, 0.010, DELTA) == 64


def test_oracle_can_be_the_smallest_width_when_the_curve_is_flat():
    """The Part 1 signature: loss flat across the whole range."""
    grid = [4, 8, 16, 32, 64]
    means = {w: 0.0100 for w in grid}
    assert oracle_from_curve(grid, means, 0.0100, DELTA) == 4
