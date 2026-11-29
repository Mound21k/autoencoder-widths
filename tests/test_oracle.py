"""Unit tests for the oracle search logic (no training).

These cover the pure helpers that decide the oracle width, so the expensive
training path can be trusted to feed correct numbers into correct logic.
"""

import random

import pytest

from src.oracle import (_variant_cfg, bisect_smallest_passing, cascade_order,
                        chain_variant_cfg, enumerate_layers, grid_for,
                        grid_with_floor, monotonicity_violations)


def test_grid_for_clips_and_includes_full():
    assert grid_for(32) == [8, 16, 24, 32]
    assert grid_for(64) == [8, 16, 24, 32, 48, 64]
    assert max(grid_for(512)) == 512
    assert grid_for(20) == [8, 16, 20]  # off-grid full width still included


def test_bisect_matches_linear_scan_random():
    grid = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    rng = random.Random(0)
    for _ in range(200):
        knee = rng.choice(grid)                      # smallest passing width
        passes = lambda w, k=knee: w >= k
        idx = bisect_smallest_passing(grid, passes)
        assert grid[idx] == knee
        assert passes(grid[idx]) and (idx == 0 or not passes(grid[idx - 1]))


def test_bisect_only_full_width_passes():
    grid = [8, 16, 32]
    passes = lambda w: w >= 32
    assert grid[bisect_smallest_passing(grid, passes)] == 32


def test_bisect_smallest_width_passes():
    grid = [8, 16, 32]
    assert grid[bisect_smallest_passing(grid, lambda w: True)] == 8


def test_monotonicity_clean_curve_has_no_violations():
    grid = [8, 16, 24, 32]
    mean = {8: 0.012, 16: 0.0095, 24: 0.0085, 32: 0.0084}
    std = {w: 0.0002 for w in grid}
    assert monotonicity_violations(grid, mean, std) == []


def test_monotonicity_detects_real_bump():
    grid = [8, 16, 24, 32]
    mean = {8: 0.012, 16: 0.0095, 24: 0.0110, 32: 0.0084}  # 24 worse than 16
    std = {w: 0.0002 for w in grid}                        # bump >> noise
    viol = monotonicity_violations(grid, mean, std)
    assert len(viol) == 1 and viol[0][0] == 16 and viol[0][1] == 24


def test_monotonicity_ignores_within_noise_wiggle():
    grid = [8, 16, 24, 32]
    mean = {8: 0.012, 16: 0.0095, 24: 0.0096, 32: 0.0084}  # tiny rise
    std = {w: 0.0005 for w in grid}                        # within noise
    assert monotonicity_violations(grid, mean, std) == []


def test_enumerate_layers_mlp_encoder_plus_latent():
    cfg = {"model": {"kind": "mlp_ae", "widths": [512, 256, 128, 64],
                     "latent_dim": 32}}
    layers = enumerate_layers(cfg)
    assert [l["id"] for l in layers] == [
        "enc_0", "enc_1", "enc_2", "enc_3", "latent"]
    assert layers[0]["full"] == 512 and layers[-1]["full"] == 32
    assert layers[0]["kind"] == "encoder" and layers[-1]["kind"] == "latent"


# --- cascading oracle helpers (docs/PROTOCOL.md, 2026-07-03) ---------

WIDE_CFG = {"name": "wide", "data": {"dataset": "mnist"},
            "model": {"kind": "mlp_ae", "input_dim": 1024,
                      "widths": [1024, 512, 256, 128], "latent_dim": 64},
            "train": {"batch_size": 256}, "log_ranks": True}


def test_cascade_order_deepest_first():
    order = [l["id"] for l in cascade_order(enumerate_layers(WIDE_CFG))]
    assert order == ["latent", "enc_3", "enc_2", "enc_1", "enc_0"]


def test_grid_with_floor_clips_below_and_keeps_full():
    assert grid_with_floor(256, 64) == [64, 96, 128, 192, 256]
    assert grid_with_floor(256, None) == grid_for(256)
    # an off-grid floor (e.g. a deeper layer's off-grid full width) is kept
    assert grid_with_floor(256, 20) == [20, 24, 32, 48, 64, 96, 128, 192, 256]


def test_grid_with_floor_rejects_non_funnel():
    with pytest.raises(ValueError):
        grid_with_floor(128, 256)


def test_chain_variant_matches_marginal_when_deeper_layers_full():
    # deeper layers at their FULL widths -> config must be bit-identical to
    # the marginal variant, so cached 2026-07-01 runs are reused from disk
    enc_3 = enumerate_layers(WIDE_CFG)[3]
    chain = chain_variant_cfg(WIDE_CFG, enc_3, 96, {"latent": 64})
    assert chain == _variant_cfg(WIDE_CFG, enc_3, 96)
    assert chain["name"] == "oracle_wide_enc_3_w96"


def test_chain_variant_applies_deeper_oracle_widths():
    enc_2 = enumerate_layers(WIDE_CFG)[2]
    cfg = chain_variant_cfg(WIDE_CFG, enc_2, 96, {"latent": 64, "enc_3": 64})
    assert cfg["model"]["widths"] == [1024, 512, 96, 64]  # swept + deeper oracle
    assert cfg["model"]["latent_dim"] == 64
    assert cfg["model"]["decoder_widths"] == [128, 256, 512, 1024]  # pinned full
    assert cfg["name"] == "oraclechain_wide_enc_2_w96"
    assert cfg["log_ranks"] is False
    assert WIDE_CFG["model"]["widths"] == [1024, 512, 256, 128]  # base untouched
