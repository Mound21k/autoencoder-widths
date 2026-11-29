"""Tests for src.probes — Phase 0 gate (docs/PROTOCOL.md).

ALL tests must pass before any experiment is run. If a coding session ever
modifies probes.py, these tests are the minimum re-verification.
Run: python -m pytest tests/ -v
"""

import torch

from src.probes import (ActivationCollector, all_rank_estimates,
                        energy_threshold_rank, linear_cka,
                        participation_ratio, stable_rank)

torch.manual_seed(0)


def low_rank_matrix(n=2048, m=256, r=20, noise=0.0):
    U = torch.randn(n, r)
    V = torch.randn(r, m)
    A = U @ V
    if noise:
        A = A + noise * torch.randn(n, m)
    return A


# ---------------- rank estimators ----------------

def test_energy_rank_recovers_exact_rank():
    A = low_rank_matrix(r=20)
    assert energy_threshold_rank(A, 0.999) == 20


def test_energy_rank_robust_to_small_noise():
    A = low_rank_matrix(r=20, noise=1e-4)
    r = energy_threshold_rank(A, 0.99)
    assert 18 <= r <= 22, f"got {r}"


def test_participation_ratio_isotropic():
    # n >> m i.i.d. Gaussian: PR should approach m (all directions equal).
    A = torch.randn(20000, 64)
    pr = participation_ratio(A)
    assert 0.85 * 64 <= pr <= 64.0, f"got {pr}"


def test_participation_ratio_rank_one():
    A = torch.outer(torch.randn(1024), torch.randn(128))
    assert participation_ratio(A) < 1.5


def test_stable_rank_bounds():
    A = low_rank_matrix(r=20)
    sr = stable_rank(A)
    assert 1.0 <= sr <= 20.0 + 1e-6


def test_estimators_invariant_to_mean_shift():
    A = low_rank_matrix(r=15)
    shifted = A + 100.0  # constant offset must be removed by centering
    for f in (participation_ratio, stable_rank):
        assert abs(f(A) - f(shifted)) < 1e-6
    assert energy_threshold_rank(A, 0.99) == energy_threshold_rank(shifted, 0.99)


def test_all_rank_estimates_keys():
    out = all_rank_estimates(torch.randn(512, 32))
    assert set(out) == {"participation_ratio", "stable_rank",
                        "energy_rank_0.99", "energy_rank_0.95", "energy_rank_0.999"}


# ---------------- CKA ----------------

def test_cka_identity_is_one():
    X = torch.randn(512, 64)
    assert abs(linear_cka(X, X) - 1.0) < 1e-9


def test_cka_invariant_to_orthogonal_transform():
    X = torch.randn(512, 64)
    Q, _ = torch.linalg.qr(torch.randn(64, 64, dtype=torch.float64))
    Y = (X.to(torch.float64) @ Q).to(torch.float32)
    assert abs(linear_cka(X, Y) - 1.0) < 1e-4


def test_cka_independent_near_zero():
    X, Y = torch.randn(4096, 32), torch.randn(4096, 32)
    assert linear_cka(X, Y) < 0.05


def test_cka_handles_unequal_widths():
    assert 0.0 <= linear_cka(torch.randn(256, 64), torch.randn(256, 16)) <= 1.0


# ---------------- activation collection + model factories ----------------

def test_collector_on_mlp_ae():
    from src.models import MLPAutoencoder
    model = MLPAutoencoder(input_dim=1024, widths=[64, 32], latent_dim=8)
    x = torch.randn(40, 1, 32, 32)
    loader = [(x[:20],), (x[20:],)]
    with ActivationCollector(model, model.probe_layer_names) as col:
        acts = col.collect(loader)
    assert acts["encoder.enc_0"].shape == (40, 64)
    assert acts["encoder.enc_1"].shape == (40, 32)
    assert acts["encoder.latent"].shape == (40, 8)


def test_conv_ae_shapes():
    from src.models import ConvAutoencoder
    model = ConvAutoencoder(in_channels=3, channels=[16, 32], latent_dim=8,
                            image_size=32)
    x = torch.randn(4, 3, 32, 32)
    assert model(x).shape == x.shape


def test_mlp_ae_roundtrip_shape():
    from src.models import MLPAutoencoder
    model = MLPAutoencoder(input_dim=1024, widths=[128], latent_dim=16)
    x = torch.randn(8, 1, 32, 32)
    assert model(x).shape == x.shape
