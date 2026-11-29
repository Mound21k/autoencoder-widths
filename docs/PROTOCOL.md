# Study protocol and record

This document defines the measurements used in this repository, records which
approaches were tried and why they were abandoned, and states the pre-registered
rules of the 2026-11 study together with their outcome. Code comments refer to it
as `docs/PROTOCOL.md`.

---

## 1. Scope

The project asks which layer widths of an over-parameterized autoencoder actually
affect its reconstruction error, and whether the required width can be predicted
from the data before training. Experiments use MLP autoencoders on MNIST and
FashionMNIST; a convolutional autoencoder and CIFAR-10 are implemented but were
not part of the reported study.

---

## 2. Canonical definitions

All activation measurements use a fixed probe set of 2,048 images drawn once
(seed 1234) from the validation split; it never changes. Activations are centered
and singular values are computed in float64 (`torch.linalg.svdvals`). Definitions
live in `src/probes.py` and are not modified.

| Estimator | Definition | Meaning |
|---|---|---|
| Participation ratio | `(Σ σᵢ²)² / Σ σᵢ⁴` | number of directions sharing the variance roughly equally |
| Stable rank | `Σ σᵢ² / σ₁²` | total variance relative to the dominant direction |
| Energy-threshold rank | smallest r with `Σ_{i≤r} σᵢ² ≥ 0.99 Σ σᵢ²` | directions needed for 99% of the variance (0.95 and 0.999 also reported) |
| Linear CKA | Kornblith et al. (2019) | rotation- and scale-invariant similarity of two layers |

An earlier version of this work estimated layer capacity from an ε-thresholded QR
rank of the activations. That measure is not used: ReLU activations are almost
always numerically full rank, and the count depends on the arbitrary ε.

---

## 3. Models and training recipe

- **MLP autoencoder.** Encoder `in → w₀ → w₁ → w₂ → w₃ → latent` with ReLU, linear
  latent, mirrored decoder, linear output. The "wide" configuration uses widths
  1024, 512, 256, 128 on 32×32 inputs (1,024 pixels).
- **Recipe, identical for every run:** Adam, learning rate 1e-3, cosine decay,
  batch 256, MSE loss, 100 epochs, early-stopping patience 15. The recipe is never
  tuned per model, so that size comparisons are not confounded by tuning.
- **Provenance:** every run stores its config, config hash and git commit; one
  config produces one results directory.

---

## 4. Statistical standards

- 10 seeds for every boundary decision and headline number.
- Per-seed loss distributions can be multi-modal (different optimization basins),
  so per-seed values are reported, not only means.
- **Self-consistency check.** Any rule of the form "within δ of the reference"
  is usable only if the reference passes its own rule, under fresh seeds, in at
  least 90% of bootstrap resamples.
- Uncertainty from seed bootstraps (2,000 resamples for the bend and the oracle).
- Negative and null results are reported with the same detail as positive ones.

---

## 5. What was tried before the 2026-11 study

All of the following were measured on the MNIST wide MLP autoencoder (and, where
noted, FashionMNIST). Raw curves are in `results_summary/`.

1. **Marginal per-layer width oracle.** Narrow one encoder layer while all others
   stay at full width; choose the smallest width within δ = 2% of the full model.
   *Failed:* the width–loss curve is non-monotone because a narrow middle layer
   creates a compress-then-expand shape (e.g. 1024 → 32 → 512).
2. **Symmetric-pair variant.** Narrow an encoder layer together with its decoder
   mirror. *Failed:* the narrowed decoder layer acts as a second bottleneck.
3. **Cascading oracle.** Size the deepest layer first and keep each found width
   fixed while sizing the next. *The method worked (curves became monotone), but
   there was no signal:* encoder curves are flat. Per-layer ranges tested:
   enc_2 64–256 (4×), enc_1 256–512 (2×), enc_0 512–1024 (2×), on MNIST and
   FashionMNIST. The widest flat range comes from the marginal sweep of the first
   encoder layer with the decoder at full width: 32–1024 units (32×), loss
   0.0062–0.0076.
4. **The δ = 2% band is below the noise floor on MNIST.** The band is a loss
   difference of about 1.4 × 10⁻⁴; the seed-to-seed spread is 5–10× larger. A
   3-seed mean of the full model failed its own 2% rule about 44% of the time.
5. **Final-epoch activation rank as ground truth.** Rejected as near-circular: it
   measures the same network whose size it is meant to predict.
6. **δ = 2% bottleneck oracle (10 widths × 10 seeds, MNIST).** Self-consistency
   80.2% (required 90%). Over 2,000 seed resamples the selected width was 24, 32,
   48 or 64 with probabilities 6%, 29%, 31% and 34%.

**Positive finding from the same run:** bottleneck width is a real requirement.
Test loss grows 3.5× from width 64 to width 2, and every step below width 24 is
larger than the seed noise.

---

## 6. Pre-registered study (2026-11)

The rules below were written before the analysis of the new data and applied
unchanged to both datasets.

**Hypothesis.** In an MLP autoencoder only the bottleneck width needs sizing, and
the required bottleneck width (the *bend*) equals the local intrinsic dimension of
the data, measured from the data side and from the network side.

**Rule 1: the bend.** Per-seed test losses of the bottleneck sweep (widths
2–64, 10 seeds). With x = log₂(width) and y = log₁₀(mean loss), fit a continuous
two-segment line by least squares; the breakpoint b is searched on a 0.01 grid
over [log₂ 6, log₂ 32], so each segment covers at least three widths.
Bend = 2^b. 90% interval: 5th–95th percentile over 2,000 seed bootstraps
(RNG seed 0). Implemented in `scripts/bend.py`.

**Rule 2: data-side estimators** (`scripts/intrinsic_dim.py`). The first 10,000
training images (32×32, flattened, values in [0, 1]); exact duplicates dropped;
Euclidean distances.
- *TwoNN* (Facco et al., 2017), **primary**: μ = r₂/r₁; the largest 10% of μ are
  discarded; slope through the origin of −log(1 − F(μ)) against log μ.
- *Levina–Bickel MLE*, k = 10 and k = 20, averaged with the MacKay–Ghahramani
  correction.
- *Local PCA*: 1,000 anchor points (RNG seed 0), 50 nearest neighbours each,
  centered; number of directions holding 90% of the local variance; median.
- *Gate:* each estimator must be within 25% of the truth on a 5-D linear subspace
  and a 10-D curved manifold embedded in 1,024 dimensions. All four passed
  (results in `results_summary/poster_id/selftest.json`).

**Rule 3: network-side count** (`scripts/decoder_jacobian.py`). For each trained
bottleneck checkpoint: encode the probe images, compute the decoder Jacobian
J(z) (1024 × width) in float64, count its singular values with the energy-99%
rank (**primary**) and the participation ratio. Median over images, then over
seeds. *Prediction:* below the bend the count is close to the width; above it
the count stops growing. Plateau value = median over all checkpoints of widths 32,
48 and 64.

**Rule 4: agreement** (`scripts/bend.py`). *Agree:* inside the bend's 90%
interval. *Close:* within a factor of 1.5 of the nearer end. *Disagree:*
otherwise. Every estimate is reported; the headline uses the two primary ones.

### 6.1 Results

| | MNIST | FashionMNIST |
|---|---|---|
| Bend [90% interval] | 14.5 [14.0, 15.0] | 9.7 [9.5, 9.9] |
| TwoNN (primary) | 14.3, agree | 15.5, disagree |
| Levina–Bickel k = 10 / 20 | 12.8 / 12.3, close | 13.5 / 12.6, close |
| Local PCA | 24, disagree | 25, disagree |
| Decoder Jacobian plateau (primary) | 19, close | 19.5, disagree |
| δ = 2% oracle | random (self-consistency 80.2%) | 24 in 73% of resamples (self-consistency 99.5%) |

The hypothesis holds on MNIST and fails on FashionMNIST. The bend intervals
reflect seed variation only, not the error of the two-segment model; the
FashionMNIST curve has no sharp corner.

### 6.2 Exploratory follow-up (designed after the results above)

*Question:* is the high local-PCA count caused by neighbourhoods that are too
large relative to the curvature of the data? *Test* (`scripts/local_pca_scale.py`):
keep k = 50 and the same anchors, search neighbours among 10,000, 20,000, 40,000
and all training images, so that neighbourhoods shrink. *Prediction:* the count
falls toward the bend. *Outcome:* 24 → 23 (MNIST) and 25 → 25 (FashionMNIST)
while the median neighbourhood radius shrank by only about 13%. The explanation
is not supported, and the test had limited power.

The poster's exploratory panel (all estimates on one axis) is likewise post hoc
and does not replace the verdicts above.

### 6.3 Note on the record

The rules in this section were fixed in writing before the new analyses were run,
but they entered version control in the same commit as the results. The order of
events is documented in the authors' working notes, not by separate commits.

---

## 7. Open items

- Denoising and sparse (L1) autoencoder variants are implemented and tested
  (`train.input_noise`, `train.l1_latent`) but were not run.
- `ActivationCollector` flattens convolutional feature maps `(n, c, h, w)` into
  `(n, c·h·w)`. This is fine for the linear bottleneck but affects per-layer rank
  and CKA on convolutional layers; an alternative is `(n·h·w, c)`.
- Depth (which layers can be removed) was not tested.
- Weighting data directions by their contribution to the loss, rather than only
  counting them, is the main open question raised by the FashionMNIST result.

---

## References

- Facco, E., d'Errico, M., Rodriguez, A., Laio, A. (2017). Estimating the intrinsic
  dimension of datasets by a minimal neighborhood information. *Scientific Reports* 7.
- Levina, E., Bickel, P. (2005). Maximum likelihood estimation of intrinsic dimension. *NeurIPS*.
- Kornblith, S., Norouzi, M., Lee, H., Hinton, G. (2019). Similarity of neural network
  representations revisited. *ICML*.
- Ansuini, A., Laio, A., Macke, J. H., Zoccolan, D. (2019). Intrinsic dimension of data
  representations in deep neural networks. *NeurIPS*.
- Blalock, D., Gonzalez Ortiz, J. J., Frankle, J., Guttag, J. (2020). What is the state of
  neural network pruning? *MLSys*.
