"""Analysis: correlations, tables, figures (docs/PROTOCOL.md). STUB — Phase 2.

Reads ONLY from results/ directories produced by src.train and src.oracle.
Every number destined for the paper must be traceable to a run directory
(docs/PROTOCOL.md). Statistical floor (docs/PROTOCOL.md): >=5 seeds for headline
numbers, Spearman + Pearson with bootstrap CIs (1000 resamples), mean ± std.

Required outputs:
- rank_vs_oracle_scatter.(png|pdf): predicted vs oracle width, per estimator,
  per epoch k in {1,2,5,10}, annotated with Spearman + CI.
- rank_trajectories.(png|pdf): per-layer rank over epochs, all estimators.
- correlations.csv: dataset, arch, estimator, epoch_k, spearman, ci_lo, ci_hi,
  pearson, n_layers, n_seeds.
- DECISION GATE check (docs/PROTOCOL.md): if best Spearman < 0.5 everywhere,
  print a prominent warning and point to the pivot plan.
"""

from __future__ import annotations


def correlate_rank_with_oracle(results_glob: str, oracle_csv: str) -> "object":
    """Return a dataframe matching correlations.csv schema above."""
    raise NotImplementedError("Phase 2 deliverable — see module docstring.")
