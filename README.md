# Which Widths Matter in an Autoencoder?

**Bottleneck size, intrinsic dimension, and seed noise in over-parameterized MLP autoencoders.**

MohammadHossein Shamsipoor¹, Aida Khaleghi², Mahdi Eftekhari¹
¹ Shahid Bahonar University of Kerman · ² Iran University of Science and Technology

Poster submitted to the 11th Winter Seminar Series (WSS), 2026: [`poster/main.pdf`](poster/main.pdf)

---

## Summary

Autoencoders are usually built with many more units than they need, and their
widths are chosen by trial and error. This repository contains the experiments
behind three findings:

1. **Only the narrowest layer has to be sized.** The first encoder layer of an
   MLP autoencoder can shrink from 1,024 to 32 units (32×) with the test loss
   staying within ±10% of the full model. The loss rises only when a layer
   becomes narrower than about 24 units.
2. **Intrinsic dimension predicts the bottleneck on MNIST, but not on
   FashionMNIST.** In a pre-registered comparison, the training-free TwoNN
   estimate matches the bottleneck bend on MNIST (14.3 vs. 14.5) but not on
   FashionMNIST (15.5 vs. 9.7).
3. **"Within 2% of the full model" sizing rules can be decided by seed noise.**
   On MNIST the seed-to-seed spread exceeds the 2% band and the selected width
   varies from 24 to 64 by chance. A simple self-consistency check detects this
   case in advance.

Wide decoders also use only about 20 of their 64 latent directions on both
datasets, measured from the singular values of the decoder Jacobian.

| | MNIST | FashionMNIST |
|---|---|---|
| Bottleneck bend [90% interval] | 14.5 [14.0, 15.0] | 9.7 [9.5, 9.9] |
| TwoNN intrinsic dimension | 14.3 (agree) | 15.5 (disagree) |
| Decoder Jacobian plateau | 19 (close) | 19.5 (disagree) |
| 2% rule self-consistency | 80.2% (unreliable) | 99.5% |

The full protocol, the approaches that were tried and abandoned, and the
pre-registered rules are in [`docs/PROTOCOL.md`](docs/PROTOCOL.md). A longer
narrative of the first phase of the project is in
[`reports/`](reports/booklet_2026-06-26_to_2026-08-26.md).

---

## Repository layout

```
src/              experiment harness
  data.py         fixed train/val/test splits and the fixed 2,048-image probe set
  models.py       width-parameterized MLP and convolutional autoencoders
  train.py        the single training loop (fixed recipe, provenance, rank logging)
  probes.py       effective-rank estimators, linear CKA, activation collector
  sweep.py        bottleneck-width sweep with self-consistency and resolvability checks
  oracle.py       per-layer width oracles (kept to reproduce the abandoned approaches)
scripts/          analyses: intrinsic dimension, decoder Jacobian, bend fit, figures
configs/          one YAML file per experimental setting
results_summary/  per-seed losses and analysis outputs behind every figure (~100 KB)
poster/           LaTeX source, figures and PDF of the poster
docs/PROTOCOL.md  definitions, history of the study, pre-registered rules, results
tests/            unit tests for the harness
```

---

## Reproducing the results

**Setup** (Python ≥ 3.14; a CUDA GPU is recommended for training):

```bash
pip install -r requirements.txt      # or: uv sync
python -m pytest tests/              # 57 tests; 7 download MNIST on first run
```

**Figures from the included summary data** (no training, about one minute):

```bash
python scripts/poster_figures.py     # writes poster/figures/
```

**Full pipeline from scratch.** MNIST and FashionMNIST are downloaded to `data/`
on first use. Each sweep is 100 training runs (10 widths × 10 seeds), roughly
3–5 hours on a laptop GPU. Runs are cached by config hash, so an interrupted sweep
resumes where it stopped.

```bash
python -m src.sweep configs/mnist_mlp_wide.yaml          # bottleneck sweep
python -m src.sweep configs/fashionmnist_mlp_wide.yaml
python scripts/intrinsic_dim.py mnist fashionmnist       # data-side estimates (CPU, minutes)
python scripts/decoder_jacobian.py mnist                 # network-side counts (CPU, minutes)
python scripts/decoder_jacobian.py fashionmnist
python scripts/bend.py mnist                             # bend, interval and verdicts
python scripts/bend.py fashionmnist
python scripts/export_summary.py                         # refresh results_summary/
python scripts/poster_figures.py
```

A single run: `python -m src.train configs/mnist_mlp_wide.yaml --seed 0`. Each run
writes `results/<name>_<config-hash>_seed<seed>/` with its config, training
history, rank trajectories, provenance (git commit) and best checkpoint.

**Poster.** From `poster/`, compile with XeLaTeX or LuaLaTeX plus BibTeX, for
example `latexmk -lualatex main.tex`. Fonts and logos are included.

---

## Citation

```bibtex
@misc{shamsipoor2026widths,
  title  = {Which Widths Matter in an Autoencoder? Bottleneck Size, Intrinsic Dimension, and Seed Noise},
  author = {Shamsipoor, MohammadHossein and Khaleghi, Aida and Eftekhari, Mahdi},
  year   = {2026},
  note   = {Poster, 11th Winter Seminar Series},
  url    = {https://mound21k.github.io}
}
```

## License

Code is released under the [MIT License](LICENSE). The poster, report, protocol
and figures are released under [CC BY 4.0](LICENSE-docs.md). The bundled Lato and
Raleway fonts keep their SIL Open Font License; the university and seminar logos
belong to their owners.
