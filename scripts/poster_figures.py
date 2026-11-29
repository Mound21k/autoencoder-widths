"""Poster figures (WSS poster, 2026-11). Reads only results_summary/; writes poster/figures/*.

results_summary/ is produced by scripts/export_summary.py and is version-controlled.

fig1_bottleneck  - loss vs bottleneck width, both datasets, bend interval + TwoNN
fig2_encoder     - first encoder layer vs bottleneck, % loss change (MNIST)
fig3_oracle      - 2% oracle answer under seed resampling, both datasets
fig4_jacobian    - decoder Jacobian count vs bottleneck width
fig5_exploratory - EXPLORATORY: all width estimates on one axis
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sweep import oracle_from_curve  # noqa: E402

DATA = ROOT / "results_summary"
OUT = ROOT / "poster" / "figures"
FONT_DIR = ROOT / "poster" / "fonts" / "lato"
for f in FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

C = {"mnist": "#2a78d6", "fashionmnist": "#eb6834"}          # validated categorical slots 1-2
NAME = {"mnist": "MNIST", "fashionmnist": "FashionMNIST"}
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#6b6a66"
DS = ("mnist", "fashionmnist")

plt.rcParams.update({
    "font.family": "Lato", "font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2.2, "legend.frameon": False, "pdf.fonttype": 42,
})


def load_curve(ds):
    rows = list(csv.DictReader(open(DATA / f"bn_oracle_{ds}_mlp_wide" / "curve.csv")))
    w = np.array([int(r["width"]) for r in rows])
    L = np.array([[float(r[f"seed{i}"]) for i in range(10)] for r in rows])
    o = np.argsort(w)
    return w[o], L[o]


def jload(*p):
    return json.loads((DATA / Path(*p)).read_text())


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ fig 1
def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    for ax, ds in zip(axes, DS):
        w, L = load_curve(ds)
        b = jload("poster_bend", f"{ds}.json")
        tw = jload("poster_id", f"{ds}.json")["estimates"]["twonn"]
        lo, hi = b["ci90"]
        ax.axvspan(lo, hi, color=C[ds], alpha=0.18, lw=0)
        for j in range(L.shape[1]):
            ax.scatter(w * np.exp(np.random.default_rng(j).normal(0, 0.02, len(w))), L[:, j],
                       s=14, color=C[ds], alpha=0.35, lw=0)
        ax.plot(w, L.mean(1), color=C[ds], marker="o", ms=8, mec="white", mew=1.5)
        ax.axvline(tw, color=INK, ls=(0, (4, 3)), lw=1.6)
        ax.set_yscale("log")
        log2_axis(ax, [2, 4, 8, 16, 32, 64])
        ax.set_title(NAME[ds], loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("bottleneck width")
        yt = ax.get_ylim()
        ax.text(lo / 1.08, yt[0] * 1.08, f"bend {b['bend']:.1f}\n[{lo:.1f}, {hi:.1f}]",
                color=INK, fontsize=15, va="bottom", ha="right")
        ax.text(tw * 1.08, yt[1] * 0.52, f"TwoNN {tw:.1f}", color=INK, fontsize=15, va="top")
    axes[0].set_ylabel("test loss (MSE, log scale)")
    fig.tight_layout()
    save(fig, "fig1_bottleneck")


# ------------------------------------------------------------------ fig 2
def fig2():
    ref = np.mean([float(r["test_loss"]) for r in
                   csv.DictReader(open(DATA / "oracle_cascade_mnist_mlp_wide/curves.csv"))
                   if r["layer"] == "reference"])
    enc = {}
    for r in csv.DictReader(open(DATA / "enc0_marginal_mnist_mlp_wide.csv")):  # decoder at full width
        enc.setdefault(int(r["enc0_width"]), []).append(float(r["test_loss"]))
    enc[1024] = [ref]
    ew = np.array(sorted(enc))
    ey = np.array([100 * (np.mean(enc[k]) / ref - 1) for k in ew])
    w, L = load_curve("mnist")
    by = 100 * (L.mean(1) / L[-1].mean() - 1)

    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.axhspan(-10, 10, color=GRID, alpha=0.7, lw=0, zorder=0)
    ax.text(1000, 12, "±10% of full-model loss", color=INK2, fontsize=13, ha="right", va="bottom")
    ax.plot(w, by, color=C["mnist"], marker="o", ms=8, mec="white", mew=1.5,
            label="Bottleneck width varied (encoder at full width; 10 seeds)")
    ax.plot(ew, ey, color=NEUTRAL, marker="s", ms=8, mec="white", mew=1.5,
            label="First encoder layer varied (other layers at full width; 3 seeds)")
    log2_axis(ax, [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    ax.set_xlabel("width of the varied layer (log scale)")
    ax.set_ylabel("change in test loss vs.\nfull model (%)")
    ax.annotate("flat from 32 to 1024 units", xy=(180, 2), xytext=(110, 70),
                color=INK, fontsize=14, ha="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.3))
    ax.annotate("rises once the layer is narrower\nthan about 24 units", xy=(16, 68),
                xytext=(19, 150), color=INK, fontsize=14,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.3))
    ax.legend(loc="upper right", fontsize=14, handlelength=2.2)
    ax.set_ylim(-20, 265)
    ax.set_title("MNIST: width affects the loss only for narrow layers", loc="left",
                 color=INK, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig2_encoder")


# ------------------------------------------------------------------ fig 3
def oracle_boot(ds, n=2000, seed=0):
    w, L = load_curve(ds)
    rng = np.random.default_rng(seed)
    grid = list(w)
    out = []
    for _ in range(n):
        m = {int(wi): row[rng.integers(0, 10, 10)].mean() for wi, row in zip(w, L)}
        out.append(oracle_from_curve(grid, m, m[64]))
    vals, cnt = np.unique(out, return_counts=True)
    return dict(zip(vals.tolist(), (cnt / n).tolist()))


def fig3():
    res = {ds: oracle_boot(ds) for ds in DS}
    widths = sorted(set().union(*[r.keys() for r in res.values()]))
    x = np.arange(len(widths))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    bw = 0.38
    for k, ds in enumerate(DS):
        y = [100 * res[ds].get(wi, 0) for wi in widths]
        bars = ax.bar(x + (k - 0.5) * (bw + 0.02), y, bw, color=C[ds], label=NAME[ds], zorder=3)
        for xi, yi in zip(x + (k - 0.5) * (bw + 0.02), y):
            if yi >= 1:
                ax.text(xi, yi + 1.5, f"{yi:.0f}%", ha="center", color=INK, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([str(wi) for wi in widths])
    ax.set_xlabel("oracle answer (bottleneck width)")
    ax.set_ylabel("share of 2,000 seed resamples (%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left")
    ax.set_title("The 2% rule: random on MNIST, mostly 24 on FashionMNIST", loc="left",
                 color=INK, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_oracle")
    (OUT / "fig3_oracle_values.json").write_text(json.dumps(res, indent=2))


# ------------------------------------------------------------------ fig 4
def fig4():
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.plot([2, 64], [2, 64], color=INK2, ls=(0, (4, 3)), lw=1.4)
    ax.text(28, 46, "all latent units used", color=INK2, fontsize=14, ha="right")
    for ds in DS:
        pw = jload("poster_jacobian", f"{ds}.json")["per_width"]
        w = np.array(sorted(int(k) for k in pw))
        med = np.array([pw[str(k)]["energy99"]["median"] for k in w])
        lo = med - np.array([pw[str(k)]["energy99"]["min"] for k in w])
        hi = np.array([pw[str(k)]["energy99"]["max"] for k in w]) - med
        ax.errorbar(w, med, yerr=[lo, hi], color=C[ds], marker="o", ms=8, mec="white",
                    mew=1.5, capsize=4, label=NAME[ds])
        ax.text(66, med[-1] + (1.2 if ds == "fashionmnist" else -2.4), NAME[ds],
                color=INK, fontsize=15, va="center")
    log2_axis(ax, [2, 4, 8, 16, 32, 64])
    ax.set_yscale("log", base=2)
    ax.set_yticks([2, 4, 8, 16, 32, 64])
    ax.set_yticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("bottleneck width")
    ax.set_ylabel("directions the decoder uses\n(Jacobian, 99% energy)")
    ax.legend(loc="lower right")
    ax.set_title("Directions used by the decoder", loc="left", color=INK, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_jacobian")


# ------------------------------------------------------------------ fig 5
def fig5(oracle):
    rows = [("bend", "bend"), ("2% rule", "oracle"),
            ("TwoNN", "twonn"), ("Lev.-Bickel k=10", "levina_bickel_k10"),
            ("Lev.-Bickel k=20", "levina_bickel_k20"), ("local PCA", "local_pca_k50_e90"),
            ("decoder Jacobian", "jac")]
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    for i, (label, key) in enumerate(rows):
        yi = len(rows) - 1 - i
        for k, ds in enumerate(DS):
            y = yi + (0.14 if k == 0 else -0.14)
            if key == "bend":
                b = jload("poster_bend", f"{ds}.json")
                ax.plot(b["ci90"], [y, y], color=C[ds], lw=7, solid_capstyle="round")
                v = b["bend"]
            elif key == "oracle":
                o = oracle[ds]
                ws = [w for w, p in o.items() if p >= 0.05]
                ax.plot([min(ws), max(ws)], [y, y], color=C[ds], lw=2, ls=(0, (2, 2)))
                if ds == "mnist":
                    ax.text(max(ws) * 1.08, y, "random",
                            color=INK2, fontsize=12, va="center")
                    continue
                v = max(o, key=o.get)
                ax.text(max(ws) * 1.08, y, f"{v} ({100 * o[v]:.0f}%)",
                        color=INK2, fontsize=12, va="center")
            elif key == "jac":
                v = jload("poster_jacobian", f"{ds}.json")["plateau"]["energy99"]
            else:
                v = jload("poster_id", f"{ds}.json")["estimates"][key]
            ax.scatter([v], [y], s=90, color=C[ds], edgecolor="white", lw=1.5, zorder=3,
                       label=NAME[ds] if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    log2_axis(ax, [4, 8, 16, 32, 64])
    ax.set_xlim(7, 100)
    ax.set_xlabel("width estimate")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("All width estimates (exploratory)", loc="left",
                 color=INK, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig5_exploratory")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    raw = json.loads((OUT / "fig3_oracle_values.json").read_text())
    fig5({ds: {int(k): v for k, v in o.items()} for ds, o in raw.items()})
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
    print(json.loads((OUT / "fig3_oracle_values.json").read_text()))
