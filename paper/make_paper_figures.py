"""Column-width figures for the paper, drawn from ../results/*.csv."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "figures")
MODELS = ["MLP", "SmallCNN", "MediumCNN", "ResNet18"]
STYLE = {m: dict(color=c, marker=k, linestyle=l) for m, c, k, l in zip(
    MODELS, ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"], "osD^", ["-", "--", "-.", ":"])}
W = 3.45  # IEEE column width, inches

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "lines.linewidth": 1.4,
                     "lines.markersize": 4.5, "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 300})

raw = pd.read_csv(os.path.join(RES, "raw_results.csv"))
inf = pd.read_csv(os.path.join(RES, "inference_scaling.csv"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def legend_top(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=4, frameon=False, handlelength=2.2, columnspacing=1.0)


def line(ax, df, m, xcol, ycol, x=None):
    g = df[df.model == m].groupby(xcol)[ycol].agg(["mean", "std"])
    ax.errorbar(g.index if x is None else x, g["mean"], yerr=g["std"], capsize=2, label=m, **STYLE[m])


# Fig. 1: scaling with training-set size
fig, axes = plt.subplots(2, 2, figsize=(W, 3.0), sharex=True, layout="constrained")
for ax, (col, title, log) in zip(axes.flat, [
        ("train_time_s", "(a) Training time (s)", True), ("train_energy_j", "(b) Training energy (J)", True),
        ("peak_gpu_mem_train_mb", "(c) Training GPU memory (MB)", True), ("accuracy", "(d) Test accuracy", False)]):
    for m in MODELS:
        line(ax, raw, m, "n_train", col)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title)
    ax.set_xticks([12500, 25000, 50000], ["12.5k", "25k", "50k"])
for ax in axes[1]:
    ax.set_xlabel("Training images $n$")
legend_top(fig, axes[0, 0])
save(fig, "fig1_scaling.png")

# Fig. 2: theory vs measurement
fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), layout="constrained")
for m in MODELS:
    s = raw[raw.model == m]
    n = sorted(s.n_train.unique())
    w = [3 * s.epochs.iloc[0] * k * s.macs_per_image.iloc[0] for k in n]
    line(axes[0], raw, m, "n_train", "train_time_s", x=w)
    line(axes[1], inf, m, "n_test", "infer_time_s")
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_title("(a) Training time (s)")
axes[0].set_xlabel("Theoretical work $3EnM$ (MACs)")
axes[1].set_yscale("log")
axes[1].set_title("(b) Inference time per pass (s)")
axes[1].set_xticks([2500, 5000, 10000], ["2.5k", "5k", "10k"])
axes[1].set_xlabel("Test images $n_t$")
legend_top(fig, axes[0])
save(fig, "fig2_theory.png")

# Fig. 3: performance-cost trade-off at n = 50,000
full = raw[raw.data_fraction == 1.0]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True, layout="constrained")
for ax, (col, label) in zip(axes, [("train_energy_j", "Training energy (J)"),
                                   ("infer_latency_ms_per_img", "Inference latency (ms/image)")]):
    for m in MODELS:
        s = full[full.model == m]
        ax.errorbar(s[col].mean(), s.accuracy.mean(), xerr=s[col].std(), yerr=s.accuracy.std(),
                    capsize=2, label=m, **{**STYLE[m], "linestyle": "none"})
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(label)
axes[0].set_ylabel("Test accuracy")
legend_top(fig, axes[0])
save(fig, "fig3_tradeoff.png")
print("figures written to", OUT)
