"""Figures for the README (static PNGs). Run after aggregate.py.

usage: python scripts/make_figures.py <best_run_name>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thermal_pinn.evaluate import make_test_set, predict_fields
from thermal_pinn.fdm import FDSolver
from thermal_pinn.models import build_model

# Palette: validated reference palette (blue / orange categorical; one-hue sequential ramps)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SEQ_ORANGE = LinearSegmentedColormap.from_list("orange", ["#fdf5f0", "#fcd3bb", "#f8a170", "#f47230", "#c4521b", "#7f330e"])
FIG = ROOT / "results/figures"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_model(name):
    cfg = json.load(open(ROOT / f"results/runs/{name}.json"))["config"]
    m = build_model(cfg)
    m.load_state_dict(torch.load(ROOT / f"results/checkpoints/{name}.pt"))
    return m.eval()


def fig_solver_convergence():
    ns, errs = [8, 16, 32, 64, 128], []
    for n in ns:
        s = FDSolver(n)
        X, Y = s.grid.mesh()
        ex = np.sin(0.5 * np.pi * X) * np.cos(np.pi * Y)
        errs.append(np.abs(s.solve_rhs(10.0, (1.25 * np.pi**2 + 10.0) * ex) - ex).max())
    h = 1 / np.array(ns)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.loglog(h, errs, "o-", color=BLUE, lw=2, ms=8, label="FD solver")
    ax.loglog(h, errs[0] * (h / h[0]) ** 2, "--", color=TEXT2, lw=1, label="slope 2")
    ax.set_xlabel("grid spacing h"); ax.set_ylabel("max error")
    ax.set_title("Reference solver: 2nd-order convergence")
    ax.legend(frameon=False)
    fig.savefig(FIG / "solver_convergence.png"); plt.close(fig)
    return [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]


def fig_ablation(summary):
    names = list(summary)[::-1]
    med = [100 * summary[n]["in_distribution.rel_l2.median"]["mean"] for n in names]
    lo = [100 * summary[n]["in_distribution.rel_l2.median"]["min"] for n in names]
    hi = [100 * summary[n]["in_distribution.rel_l2.median"]["max"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(names))
    ax.barh(y, med, height=0.6, color=BLUE)
    for i in range(len(names)):
        if hi[i] - lo[i] > 1e-9:
            ax.plot([lo[i], hi[i]], [y[i], y[i]], color=TEXT, lw=1.2)
        ax.text(max(med[i], hi[i]) * 1.08, y[i], f"{med[i]:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, [summary[n]["label"] for n in names])
    ax.set_xscale("log"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("median field error on held-out test designs (log scale; line = seed range)")
    ax.set_title("Ablation: what each change does")
    fig.savefig(FIG / "ablation.png"); plt.close(fig)


def fig_fields(best):
    m = load_model(best)
    ts = make_test_set("in_distribution")
    p = ts["params"]
    idx = [int(np.argmin(p[:, 0])), int(np.argmin(np.abs(np.log10(p[:, 0]) - 1))), int(np.argmax(p[:, 0]))]
    pred, _ = predict_fields(m, p[idx])
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.4))
    for r, (i, pr) in enumerate(zip(idx, pred)):
        ref = ts["fields"][i]
        vmax = ref.max()
        err = np.abs(pr - ref)
        for c, (img, cmap, vm, title) in enumerate([(ref, SEQ_BLUE, vmax, "solver (truth)"), (pr, SEQ_BLUE, vmax, "surrogate"),
                                                    (err, SEQ_ORANGE, err.max(), "|error|")]):
            ax = axes[r, c]
            im = ax.imshow(img.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0, vmax=vm)
            ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"m²={p[i,0]:.1f}, chip ({p[i,1]:.2f},{p[i,2]:.2f})", fontsize=9)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
    fig.suptitle("Temperature fields, cold edge on the left (held-out designs)", fontweight="bold")
    fig.savefig(FIG / "fields.png"); plt.close(fig)


def fig_error_vs_m2(a, b, la, lb):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for name, color, label in [(a, BLUE, la), (b, ORANGE, lb)]:
        r = json.load(open(ROOT / f"results/runs/{name}.json"))["test"]["in_distribution"]
        m2 = np.array(r["params"])[:, 0]
        ax.scatter(m2, 100 * np.array(r["per_case"]["peak_err"]), s=36, color=color, edgecolor="white", lw=1.5, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("fin parameter m² (convection strength)"); ax.set_ylabel("peak-temperature error (%)")
    ax.set_title("Where the error lives: weak convection")
    ax.legend(frameon=False)
    fig.savefig(FIG / "error_vs_m2.png"); plt.close(fig)


def fig_balancing(good, bad):
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for name, color, label in [(good, BLUE, "grad-norm ratio (2023)"), (bad, ORANGE, "max/mean ratio (2021)")]:
        h = json.load(open(ROOT / f"results/runs/{name}.json"))["history"]
        ax.plot(h["step"], h["lam_neumann"], color=color, lw=2, label=label)
    ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("Neumann loss weight λ")
    ax.set_title("Loss-balancing weight during training")
    ax.legend(frameon=False)
    fig.savefig(FIG / "balancing_weights.png"); plt.close(fig)


if __name__ == "__main__":
    best = sys.argv[1]
    FIG.mkdir(parents=True, exist_ok=True)
    summary = json.load(open(ROOT / "results/summary.json"))
    print("solver orders", fig_solver_convergence())
    fig_ablation(summary)
    fig_fields(best)
    fig_error_vs_m2("C_balanced_s0", best, "PINN only (C)", f"best ({best.split('_s')[0]})")
    fig_balancing("C_balanced_s0", "D_maxmean_bal_s0")
    print("figures written")
