"""Manuscript figures (static, journal). Fig1 predicted vs observed; Fig2 cross-night autocov; Fig3 G vs kappa."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dynpsy.experiments.h1_kappa_min_table import gain
B, O, A = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
OUT = Path(sys.argv[1])

def fig1():
    rows = [("Kuczynski", 0.048, (0.034, 0.069), 0.069, (0.051, 0.088), B),
            ("Rowland", 0.077, (0.055, 0.106), 0.092, (0.071, 0.114), B),
            ("Beck", 0.037, (0.022, 0.066), 0.033, (0.015, 0.053), B),
            ("C1: 2 items", 0.130, None, 0.159, (0.125, 0.199), A),
            ("C2: 3/day", 0.033, None, 0.058, (0.041, 0.076), O)]
    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=300)
    x = np.linspace(0, 0.22, 100)
    ax.fill_between(x, 0.5 * x, 1.5 * x, color=GRID, lw=0, label="Tolerance ±50%")
    ax.plot(x, x, color=INK2, lw=1, ls="--")
    for name, p, pci, o, oci, c in rows:
        ax.errorbar(p, o, yerr=[[o - oci[0]], [oci[1] - o]], xerr=None if pci is None else [[p - pci[0]], [pci[1] - p]],
                    fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.5, capsize=0, mec="white", mew=1.5)
        off = {"Kuczynski": (5, -12, "left"), "Rowland": (5, 5, "left"), "Beck": (6, -12, "left"),
               "C1: 2 items": (6, -3, "left"), "C2: 3/day": (-6, -3, "right")}[name]
        ax.annotate(name, (p, o), xytext=off[:2], textcoords="offset points", ha=off[2], color=INK, fontsize=8)
    ax.set_xlim(0, 0.2); ax.set_ylim(0, 0.22)
    ax.set_xlabel("Predicted gain G (nats/step)"); ax.set_ylabel("Observed gain (nats/step)")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.text(0.003, 0.212, "Blue: frozen predictions · aqua/orange: design counterfactuals", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / "fig1_predicted_vs_observed.png"); fig.savefig(OUT / "fig1_predicted_vs_observed.pdf")

def fig2():
    lag = [1, 2, 3, 4]; within = [166.4, 124.4, 90.2, 69.8]; night = [49.4, 49.1, 48.8, 41.3]
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    ax.plot(lag, within, "-o", color=B, lw=2, ms=6, mec="white", mew=1.5)
    ax.plot(lag, night, "-o", color=O, lw=2, ms=6, mec="white", mew=1.5)
    ax.annotate("Pairs within a day", (3, 90.2), xytext=(10, 8), textcoords="offset points", ha="left", color=INK, fontsize=8)
    ax.annotate("Pairs spanning a night", (4, 41.3), xytext=(-6, -14), textcoords="offset points", ha="right", color=INK, fontsize=8)
    ax.set_xticks(lag); ax.set_xlabel("Lag (beeps)"); ax.set_ylabel("Autocovariance (0–100 scale²)")
    ax.set_ylim(0, 180); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig2_rowland_autocov.png"); fig.savefig(OUT / "fig2_rowland_autocov.pdf")

def fig3():
    k = np.linspace(0.02, 0.95, 40)
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    for a, c in [(0.3, O), (0.5, A), (0.7, B)]:
        g = [gain(a, kk, 1, 0.2, n=3000) for kk in k]
        ax.plot(k, g, color=c, lw=2)
        ax.annotate(f"a = {a}", (k[-1], g[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.axhline(0.01, color=INK2, lw=0.8, ls="--"); ax.text(0.03, 0.012, "G = 0.01", fontsize=7, color=INK2)
    ax.set_xlabel("Within-person reliability κ"); ax.set_ylabel("Expected gain G (nats/step)"); ax.set_title("h = 1, missingness m = 0.2", fontsize=8, color=INK2, loc="left")
    ax.set_xlim(0, 1.08); ax.set_ylim(0, None); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "fig3_gain_vs_kappa.png"); fig.savefig(OUT / "fig3_gain_vs_kappa.pdf")

fig1(); fig2(); fig3()
