"""Figures from results/crossover.json and results/ratio.json.

usage: python plot.py
output: figures/molecules.pdf, figures/molecules_supplement.pdf
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import ScaledTranslation

MOLECULES = [("LiH", "#2a78d6", "o"), ("H6", "#eb6834", "s"), ("H2O", "#1baf7a", "^"),
             ("BeH2", "#eda100", "D"), ("NH3", "#e87ba4", "v"), ("CH4", "#008300", "P")]
RULES = ["det", "prod", "sym"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def formula(name):
    return re.sub(r"(\d+)", r"$_{\1}$", name)


def crossover_figure(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.4), sharey=True)
    for i, (ax, rule) in enumerate(zip(axes, RULES)):
        bounds_at = {}
        for name, color, marker in MOLECULES:
            rows = sorted((e for e in results.values() if e["molecule"] == name), key=lambda e: e["F"])
            if not rows:
                continue
            F = np.array([e["F"] for e in rows])
            p_star = np.array([e["rules"][rule]["p_star"] for e in rows], float)
            low, high = np.array([e["rules"][rule]["ci95"] for e in rows]).T
            bound = np.array([e["rules"][rule]["lower_bound"] for e in rows])
            ax.errorbar(F[~bound], p_star[~bound], yerr=[p_star[~bound] - low[~bound], high[~bound] - p_star[~bound]],
                        color=color, marker=marker, ms=4, lw=1, capsize=2, label=formula(name))
            dark = tuple(0.55 * np.array(matplotlib.colors.to_rgb(color)))
            for k in np.flatnonzero(bound):
                previous = bounds_at.setdefault(F[k], [])
                offset = sum(abs(np.log(v / p_star[k])) < 0.15 for v in previous)
                previous.append(p_star[k])
                transform = ax.transData + ScaledTranslation(5.0 * offset / 72, 0, fig.dpi_scale_trans)
                ax.plot(F[k], p_star[k], marker=marker, ms=4.5, mfc="white", mec=dark, mew=1.2, transform=transform,
                        zorder=10, clip_on=False)
                ax.annotate("", xy=(F[k], p_star[k] * 1.7), xytext=(F[k], p_star[k] * 1.12), xycoords=transform,
                            textcoords=transform, annotation_clip=False, zorder=10,
                            arrowprops=dict(arrowstyle="-|>", color=dark, lw=1.4, mutation_scale=9, shrinkA=0, shrinkB=0))
        ax.set_yscale("log")
        ax.set_ylim(top=500)
        ax.set_xlabel("$F$")
        ax.text(-0.14, 1.04, "abc"[i], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    axes[0].set_ylabel(r"$p^*(F)$")
    axes[-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def ratio_figure(results, path):
    names = [name for name, _, _ in MOLECULES if any(e["molecule"] == name for e in results.values())]
    Fs = sorted({e["F"] for e in results.values()})
    colormap = LinearSegmentedColormap.from_list("plasma_cut", plt.get_cmap("plasma")(np.linspace(0.0, 0.82, 256)))
    rank = {F: i / max(len(Fs) - 1, 1) for i, F in enumerate(Fs)}
    plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(6.8, 9.0))
    outer = fig.add_gridspec(3, 1, left=0.085, right=0.87, top=0.965, bottom=0.04, hspace=0.3)
    for block, rule in enumerate(RULES):
        grid = outer[block].subgridspec(2, 3, hspace=0.55, wspace=0.32)
        box = outer[block].get_position(fig)
        fig.text(0.012, (box.y0 + box.y1) / 2, "$R(p)$", rotation=90, va="center", ha="left", fontsize=8)
        for index, name in enumerate(names):
            ax = fig.add_subplot(grid[index // 3, index % 3])
            for F in Fs:
                entry = results.get(f"{name}|F={F}")
                if entry is not None:
                    ax.plot(entry["p"], entry["rules"][rule]["ratio"], color=colormap(1 - rank[F]), lw=0.8)
            ax.axhline(1, color="0.4", ls=":", lw=0.7)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(formula(name), fontsize=7, pad=2)
            if index // 3 == 1:
                ax.set_xlabel("$p$", labelpad=1)
            if index == 0:
                ax.text(-0.32, 1.12, "abc"[block], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    mappable = plt.cm.ScalarMappable(cmap=colormap, norm=Normalize(0, 1))
    colorbar = fig.colorbar(mappable, cax=fig.add_axes([0.9, 0.38, 0.014, 0.24]))
    colorbar.set_ticks([1 - rank[F] for F in Fs])
    colorbar.set_ticklabels([f"{F:g}" for F in Fs])
    colorbar.ax.tick_params(labelsize=6)
    colorbar.ax.invert_yaxis()
    colorbar.set_label("$F$")
    fig.savefig(path)
    plt.close(fig)


os.makedirs("figures", exist_ok=True)
crossover_figure(json.load(open("results/crossover.json")), "figures/molecules.pdf")
ratio_figure(json.load(open("results/ratio.json")), "figures/molecules_supplement.pdf")
