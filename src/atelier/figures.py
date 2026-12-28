"""Catalogue figures for ATELIER: the forgetting curve, the recovery night,
the triptych, and the scorecard.

All figures are drawn on paper tones, like plates in an exhibition catalogue.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = "#f5f0e6"
INK = "#1f1c18"
MUTED = "#7a7368"
GRID = "#d8d0c0"
PERIOD_COLORS = ["#6b7280", "#d95d39", "#d9a53a", "#4f9d69", "#3a7ca5", "#8f5bd6"]
STAGE_LABELS = ["Academy", "+Mannerism", "+Counter-\nMannerism", "+Close-Up", "+Mosaic", "+Negative"]


def _style(ax):
    ax.set_facecolor(PAPER)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8, ls="-", alpha=0.9)
    ax.set_axisbelow(True)


def _new_fig(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(PAPER)
    return fig, axes


def fig_forgetting(out: Path, periods, naive_hist, atelier_hist):
    fig, axes = _new_fig(1, 2, figsize=(13.2, 5.6), sharey=True)
    panels = [
        (axes[0], naive_hist, "NAIVE", "one shared hand, no archive — it simply forgets"),
        (axes[1], atelier_hist, "ATELIER", "the archive keeps every plate; a Salon follows each room"),
    ]
    for ax, hist, title, sub in panels:
        _style(ax)
        xs = np.arange(len(hist))
        for p in range(6):
            ys = [h[p] for h in hist]
            ax.plot(xs, ys, marker="o", ms=4.5, lw=2.0, color=PERIOD_COLORS[p],
                    label=periods[p]["name"], zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(STAGE_LABELS[:len(hist)], fontsize=8, rotation=18, ha="right")
        ax.set_title(f"{title}", loc="left", fontsize=17, fontweight="bold", color=INK, pad=18)
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)
        ax.set_xlabel("after each room closes", fontsize=9, color=MUTED)
    axes[0].set_ylabel("closed-book rendering MSE  (log scale)", fontsize=10, color=INK)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="lower left", fontsize=8, ncol=2, frameon=False,
                   bbox_to_anchor=(0.0, 0.02))
    fig.suptitle("The five rooms: what the hand draws from memory alone",
                 x=0.012, ha="left", fontsize=12, color=MUTED, style="italic", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out / "fig_forgetting.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_recovery(out: Path, periods, recovery):
    old = [0, 1, 2, 3, 4]
    fig, axes = _new_fig(1, 2, figsize=(13.2, 5.4))

    # (a) mean old-room error: Period Eye vs random revisit
    ax = axes[0]
    _style(ax)
    xs = np.arange(len(recovery["period_eye"]))
    eye_mean = [float(np.mean([h[p] for p in old])) for h in recovery["period_eye"]]
    rnd_mean = [float(np.mean([h[p] for p in old])) for h in recovery["random"]]
    ax.plot(xs, eye_mean, marker="o", lw=2.4, color=PERIOD_COLORS[1], label="Period Eye (plates that fell furthest)")
    ax.plot(xs, rnd_mean, marker="s", lw=2.0, ls="--", color=MUTED, label="Random revisit (same budget)")
    ax.set_yscale("log")
    ax.set_xlabel("Salon passes", fontsize=9, color=MUTED)
    ax.set_ylabel("mean closed-book MSE, rooms 0–4", fontsize=9.5, color=INK)
    ax.set_title("(a) The night's work", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    # (b) every room recovers under the Period Eye
    ax = axes[1]
    _style(ax)
    for p in range(6):
        ys = [h[p] for h in recovery["period_eye"]]
        ax.plot(xs, ys, marker="o", ms=4, lw=2.0, color=PERIOD_COLORS[p], label=periods[p]["name"])
    ax.set_yscale("log")
    ax.set_xlabel("Salon passes", fontsize=9, color=MUTED)
    ax.set_ylabel("closed-book MSE", fontsize=9.5, color=INK)
    ax.set_title("(b) Room by room", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2)

    fig.suptitle("One night of Salon, starting from the fully forgotten state",
                 x=0.012, ha="left", fontsize=15, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out / "fig_recovery.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_triptych(out: Path, periods, triptych):
    rows, cols = 6, 4
    fig, axes = _new_fig(rows, cols, figsize=(8.8, 11.6))
    col_titles = ["The plate", "As learned", "After five rooms", "After Salon"]
    for p in range(rows):
        imgs = [triptych["plate"][p], triptych["as_learned"][p],
                triptych["forgotten"][p], triptych["restored"][p]]
        for c in range(cols):
            ax = axes[p, c]
            ax.imshow(imgs[c], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(GRID)
                spine.set_linewidth(1.0)
            if p == 0:
                ax.set_title(col_titles[c], fontsize=10.5, pad=10, color=INK, fontweight="bold")
        axes[p, 0].text(-0.09, 0.5, periods[p]["name"],
                        transform=axes[p, 0].transAxes, ha="right", va="center",
                        fontsize=9.5, color=INK, fontweight="bold")
        axes[p, 0].text(-0.09, 0.28, periods[p]["note"],
                        transform=axes[p, 0].transAxes, ha="right", va="center",
                        fontsize=7.5, color=MUTED)
    fig.suptitle("One sneaker, six conventions — remembered, forgotten, restored",
                 x=0.5, ha="center", fontsize=14, fontweight="bold", color=INK, y=0.995)
    fig.subplots_adjust(left=0.225, right=0.985, top=0.935, bottom=0.01, wspace=0.08, hspace=0.12)
    fig.savefig(out / "fig_triptych.png", dpi=150, facecolor=PAPER)
    plt.close(fig)


def fig_scorecard(out: Path, summary: dict):
    labels = ["When learned\n(the floor)", "Naive\n(after five rooms)", "Atelier\n(stream + Salons)", "Recovery\n(one more night)"]
    keys = ["when_learned_mean_old", "naive_final_mean_old", "atelier_stream_mean_old", "recovery_period_eye_final_old"]
    values = [summary[k] for k in keys]
    colors = [PERIOD_COLORS[3], PERIOD_COLORS[1], PERIOD_COLORS[4], PERIOD_COLORS[5]]

    fig, ax = _new_fig(figsize=(9.6, 4.6))
    _style(ax)
    bars = ax.bar(range(4), values, color=colors, width=0.62, zorder=3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:.4f}",
                ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_ylabel("closed-book MSE, old rooms 0–4", fontsize=9.5, color=INK)
    ax.set_title("The report card: forgetting is a maintenance cost, not a loss",
                 loc="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_scorecard.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def make_all(out_dir: Path, periods, naive_hist, atelier_hist, recovery, triptych, summary):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_forgetting(out_dir, periods, naive_hist, atelier_hist)
    fig_recovery(out_dir, periods, recovery)
    fig_triptych(out_dir, periods, triptych)
    fig_scorecard(out_dir, summary)
