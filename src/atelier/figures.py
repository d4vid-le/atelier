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


def fig_validation(out_dir: Path, agg_result: dict):
    """Step-1 validation figure: stream arms with error bars and recovery bands."""
    agg = agg_result["aggregates"]
    labels = {
        "joint_oracle": "Joint oracle\n(upper bound)",
        "atelier": "Atelier\narchive + Salon",
        "replay_full_random": "Full archive +\nrandom re-study",
        "replay_reservoir": "Reservoir replay\n(2k plates, matched)",
        "ewc": "EWC\n(Fisher + anchors)",
        "naive": "Naive\nsequential",
    }
    colors = {
        "joint_oracle": PERIOD_COLORS[5],
        "atelier": PERIOD_COLORS[4],
        "replay_full_random": PERIOD_COLORS[3],
        "replay_reservoir": PERIOD_COLORS[0],
        "ewc": PERIOD_COLORS[2],
        "naive": PERIOD_COLORS[1],
    }
    arms = [a for a in ["joint_oracle", "atelier", "replay_full_random",
                        "replay_reservoir", "ewc", "naive"] if a in agg]

    fig, axes = _new_fig(1, 2, figsize=(14.0, 5.9),
                         gridspec_kw={"width_ratios": [1.16, 1.0]})
    ax = axes[0]
    _style(ax)
    ys = np.arange(len(arms))[::-1]
    means = [agg[a]["old"]["mean"] for a in arms]
    stds = [agg[a]["old"]["std"] for a in arms]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in arms], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + 0.0009, y, f"{m:.4f} ± {s:.4f}", va="center", ha="left",
                fontsize=8.8, color=INK, family="monospace")
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[a] for a in arms], fontsize=9.3, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    if "when_learned" in agg:
        floor = agg["when_learned"]["old"]["mean"]
        ax.axvline(floor, color=PERIOD_COLORS[3], ls=":", lw=1.7, zorder=2)
        ax.text(floor + 0.0004, ys.max() + 0.42, f"when learned  {floor:.4f}",
                color=PERIOD_COLORS[3], fontsize=8.6, va="bottom")
    xmax = max(m + s for m, s in zip(means, stds)) * 1.46
    ax.set_xlim(0, xmax)
    ax.set_xlabel("closed-book MSE on old rooms 0–4  (lower is better)",
                  fontsize=9.5, color=INK)
    ax.set_title("(a) The stream arms", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=16)

    ax = axes[1]
    _style(ax)
    curves = agg_result.get("curves", {})
    if "period_eye" in curves:
        xs = np.arange(len(curves["period_eye"]))
        m = np.array([c["mean"] for c in curves["period_eye"]])
        s = np.array([c["std"] for c in curves["period_eye"]])
        ax.plot(xs, m, marker="o", ms=4.5, lw=2.2, color=PERIOD_COLORS[1],
                label="Period Eye (fell furthest)", zorder=3)
        ax.fill_between(xs, m - s, m + s, color=PERIOD_COLORS[1], alpha=0.16, lw=0)
    if "random" in curves:
        xs = np.arange(len(curves["random"]))
        m = np.array([c["mean"] for c in curves["random"]])
        s = np.array([c["std"] for c in curves["random"]])
        ax.plot(xs, m, marker="s", ms=4.5, ls="--", lw=2.0, color=PERIOD_COLORS[0],
                label="Random revisit", zorder=3)
        ax.fill_between(xs, m - s, m + s, color=PERIOD_COLORS[0], alpha=0.14, lw=0)
    if "when_learned" in agg:
        ax.axhline(agg["when_learned"]["old"]["mean"], color=PERIOD_COLORS[3],
                   ls=":", lw=1.6, label="when learned (floor)", zorder=2)
    ax.set_xlabel("Salon passes from the fully forgotten state",
                  fontsize=9.5, color=INK)
    ax.set_ylabel("old-room closed-book MSE", fontsize=9.5, color=INK)
    ax.set_title("(b) Recovery night, mean ± std over seeds", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=16)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    n = len(agg_result["config"]["seeds"])
    fig.suptitle(f"Step-1 validation — {n} seeds, mean ± std",
                 x=0.012, ha="left", fontsize=15, fontweight="bold",
                 color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_validation.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_curator(out_dir: Path, agg_result: dict):
    """Stage-2 figure: curated replay pool sizes vs closed-book error."""
    agg = agg_result["aggregates"]
    order = [a for a in ["archive_30k", "curator_kmeans_600", "curator_kcenter_1200",
                         "curator_kcenter_600", "curator_kcenter_300",
                         "reservoir_2000", "reservoir_600", "reservoir_300", "naive"]
             if a in agg]
    palette = {"naive": PERIOD_COLORS[1], "reservoir": PERIOD_COLORS[0],
               "kcenter": PERIOD_COLORS[4], "kmeans": PERIOD_COLORS[5],
               "all": PERIOD_COLORS[3]}
    from matplotlib.patches import Patch

    fig, ax = _new_fig(figsize=(11.6, 6.4))
    _style(ax)
    ys = np.arange(len(order))[::-1]
    means = [agg[a]["old"]["mean"] for a in order]
    stds = [agg[a]["old"]["std"] for a in order]
    colors = [palette[agg[a]["family"]] for a in order]
    ax.barh(ys, means, xerr=stds, color=colors, height=0.66, capsize=3,
            error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    labels = []
    for a in order:
        if agg[a]["family"] == "naive":
            labels.append("Naive sequential\n(no replay)")
        else:
            labels.append(f"{agg[a]['label']}\n{agg[a]['memory_mb']:.2f} MB of plates")
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + 0.0008, y, f"{m:.4f} ± {s:.4f}", va="center", ha="left",
                fontsize=9.2, color=INK, family="monospace")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.2, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    if "when_learned" in agg:
        floor = agg["when_learned"]["old"]["mean"]
        ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.65, zorder=2)
        ax.text(floor + 0.0003, ys.max() + 0.42, f"when learned  {floor:.4f}",
                color=INK, fontsize=8.6, va="bottom", alpha=0.8)
    ax.set_xlim(0, max(m + s for m, s in zip(means, stds)) * 1.42)
    ax.set_xlabel("closed-book MSE on old rooms 0–4  (lower is better)",
                  fontsize=9.8, color=INK)
    n = len(agg_result["config"]["seeds"])
    ax.set_title(f"Step 2a — the Curator: what gets replayed?  ({n} seeds, mean ± std)",
                 loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=14)
    handles = [
        Patch(color=palette["reservoir"], label="Reservoir replay (random pool)"),
        Patch(color=palette["kcenter"], label="Curator k-center (coverage of extremes)"),
        Patch(color=palette["kmeans"], label="Curator k-means (prototypes)"),
        Patch(color=palette["all"], label="Full archive, uniform"),
        Patch(color=palette["naive"], label="Naive"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_curator.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_protocol(out_dir: Path, agg_result: dict):
    """Step-2a figure: open-book vs closed-book on archived probes and partial cues."""
    mse = agg_result["mse"]
    recall = agg_result["recall"]

    fig, axes = _new_fig(1, 2, figsize=(13.8, 5.7),
                         gridspec_kw={"width_ratios": [1.16, 1.0]})

    # ---- (a) old-room probe MSE: closed-book drift vs open-book exact ------
    ax = axes[0]
    _style(ax)
    order = ["open_exact", "closed_recovered", "closed_naive",
             "closed_cue_half_recovered", "closed_cue_half_naive"]
    labels = {
        "open_exact": "Open-book · exact plate\n(retrieve from archive)",
        "closed_recovered": "Closed-book · after Salon\n(Hand alone)",
        "closed_naive": "Closed-book · naive\n(Hand alone, after 5 rooms)",
        "closed_cue_half_recovered": "Closed-book completion\nhalf-plate cue, after Salon",
        "closed_cue_half_naive": "Closed-book completion\nhalf-plate cue, naive",
    }
    colors = {"open_exact": "#2a9d8f", "closed_recovered": PERIOD_COLORS[4],
              "closed_naive": PERIOD_COLORS[1], "closed_cue_half_recovered": PERIOD_COLORS[3],
              "closed_cue_half_naive": PERIOD_COLORS[2]}
    vals, errs = [], []
    for o in order:
        if o == "open_exact":
            vals.append(recall["open_exact"]["mse"]["mean"])
            errs.append(recall["open_exact"]["mse"]["std"])
        else:
            vals.append(mse[o]["old"]["mean"])
            errs.append(mse[o]["old"]["std"])
    ys = np.arange(len(order))[::-1]
    ax.barh(ys, vals, xerr=errs, color=[colors[o] for o in order], height=0.6,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    for y, v, s in zip(ys, vals, errs):
        label = f"{v:.4f}" if s == 0 else f"{v:.4f} ± {s:.4f}"
        if v == 0:
            label = "0.0000  ·  top-1 100%"
        ax.text(v + s + 0.0025, y, label, va="center", ha="left",
                fontsize=8.8, color=INK, family="monospace")
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[o] for o in order], fontsize=8.5, color=INK)
    ax.set_xlim(0, max(v + s for v, s in zip(vals, errs)) * 1.46)
    ax.set_xlabel("MSE on 600 archived probes, old rooms 0–4  (lower is better)",
                  fontsize=9.1, color=INK)
    ax.set_title("(a) Remembering an archived plate", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    # ---- (b) open-book recall from partial cues ----------------------------
    ax = axes[1]
    _style(ax)
    rorder = ["open_exact", "cue_hole8", "cue_hole16", "cue_half"]
    rlabels = ["Full plate\n(content address)", "Centre hole 8×8\n(8% missing)",
               "Centre hole 16×16\n(33% missing)", "Lower half missing\n(50% missing)"]
    accs = [recall[o]["top1"]["mean"] * 100 for o in rorder]
    accs_s = [recall[o]["top1"]["std"] * 100 for o in rorder]
    rcolors = ["#2a9d8f", PERIOD_COLORS[4], PERIOD_COLORS[2], PERIOD_COLORS[5]]
    xs = np.arange(len(rorder))
    ax.bar(xs, accs, yerr=accs_s, color=rcolors, width=0.6, capsize=3,
           error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    for x, a in zip(xs, accs):
        ax.text(x, a + 4, f"{a:.0f}%", ha="center", va="bottom", fontsize=9.6,
                color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(rlabels, fontsize=8.3, color=INK)
    ax.set_ylim(0, 116)
    ax.set_ylabel("top-1 self-recall from the cue  (%)", fontsize=9.2, color=INK)
    ax.set_title("(b) Open-book recall from a partial cue", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n = len(agg_result["config"]["seeds"])
    fig.suptitle(f"Step 2b — protocol check: open-book memory is exact; partial cues are where v0 fails  "
                 f"({n} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.3,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_protocol.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_horizon(out_dir: Path, agg: dict):
    """Step-2b figure: Long Exhibition retention and recovery by horizon."""
    hist = agg["histories"]
    oracle = agg["oracle_old_curve"]
    rec = agg["recovery"]
    res_key = next(k for k in hist if k.startswith("reservoir_"))
    xs = np.arange(1, len(oracle) + 1)

    fig, axes = _new_fig(1, 2, figsize=(13.8, 5.6))

    # ---- (a) retention as the exhibition lengthens -------------------------
    ax = axes[0]
    _style(ax)
    series = [
        (res_key, PERIOD_COLORS[4], "Reservoir replay · 2,000 (interleaved)", "-"),
        (oracle, PERIOD_COLORS[3], "Joint oracle (all 15 at once)", "--"),
        ("naive", PERIOD_COLORS[1], "Naive sequential", "-"),
    ]
    for key, color, label, ls in series:
        src = oracle if key is oracle else hist[key]
        m = np.array([src[str(p)]["mean"] for p in xs])
        s = np.array([src[str(p)]["std"] for p in xs])
        ax.plot(xs, m, marker="o", ms=3.6, lw=2.0, ls=ls, color=color, label=label, zorder=3)
        ax.fill_between(xs, np.maximum(m - s, 1e-4), m + s, color=color, alpha=0.14, lw=0)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xlabel("rooms learned (14-room stream, no resets)", fontsize=9.3, color=INK)
    ax.set_ylabel("closed-book MSE on all previous rooms  (log)", fontsize=9.3, color=INK)
    ax.set_title("(a) Retention over the Long Exhibition", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    # ---- (b) recovery gap closed by horizon --------------------------------
    ax = axes[1]
    _style(ax)
    colors = [PERIOD_COLORS[5], PERIOD_COLORS[2], PERIOD_COLORS[1]]
    for i, (H, d) in enumerate(rec.items()):
        gaps = d["gap_closed"]
        passes = np.arange(len(gaps))
        m = np.array([s["mean"] for s in gaps])
        s = np.array([s["std"] for s in gaps])
        ax.plot(passes, m, marker="o", ms=4, lw=2.1, color=colors[i % len(colors)],
                label=f"forgotten after {H} rooms", zorder=3)
        ax.fill_between(passes, m - s, m + s, color=colors[i % len(colors)], alpha=0.14, lw=0)
    ax.axhline(1.0, color=MUTED, ls=":", lw=1.2)
    ax.set_ylim(-0.03, 1.07)
    ax.set_xlabel("Salon passes (300 archived plates per room per pass)", fontsize=9.3, color=INK)
    ax.set_ylabel("fraction of the forgetting gap closed", fontsize=9.3, color=INK)
    ax.set_title("(b) Recovery from the forgotten state, by horizon", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    n = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 2c — horizon scaling: {len(oracle)} rooms in the Long Exhibition  "
                 f"({n} seeds, mean ± std)", x=0.012, ha="left", fontsize=15,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_horizon.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_assoc(out_dir: Path, agg: dict):
    """Step-3 figure: the Associative Hand on partial cues."""
    methods = agg["methods"]
    cues = agg["config"]["cues"]
    order = ["raw", "linear_w", "kernel_w", "mlp"]
    labels = {
        "raw": "v0 · cue latent as-is",
        "linear_w": "Linear W · fast weights (97×96)",
        "kernel_w": "Kernel W · fast weights (609×96)",
        "mlp": "Completion MLP · learned Hand",
    }
    colors = {"raw": "#8a836f", "linear_w": PERIOD_COLORS[2],
              "kernel_w": PERIOD_COLORS[4], "mlp": PERIOD_COLORS[3]}
    cue_labels = {"hole8": "centre hole 8×8\n(8% missing)",
                  "hole16": "centre hole 16×16\n(33% missing)",
                  "half": "lower half missing\n(50% missing)"}

    fig, axes = _new_fig(1, 2, figsize=(13.8, 5.7))
    xs = np.arange(len(cues))
    n = len(order)
    w = 0.8 / n

    # ---- (a) top-1 self-recall ---------------------------------------------
    ax = axes[0]
    _style(ax)
    for i, m in enumerate(order):
        vals = [methods[m][c]["top1"]["mean"] * 100 for c in cues]
        errs = [methods[m][c]["top1"]["std"] * 100 for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[m], label=labels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v + 2.2, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=8.0, color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylim(0, 112)
    ax.set_ylabel("top-1 self-recall from the cue  (%)", fontsize=9.3, color=INK)
    ax.set_title("(a) Does the cue find its plate among 30,000?", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.8, frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    # ---- (b) cue-completion MSE --------------------------------------------
    ax = axes[1]
    _style(ax)
    for i, m in enumerate(order):
        vals = [methods[m][c]["mse_direct"]["mean"] for c in cues]
        errs = [methods[m][c]["mse_direct"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[m], label=labels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.16, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.8, color=INK, rotation=0)
    intact = agg["intact_mse"]["mean"]
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(0.42, intact * 0.86, f"intact plate  {intact:.4f}",
            ha="center", va="top", fontsize=8.2, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(min(intact * 0.75,
                    min(methods[m][c]["mse_direct"]["mean"] for m in order for c in cues)) * 0.8,
                max(methods[m][c]["mse_direct"]["mean"] for m in order for c in cues) * 2.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("cue-completion MSE vs full plate  (log)", fontsize=9.3, color=INK)
    ax.set_title("(b) Can the Hand draw the whole plate from the cue?", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 3 — the Associative Hand (v1): completing plates from partial cues  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_assoc.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_readout(out_dir: Path, agg: dict):
    """Step-4 figure: retrieval-aware readout (archived probes) and held-out completion."""
    cues = agg["config"]["cues"]
    archd = agg["archived"]
    held = agg["held_out"]
    cue_labels = {"hole8": "centre hole 8×8\n(8% missing)",
                  "hole16": "centre hole 16×16\n(33% missing)",
                  "half": "lower half missing\n(50% missing)"}

    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))
    xs = np.arange(len(cues))

    # ---- (a) exact recall on archived probes --------------------------------
    ax = axes[0]
    _style(ax)
    methods = ["mlp_nn", "rerank_render_32", "rerank_pixel_32", "masked_pixel_nn"]
    labels = {
        "mlp_nn": "v1 · MLP completion → latent NN",
        "rerank_render_32": "MLP top-32 → Renderer rerank",
        "rerank_pixel_32": "MLP top-32 → archived-pixel rerank",
        "masked_pixel_nn": "Archive · masked pixel NN (no memory)",
    }
    colors = {"mlp_nn": "#8a836f", "rerank_render_32": PERIOD_COLORS[4],
              "rerank_pixel_32": PERIOD_COLORS[5], "masked_pixel_nn": PERIOD_COLORS[3]}
    n = len(methods)
    w = 0.8 / n
    for i, m in enumerate(methods):
        vals = [archd[c][m]["mean"] * 100 for c in cues]
        errs = [archd[c][m]["std"] * 100 for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[m], label=labels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v + 2.2, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7.8, color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylim(0, 116)
    ax.set_ylabel("exact recall of the archived plate  (top-1, %)", fontsize=9.2, color=INK)
    ax.set_title("(a) Archived probes — the readout was the wall", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.4, frameon=False, loc="lower left", ncol=1)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    # ---- (b) held-out completion MSE ----------------------------------------
    ax = axes[1]
    _style(ax)
    hmethods = ["raw", "mlp", "open_near"]
    hlabels = {"raw": "render cue latent (v0)", "mlp": "completion MLP (v1)",
               "open_near": "nearest archived plate (look-up)"}
    hcolors = {"raw": "#8a836f", "mlp": PERIOD_COLORS[3], "open_near": PERIOD_COLORS[1]}
    n = len(hmethods)
    w = 0.8 / n
    for i, m in enumerate(hmethods):
        vals = [held[c][f"{m}_old"]["mean"] for c in cues]
        errs = [held[c][f"{m}_old"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=hcolors[m], label=hlabels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.14, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=INK, rotation=0)
    intact = float(np.mean([held[c]["intact_old"]["mean"] for c in cues]))
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(1.0, intact * 0.82, f"intact plate  {intact:.4f}", ha="center",
            va="top", fontsize=8.2, color=INK)
    allv = [held[c][f"{m}_old"]["mean"] for m in hmethods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(min(allv), intact) * 0.42, max(allv) * 2.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.2, color=INK)
    ax.set_title("(b) Held-out plates (never in the archive)", loc="left",
                 fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 4 — readout & completion: exact when open, general when unseen  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_readout.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_real(out_dir: Path, agg: dict):
    """Step-5 figure: PACS 64x64 real visual cultures - retention and held-out completion."""
    arms = agg["arms"]
    held = agg["held_out"]
    cues = agg["config"]["cues"]
    cue_labels = {"hole16": "centre hole 16×16\n(6% missing)",
                  "hole32": "centre hole 32×32\n(25% missing)",
                  "half": "lower half missing\n(50% missing)"}
    domain_names = {"photo": "photo", "art_painting": "art painting",
                    "cartoon": "cartoon", "sketch": "sketch"}

    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) closed-book retention across real cultures ---------------------
    ax = axes[0]
    _style(ax)
    order = ["joint_oracle", "archive", "reservoir_2000", "recovery_random", "naive"]
    labels = {"joint_oracle": "Joint oracle\n(all 4 cultures at once)",
              "archive": "Archive · all seen (interleaved)",
              "reservoir_2000": "Reservoir · 2,000 (interleaved)",
              "recovery_random": "Recovery from naive\n(6 Salon passes)",
              "naive": "Naive sequential"}
    colors = {"joint_oracle": PERIOD_COLORS[5], "archive": PERIOD_COLORS[4],
              "reservoir_2000": PERIOD_COLORS[0], "recovery_random": PERIOD_COLORS[2],
              "naive": PERIOD_COLORS[1]}
    ys = np.arange(len(order))[::-1]
    means = [arms[a]["old"]["mean"] for a in order]
    stds = [arms[a]["old"]["std"] for a in order]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in order], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + max(means) * 0.02, y, f"{m:.4f} ± {s:.4f}", va="center",
                ha="left", fontsize=8.6, color=INK, family="monospace")
    floor = arms["when_learned"]["old"]["mean"]
    ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.7, zorder=2)
    ax.text(floor + max(means) * 0.015, ys.max() + 0.42,
            f"when learned  {floor:.4f}", color=INK, fontsize=8.2, va="bottom", alpha=0.85)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[a] for a in order], fontsize=8.6, color=INK)
    maxx = max(m + s for m, s in zip(means, stds))
    ax.set_xlim(0, maxx * 1.48)
    ax.set_xlabel("closed-book MSE on old domains (photo, art painting, cartoon)",
                  fontsize=9.0, color=INK)
    ax.set_title("(a) Real visual cultures: photo → art → cartoon → sketch",
                 loc="left", fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    # ---- (b) held-out completion at 64x64 -----------------------------------
    ax = axes[1]
    _style(ax)
    hmethods = ["raw", "mlp", "open_near"]
    hlabels = {"raw": "render cue latent (v0)", "mlp": "completion MLP (v1)",
               "open_near": "nearest archived plate (look-up)"}
    hcolors = {"raw": "#8a836f", "mlp": PERIOD_COLORS[3], "open_near": PERIOD_COLORS[1]}
    xs = np.arange(len(cues))
    n = len(hmethods)
    w = 0.8 / n
    for i, m in enumerate(hmethods):
        vals = [held[c][f"{m}_old"]["mean"] for c in cues]
        errs = [held[c][f"{m}_old"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=hcolors[m], label=hlabels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.14, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=INK)
    intact = float(np.mean([held[c]["intact_old"]["mean"] for c in cues]))
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(1.0, intact * 0.82, f"intact plate  {intact:.4f}", ha="center",
            va="top", fontsize=8.2, color=INK)
    allv = [held[c][f"{m}_old"]["mean"] for m in hmethods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(min(allv), intact) * 0.48, max(allv) * 2.1)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.0, color=INK)
    ax.set_title("(b) Unseen plates: completion from 64×64 cues", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 5 — the Real Studio (v1.2): PACS at 64×64 RGB  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_real.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_canvas(out_dir: Path, agg: dict):
    """Step-6 figure: the Frozen Canvas (TAESD + Eye + Hand) on PACS 64x64."""
    arms = agg["arms"]
    held = agg["held_out"]
    cues = agg["config"]["cues"]
    cue_labels = {"hole16": "centre hole 16×16\n(6% missing)",
                  "hole32": "centre hole 32×32\n(25% missing)",
                  "half": "lower half missing\n(50% missing)"}

    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) closed-book retention across real cultures ---------------------
    ax = axes[0]
    _style(ax)
    order = ["joint_oracle", "archive", "reservoir_2000", "recovery_random", "naive"]
    labels = {"joint_oracle": "Joint oracle\n(all 4 cultures at once)",
              "archive": "Archive · all seen (interleaved)",
              "reservoir_2000": "Reservoir · 2,000 (interleaved)",
              "recovery_random": "Recovery from naive\n(6 Salon passes)",
              "naive": "Naive sequential"}
    colors = {"joint_oracle": PERIOD_COLORS[5], "archive": PERIOD_COLORS[4],
              "reservoir_2000": PERIOD_COLORS[0], "recovery_random": PERIOD_COLORS[2],
              "naive": PERIOD_COLORS[1]}
    ys = np.arange(len(order))[::-1]
    means = [arms[a]["old"]["mean"] for a in order]
    stds = [arms[a]["old"]["std"] for a in order]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in order], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    maxx = max(m + s for m, s in zip(means, stds))
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + maxx * 0.02, y, f"{m:.4f} ± {s:.4f}", va="center",
                ha="left", fontsize=8.6, color=INK, family="monospace")
    floor = arms["when_learned"]["old"]["mean"]
    ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.7, zorder=2)
    ax.text(floor + maxx * 0.015, ys.max() + 0.42,
            f"when learned  {floor:.4f}", color=INK, fontsize=8.2, va="bottom", alpha=0.85)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[a] for a in order], fontsize=8.6, color=INK)
    ax.set_xlim(0, maxx * 1.48)
    ax.set_xlabel("closed-book MSE on old domains (photo, art painting, cartoon)",
                  fontsize=9.0, color=INK)
    ax.set_title("(a) Frozen canvas: photo → art → cartoon → sketch", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    # ---- (b) held-out completion at 64x64 -----------------------------------
    ax = axes[1]
    _style(ax)
    hmethods = ["raw", "mlp", "open_near"]
    hlabels = {"raw": "render cue latent (v0)", "mlp": "completion MLP (v1)",
               "open_near": "nearest archived plate (look-up)"}
    hcolors = {"raw": "#8a836f", "mlp": PERIOD_COLORS[3], "open_near": PERIOD_COLORS[1]}
    xs = np.arange(len(cues))
    n = len(hmethods)
    w = 0.8 / n
    for i, m in enumerate(hmethods):
        vals = [held[c][f"{m}_old"]["mean"] for c in cues]
        errs = [held[c][f"{m}_old"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=hcolors[m], label=hlabels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.14, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=INK)
    intact = float(np.mean([held[c]["intact_old"]["mean"] for c in cues]))
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(1.0, intact * 0.82, f"intact plate  {intact:.4f}", ha="center",
            va="top", fontsize=8.2, color=INK)
    allv = [held[c][f"{m}_old"]["mean"] for m in hmethods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(min(allv), intact) * 0.48, max(allv) * 2.1)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.0, color=INK)
    ax.set_title("(b) Unseen plates: completion from 64×64 cues", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 6 — the Frozen Canvas (v1.3): pretrained decoder + taught Eye + plastic Hand  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.3,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_canvas.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_cost(out_dir: Path, agg: dict):
    """Step-7 figure: retention per byte (memory variants) + prototype recovery."""
    arms = agg["arms"]
    cfg = agg["config"]
    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) old-domain MSE vs memory bytes --------------------------------
    ax = axes[0]
    _style(ax)
    fam_color = {"reservoir": PERIOD_COLORS[0], "prototypes": PERIOD_COLORS[4],
                 "archive": PERIOD_COLORS[3]}
    fam_marker = {"reservoir": "o", "prototypes": "D", "archive": "s"}
    fam_label = {"reservoir": "Reservoir · K random latent pairs",
                 "prototypes": "Prototypes · K k-means motifs",
                 "archive": "Archive · all seen (raw plates)"}
    seen_fam = set()
    for arm in ("reservoir_50", "reservoir_150", "reservoir_500", "reservoir_1500",
                "prototypes_32", "prototypes_100", "prototypes_320", "archive_raw"):
        if arm not in arms:
            continue
        a = arms[arm]
        x = a["memory_bytes"]
        y = a["old"]["mean"]
        s = a["old"]["std"]
        fam = a["family"]
        ax.errorbar(x, y, yerr=s, fmt=fam_marker[fam], ms=7.5, color=fam_color[fam],
                    ecolor=fam_color[fam], capsize=3, elinewidth=1.4, zorder=4,
                    label=fam_label[fam] if fam not in seen_fam else None)
        seen_fam.add(fam)
        if fam == "reservoir":
            tag = arm.replace("reservoir_", "K=")
        elif fam == "prototypes":
            tag = arm.replace("prototypes_", "K=")
        else:
            tag = "all · 98.2 MB"
        offsets = {
            "reservoir_50": (0, 11), "reservoir_150": (9, 9), "reservoir_500": (0, 11),
            "reservoir_1500": (11, 9), "prototypes_32": (-4, 11),
            "prototypes_100": (26, -3), "prototypes_320": (5, 11),
            "archive_raw": (-8, 11),
        }
        ax.annotate(tag, (x, y), xytext=offsets.get(arm, (0, 10)),
                    textcoords="offset points", ha="center", fontsize=7.8, color=INK)
    floor = arms["when_learned"]["old"]["mean"]
    oracle = arms["joint_oracle"]["old"]["mean"]
    naive = arms["naive"]["old"]["mean"]
    ax.axhline(naive, color=PERIOD_COLORS[1], ls="--", lw=1.6, zorder=2)
    ax.text(4.7e4, naive + 0.00010, f"naive · no memory  {naive:.4f}",
            color=PERIOD_COLORS[1], fontsize=8.2, va="bottom")
    ax.axhline(floor, color=INK, ls=":", lw=1.3, alpha=0.75, zorder=2)
    ax.text(4.7e4, floor + 0.00008, f"when learned  {floor:.4f}", color=INK,
            fontsize=8.2, va="bottom")
    ax.axhline(oracle, color=PERIOD_COLORS[5], ls="--", lw=1.3, alpha=0.85, zorder=2)
    ax.text(4.7e4, oracle - 0.00008, f"oracle  {oracle:.4f}", color=PERIOD_COLORS[5],
            fontsize=8.2, va="top")
    ax.set_xscale("log")
    ax.set_xlim(4.2e4, 3.2e8)
    ys = [arms[a]["old"]["mean"] + arms[a]["old"]["std"] for a in arms] + [naive, floor, oracle]
    ys_lo = [arms[a]["old"]["mean"] - arms[a]["old"]["std"] for a in arms] + [oracle]
    ax.set_ylim(min(ys_lo) - 0.00042, max(ys) + 0.00072)
    ax.set_xlabel("memory held for replay  (bytes, log scale)", fontsize=9.2, color=INK)
    ax.set_ylabel("closed-book MSE on old domains", fontsize=9.2, color=INK)
    ax.set_title("(a) Retention per byte", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.4, frameon=False, loc="upper right")
    ax.grid(axis="both", color=GRID)

    # ---- (b) recovery from naive using only prototypes ----------------------
    ax = axes[1]
    _style(ax)
    gaps = agg["recovery_gap_curve"]
    xs = np.arange(len(gaps))
    m = np.array([g["mean"] for g in gaps]) * 100
    s = np.array([g["std"] for g in gaps]) * 100
    ax.plot(xs, m, marker="o", ms=4.5, lw=2.3, color=PERIOD_COLORS[4],
            label=f"recovery with {cfg['recovery_uses'].replace('_', ' ')} (0.66 MB)")
    ax.fill_between(xs, m - s, m + s, color=PERIOD_COLORS[4], alpha=0.16, lw=0)
    ax.axhline(95.2, color=PERIOD_COLORS[3], ls=":", lw=1.5,
               label="raw archive recovery, Step 6 (95.2%)")
    ax.set_ylim(-2, 104)
    ax.set_xticks(xs)
    ax.set_xlabel("Salon passes from the forgotten state", fontsize=9.2, color=INK)
    ax.set_ylabel("fraction of the forgetting gap closed  (%)", fontsize=9.2, color=INK)
    ax.set_title("(b) Recovery from 0.66 MB of prototypes", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", color=GRID)

    n_seeds = len(cfg["seeds"])
    fig.suptitle(f"Step 7 — the Cost of Memory (v1.4): retention per byte on the frozen canvas  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_cost.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_big(out_dir: Path, agg: dict):
    """Step-8 figure: the Big Canvas (128x128 RGB) - retention and held-out completion."""
    arms = agg["arms"]
    held = agg["held_out"]
    cues = agg["config"]["cues"]
    cue_labels = {"hole32": "centre hole 32×32\n(6% missing)",
                  "hole64": "centre hole 64×64\n(25% missing)",
                  "half": "lower half missing\n(50% missing)"}

    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) closed-book retention at 128x128 -------------------------------
    ax = axes[0]
    _style(ax)
    order = ["joint_oracle", "archive_raw", "reservoir_1500", "reservoir_500",
             "recovery_prototypes", "naive"]
    labels = {"joint_oracle": "Joint oracle\n(all 4 cultures at once)",
              "archive_raw": "Archive · raw\n(392.9 MB)",
              "reservoir_1500": "Reservoir · 1,500 pairs\n(12.3 MB)",
              "reservoir_500": "Reservoir · 500 pairs\n(4.1 MB)",
              "recovery_prototypes": "Recovery · prototypes\n(2.6 MB)",
              "naive": "Naive sequential"}
    colors = {"joint_oracle": PERIOD_COLORS[5], "archive_raw": PERIOD_COLORS[4],
              "reservoir_1500": PERIOD_COLORS[0], "reservoir_500": "#8391a5",
              "recovery_prototypes": PERIOD_COLORS[2], "naive": PERIOD_COLORS[1]}
    ys = np.arange(len(order))[::-1]
    means = [arms[a]["old"]["mean"] for a in order]
    stds = [arms[a]["old"]["std"] for a in order]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in order], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    maxx = max(m + s for m, s in zip(means, stds))
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + maxx * 0.02, y, f"{m:.4f} ± {s:.4f}", va="center",
                ha="left", fontsize=8.6, color=INK, family="monospace")
    floor = arms["when_learned"]["old"]["mean"]
    ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.7, zorder=2)
    ax.text(floor + maxx * 0.015, ys.max() + 0.42,
            f"when learned  {floor:.4f}", color=INK, fontsize=8.2, va="bottom", alpha=0.85)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[a] for a in order], fontsize=8.4, color=INK)
    ax.set_xlim(0, maxx * 1.5)
    ax.set_xlabel("closed-book MSE on old domains (photo, art painting, cartoon)",
                  fontsize=9.0, color=INK)
    ax.set_title("(a) 128×128 RGB: photo → art → cartoon → sketch", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    # ---- (b) held-out completion at 128x128 ---------------------------------
    ax = axes[1]
    _style(ax)
    hmethods = ["raw", "mlp"]
    hlabels = {"raw": "render cue latent (v0)", "mlp": "completion MLP (v1)"}
    hcolors = {"raw": "#8a836f", "mlp": PERIOD_COLORS[3]}
    xs = np.arange(len(cues))
    n = len(hmethods)
    w = 0.62 / n
    for i, m in enumerate(hmethods):
        vals = [held[c][f"{m}_old"]["mean"] for c in cues]
        errs = [held[c][f"{m}_old"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=hcolors[m], label=hlabels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.14, f"{v:.4f}", ha="center", va="bottom",
                    fontsize=7.8, color=INK)
    intact = float(np.mean([held[c]["intact_old"]["mean"] for c in cues]))
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(1.0, intact * 0.82, f"intact plate  {intact:.4f}", ha="center",
            va="top", fontsize=8.2, color=INK)
    allv = [held[c][f"{m}_old"]["mean"] for m in hmethods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(min(allv), intact) * 0.48, max(allv) * 2.1)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.0, color=INK)
    ax.set_title("(b) Unseen plates: completion from 128×128 cues", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 8 — the Big Canvas (v1.5): frozen TAESD studio at 128×128 RGB  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_big.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_fullplate(out_dir: Path, agg: dict):
    """Step-14 figure: the Full Plate (256x256 RGB) - retention and held-out completion."""
    arms = agg["arms"]
    held = agg["held_out"]
    cues = agg["config"]["cues"]
    cue_labels = {"hole64": "centre hole 64×64\n(6% missing)",
                  "hole128": "centre hole 128×128\n(25% missing)",
                  "half": "lower half missing\n(50% missing)"}
    mb = lambda arm: arms[arm]["memory_bytes"] / 1e6
    arch_gb = mb("archive_raw") / 1000.0

    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) closed-book retention at 256x256 -------------------------------
    ax = axes[0]
    _style(ax)
    order = ["joint_oracle", "archive_raw", "reservoir_500",
             "recovery_prototypes", "naive"]
    labels = {"joint_oracle": "Joint oracle\n(all 4 cultures at once)",
              "archive_raw": f"Archive · raw\n({arch_gb:.2f} GB)",
              "reservoir_500": f"Reservoir · 500 pairs\n({mb('reservoir_500'):.1f} MB)",
              "recovery_prototypes": f"Recovery · prototypes\n({mb('recovery_prototypes'):.1f} MB)",
              "naive": "Naive sequential"}
    colors = {"joint_oracle": PERIOD_COLORS[5], "archive_raw": PERIOD_COLORS[4],
              "reservoir_500": "#8391a5",
              "recovery_prototypes": PERIOD_COLORS[2], "naive": PERIOD_COLORS[1]}
    ys = np.arange(len(order))[::-1]
    means = [arms[a]["old"]["mean"] for a in order]
    stds = [arms[a]["old"]["std"] for a in order]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in order], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    maxx = max(m + s for m, s in zip(means, stds))
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + maxx * 0.02, y, f"{m:.4f} ± {s:.4f}", va="center",
                ha="left", fontsize=8.6, color=INK, family="monospace")
    floor = arms["when_learned"]["old"]["mean"]
    ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.7, zorder=2)
    ax.text(floor + maxx * 0.015, ys.max() + 0.42,
            f"when learned  {floor:.4f}", color=INK, fontsize=8.2, va="bottom", alpha=0.85)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels[a] for a in order], fontsize=8.4, color=INK)
    ax.set_xlim(0, maxx * 1.55)
    ax.set_xlabel("closed-book MSE on old domains (photo, art painting, cartoon)",
                  fontsize=9.0, color=INK)
    ax.set_title("(a) 256×256 RGB: photo → art → cartoon → sketch", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    # ---- (b) held-out completion at 256x256 ---------------------------------
    ax = axes[1]
    _style(ax)
    hmethods = ["raw", "mlp"]
    hlabels = {"raw": "render cue latent (v0)", "mlp": "completion MLP (v1)"}
    hcolors = {"raw": "#8a836f", "mlp": PERIOD_COLORS[3]}
    xs = np.arange(len(cues))
    n = len(hmethods)
    w = 0.62 / n
    for i, m in enumerate(hmethods):
        vals = [held[c][f"{m}_old"]["mean"] for c in cues]
        errs = [held[c][f"{m}_old"]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=hcolors[m], label=hlabels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.14, f"{v:.4f}", ha="center", va="bottom",
                    fontsize=7.8, color=INK)
    intact = float(np.mean([held[c]["intact_old"]["mean"] for c in cues]))
    ax.axhline(intact, color=INK, ls=":", lw=1.4, zorder=2)
    ax.text(1.0, intact * 0.82, f"intact plate  {intact:.4f}", ha="center",
            va="top", fontsize=8.2, color=INK)
    allv = [held[c][f"{m}_old"]["mean"] for m in hmethods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(min(allv), intact) * 0.48, max(allv) * 2.1)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.0, color=INK)
    ax.set_title("(b) Unseen plates: completion from 256×256 cues", loc="left",
                 fontsize=11.6, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 14 — The Full Plate (v2.1): frozen TAESD studio at 256×256 RGB  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_fullplate.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_lean(out_dir: Path, agg: dict):
    """Step-9 figure: mixup-prototype memory curve + matched open-book test-time retrieval."""
    arms = agg["arms"]
    ob = agg["openbook"]
    cues = agg["config"]["cues"]
    fig, axes = _new_fig(1, 2, figsize=(13.9, 5.8))

    # ---- (a) online retention vs memory: mixup prototypes under 1 MB --------
    ax = axes[0]
    _style(ax)
    fam_style = {
        "mixup_80": (PERIOD_COLORS[3], "D", "Mixup prototypes · K=80"),
        "mixup_160": (PERIOD_COLORS[3], "D", "Mixup prototypes · K=160"),
        "mixup_320": (PERIOD_COLORS[3], "D", "Mixup prototypes · K=320"),
        "prototypes_320": ("#8a836f", "D", "Prototypes · K=320 (plain)"),
        "reservoir_500": (PERIOD_COLORS[0], "o", "Reservoir · 500 pairs"),
        "archive_raw": (PERIOD_COLORS[4], "s", "Archive · all seen raw"),
    }
    seen = set()
    for arm, (col, mk, lab) in fam_style.items():
        a = arms[arm]
        x = a["memory_bytes"]
        y = a["old"]["mean"]
        s = a["old"]["std"]
        ax.errorbar(x, y, yerr=s, fmt=mk, ms=7.5, color=col, ecolor=col, capsize=3,
                    elinewidth=1.4, zorder=4, label=lab if lab not in seen else None)
        seen.add(lab)
        tag = fig_tag = arm.replace("mixup_", "K=").replace("prototypes_", "K=").replace(
            "reservoir_", "K=").replace("archive_raw", "raw archive")
        if arm == "prototypes_320":
            tag = "plain"
        off = {"mixup_80": (26, -3), "mixup_160": (24, -3), "mixup_320": (-24, -15),
               "prototypes_320": (22, -12), "reservoir_500": (0, 11),
               "archive_raw": (-8, 11)}[arm]
        ax.annotate(tag, (x, y), xytext=off, textcoords="offset points",
                    ha="center", fontsize=7.8, color=INK)
    floor = arms["when_learned"]["old"]["mean"]
    oracle = arms["joint_oracle"]["old"]["mean"]
    naive = arms["naive"]["old"]["mean"]
    ax.axhline(naive, color=PERIOD_COLORS[1], ls="--", lw=1.5, zorder=2)
    ax.text(1.35e5, naive + 0.00006, f"naive · no memory  {naive:.4f}",
            color=PERIOD_COLORS[1], fontsize=8.0, va="bottom")
    ax.axhline(floor, color=INK, ls=":", lw=1.3, alpha=0.75, zorder=2)
    ax.text(1.35e5, floor + 0.00005, f"when learned  {floor:.4f}", color=INK,
            fontsize=8.0, va="bottom")
    ax.axhline(oracle, color=PERIOD_COLORS[5], ls="--", lw=1.3, alpha=0.85, zorder=2)
    ax.text(1.35e5, oracle - 0.00005, f"oracle  {oracle:.4f}", color=PERIOD_COLORS[5],
            fontsize=8.0, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1.25e5, 3.0e8)
    ys = [arms[a]["old"]["mean"] for a in arms] + [naive, floor, oracle]
    ax.set_ylim(min(ys) - 0.00035, max(ys) + 0.00055)
    ax.set_xlabel("memory held for online replay  (bytes, log scale)", fontsize=9.1, color=INK)
    ax.set_ylabel("closed-book MSE on old domains", fontsize=9.1, color=INK)
    ax.set_title("(a) Online retention vs memory: mixup prototypes", loc="left",
                 fontsize=11.8, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.2, frameon=False, loc="center right",
              bbox_to_anchor=(0.995, 0.40))
    ax.grid(axis="both", color=GRID)

    # ---- (b) matched open-book at test time ---------------------------------
    ax = axes[1]
    _style(ax)
    methods = ["raw", "closed_mlp", "knn_mean16", "mlp_resid16"]
    labels = {"raw": "render cue latent (v0)", "closed_mlp": "closed-book completion MLP",
              "knn_mean16": "open-book kNN mean (16)", "mlp_resid16": "open-book MLP + kNN residual"}
    colors = {"raw": "#8a836f", "closed_mlp": PERIOD_COLORS[4],
              "knn_mean16": PERIOD_COLORS[5], "mlp_resid16": PERIOD_COLORS[3]}
    cue_labels = {"hole16": "centre hole 16×16\n(6% missing)",
                  "hole32": "centre hole 32×32\n(25% missing)",
                  "half": "lower half missing\n(50% missing)"}
    xs = np.arange(len(cues))
    n = len(methods)
    w = 0.8 / n
    for i, m in enumerate(methods):
        vals = [ob[c][m]["mean"] for c in cues]
        errs = [ob[c][m]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[m], label=labels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.13, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, color=INK)
    allv = [ob[c][m]["mean"] for m in methods for c in cues]
    ax.set_yscale("log")
    ax.set_ylim(min(allv) * 0.55, max(allv) * 2.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.4, color=INK)
    ax.set_ylabel("completion MSE vs the full held-out plate  (log)", fontsize=9.1, color=INK)
    ax.set_title("(b) Matched open-book at test time (held-out plates)", loc="left",
                 fontsize=11.8, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 9 — Lean Memory & the Open Book (v1.6): mixup prototypes and matched retrieval  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.3,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_lean.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_long(out_dir: Path, agg: dict):
    """Step-10 figure: the Long Studio - one uninterrupted stream of visual cultures."""
    arms = agg["arms"]
    cfg = agg["config"]
    dom_colors = {"photo": PERIOD_COLORS[3], "art_painting": PERIOD_COLORS[1],
                  "cartoon": PERIOD_COLORS[2], "sketch": PERIOD_COLORS[5]}
    colors = {"online_naive": PERIOD_COLORS[1], "online_reservoir": PERIOD_COLORS[0],
              "long_studio": PERIOD_COLORS[3]}
    labels = {"online_naive": "Online naive · no memory",
              "online_reservoir": "Online reservoir · 500 pairs",
              "long_studio": "Long Studio · Archive + Period Eye"}
    short = {"photo": "photo", "art_painting": "art", "cartoon": "cartoon", "sketch": "sketch"}

    fig, axes = _new_fig(1, 2, figsize=(14.2, 5.9),
                         gridspec_kw={"width_ratios": [1.28, 1.0]})

    # ---- (a) closed-book MSE along the continuous stream ---------------------
    ax = axes[0]
    _style(ax)
    step = 0
    for dom, n in cfg["chunks"]:
        ax.axvspan(max(0.5, step), step + n, color=dom_colors[dom], alpha=0.09,
                   lw=0, zorder=0)
        ax.text(step + n / 2.0, 0.985, short[dom], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.3, color=MUTED)
        step += n
    for arm in ("online_naive", "online_reservoir", "long_studio"):
        cur = arms[arm]["curve"]
        xs = [c["step"] for c in cur]
        m = np.array([c["mean_all"]["mean"] for c in cur])
        s = np.array([c["mean_all"]["std"] for c in cur])
        ax.plot(xs, m, marker="o", ms=3.8, lw=2.1, color=colors[arm], label=labels[arm], zorder=3)
        ax.fill_between(xs, m - s, m + s, color=colors[arm], alpha=0.15, lw=0)
    allm = [c["mean_all"]["mean"] for arm in arms.values() for c in arm["curve"]]
    ax.set_ylim(min(allm) * 0.93, max(allm) * 1.07)
    ax.set_xlim(0.5, cfg["stream_steps"] + 0.5)
    ax.set_xlabel("stream step · 128 plates per step · 11 unequal chunks, no boundaries declared",
                  fontsize=8.9, color=INK)
    ax.set_ylabel("closed-book MSE  (mean over 4 domains)", fontsize=9.2, color=INK)
    ax.set_title("(a) One uninterrupted session (200 steps · 25,600 plates)",
                 loc="left", fontsize=11.6, fontweight="bold", color=INK, pad=16)
    ax.legend(fontsize=7.6, frameon=False, loc="best")
    ax.grid(axis="y", color=GRID)

    # ---- (b) final closed-book MSE by domain ---------------------------------
    ax = axes[1]
    _style(ax)
    xs = np.arange(len(cfg["cues_domains"]))
    n = len(ARMS_ORDER)
    w = 0.78 / n
    for i, arm in enumerate(ARMS_ORDER):
        vals = [arms[arm]["final"]["domains"][d]["mean"] for d in cfg["cues_domains"]]
        errs = [arms[arm]["final"]["domains"][d]["std"] for d in cfg["cues_domains"]]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[arm], label=labels[arm],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([short[d] for d in cfg["cues_domains"]], fontsize=8.8, color=INK)
    ax.set_ylabel("final closed-book MSE  (log)", fontsize=9.2, color=INK)
    ax.set_title("(b) Final error by culture", loc="left", fontsize=11.6,
                 fontweight="bold", color=INK, pad=16)
    ax.legend(fontsize=7.4, frameon=False, loc="lower right")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(cfg["seeds"])
    fig.suptitle(f"Step 10 — The Long Studio (v1.7): one continuous life, no resets  "
                 f"({n_seeds} seeds, mean ± std)", x=0.012, ha="left", fontsize=14.6,
                 fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_long.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


ARMS_ORDER = ["online_naive", "online_reservoir", "long_studio"]


def fig_gaze(out_dir: Path, agg: dict):
    """Step-11 figure: prototype selectors at the 0.14 MB budget."""
    arms = agg["arms"]
    order = ["naive", "mixup_random_80", "mixup_kcenter_80", "mixup_herding_80",
             "mixup_kmeans_80", "mixup_active_gaze_80"]
    labels = {
        "naive": "Naive · no replay",
        "mixup_random_80": "Random plates + mixup",
        "mixup_kcenter_80": "k-center coverage + mixup",
        "mixup_herding_80": "Linear herding + mixup",
        "mixup_kmeans_80": "k-means medoids + mixup",
        "mixup_active_gaze_80": "k-means + active gaze + mixup",
    }
    colors = {"naive": PERIOD_COLORS[1], "mixup_random_80": PERIOD_COLORS[0],
              "mixup_kcenter_80": PERIOD_COLORS[2], "mixup_herding_80": PERIOD_COLORS[4],
              "mixup_kmeans_80": PERIOD_COLORS[3], "mixup_active_gaze_80": PERIOD_COLORS[5]}

    fig, ax = _new_fig(figsize=(11.4, 5.8))
    _style(ax)
    ys = np.arange(len(order))[::-1]
    means = [arms[a]["old"]["mean"] for a in order]
    stds = [arms[a]["old"]["std"] for a in order]
    ax.barh(ys, means, xerr=stds, color=[colors[a] for a in order], height=0.62,
            capsize=3, error_kw=dict(ecolor=INK, lw=1.2), zorder=3)
    lbl = []
    for a in order:
        mem = arms[a]["memory_bytes"] / 1e6
        lbl.append(f"{labels[a]}\n{mem:.2f} MB" if mem > 0 else f"{labels[a]}\n—")
    ax.set_yticks(ys)
    ax.set_yticklabels(lbl, fontsize=8.8, color=INK)
    maxx = max(m + s for m, s in zip(means, stds))
    for y, m, s in zip(ys, means, stds):
        ax.text(m + s + maxx * 0.02, y, f"{m:.4f} ± {s:.4f}", va="center",
                ha="left", fontsize=8.6, color=INK, family="monospace")
    floor = arms["when_learned"]["old"]["mean"]
    oracle = arms["joint_oracle"]["old"]["mean"]
    top = float(ys.max())
    ax.set_ylim(-0.6, len(order) + 0.62)
    ax.axvline(floor, color=INK, ls=":", lw=1.4, alpha=0.75, zorder=2)
    ax.text(floor - maxx * 0.006, top + 0.50, f"when learned  {floor:.4f}",
            color=INK, fontsize=8.1, va="bottom", ha="right", alpha=0.9)
    ax.axvline(oracle, color=PERIOD_COLORS[5], ls="--", lw=1.3, alpha=0.8, zorder=2)
    ax.text(oracle - maxx * 0.006, top + 0.80, f"oracle  {oracle:.4f}",
            color=PERIOD_COLORS[5], fontsize=8.1, va="bottom", ha="right")
    ax.axvline(0.0141, color=MUTED, ls="-.", lw=1.3, alpha=0.85, zorder=2)
    ax.text(0.0141 + maxx * 0.006, top + 0.50,
            "mixup K=160 · 0.28 MB (Step 9)  0.0141", color=MUTED, fontsize=8.0,
            va="bottom", ha="left")
    ax.set_xlim(0, maxx * 1.5)
    ax.set_xlabel("closed-book MSE on old domains (photo, art painting, cartoon)",
                  fontsize=9.2, color=INK)
    n = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 11 — Attention after coverage (v1.8): who gets replayed at ~0.14 MB?  "
                 f"({n} seeds, mean ± std)", x=0.012, ha="left", fontsize=13.2,
                 fontweight="bold", color=INK, y=0.985)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "fig_gaze.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_compressed(out_dir: Path, agg: dict):
    """Step-12 figure: can 0.14-0.59 MB of prototypes be the open book at test time?"""
    arms = agg["arms"]
    mem = agg["memories"]
    cfg = agg["config"]
    intacts = cfg["intact_cfgs"]         # ["kcenter_80", "kmeans_320"]
    cfg_colors = {"kcenter_80": PERIOD_COLORS[2], "kmeans_320": PERIOD_COLORS[4],
                  "kmeans_80": PERIOD_COLORS[1], "kcenter_320": PERIOD_COLORS[3]}
    cfg_short = {"kcenter_80": "k-center 80", "kmeans_80": "k-means 80",
                 "kmeans_320": "k-means 320", "kcenter_320": "k-center 320"}

    fig, axes = _new_fig(1, 2, figsize=(14.8, 5.9),
                         gridspec_kw={"width_ratios": [1.0, 1.18]})

    # ---- (a) intact held-out plates: closed Hand vs + prototype residual -----
    ax = axes[0]
    _style(ax)
    groups = [("naive", "naive Hand\n(after rooms)"),
              ("archive", "archive-streamed\nHand")]
    n = 1 + len(intacts)
    w = 0.78 / n
    ymax = 0.0
    labels_done = set()
    for gi, (g, _) in enumerate(groups):
        base = mem[intacts[0]][f"intact_{g}"]["closed"]
        pos = gi + (0 - (n - 1) / 2) * w
        ax.bar(pos, base["mean"], width=w * 0.9, color=PERIOD_COLORS[0],
               label="closed Hand" if "closed" not in labels_done else None,
               yerr=base["std"], capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        ax.text(pos, base["mean"], f"{base['mean']:.4f}", ha="center", va="bottom",
                fontsize=6.8, color=INK)
        ymax = max(ymax, base["mean"] + base["std"])
        labels_done.add("closed")
        for k, c in enumerate(intacts):
            s = mem[c][f"intact_{g}"]["resid16"]
            pos = gi + (k + 1 - (n - 1) / 2) * w
            lbl = (f"+ prototype residual · {cfg_short[c]} "
                   f"({mem[c]['bytes_mean']/1e6:.2f} MB)")
            ax.bar(pos, s["mean"], width=w * 0.9, color=cfg_colors[c],
                   label=lbl if gi == 0 else None,
                   yerr=s["std"], capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
            ax.text(pos, s["mean"], f"{s['mean']:.4f}", ha="center", va="bottom",
                    fontsize=6.8, color=INK)
            ymax = max(ymax, s["mean"] + s["std"])
    floor = arms["when_learned"]["old"]
    oracle = arms["joint_oracle"]["old"]
    ax.axhline(floor["mean"], color=INK, ls=":", lw=1.3, alpha=0.75, zorder=2)
    ax.axhline(oracle["mean"], color=PERIOD_COLORS[5], ls="--", lw=1.2, alpha=0.8, zorder=2)
    ax.text(0.012, floor["mean"], f"floor {floor['mean']:.4f}",
            transform=ax.get_yaxis_transform(), va="bottom", ha="left",
            fontsize=7.4, color=INK)
    ax.text(0.012, oracle["mean"], f"oracle {oracle['mean']:.4f}",
            transform=ax.get_yaxis_transform(), va="bottom", ha="left",
            fontsize=7.4, color=PERIOD_COLORS[5])
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([g[1] for g in groups], fontsize=8.8, color=INK)
    ax.set_ylim(min(floor["mean"], oracle["mean"]) * 0.94, ymax * 1.10)
    ax.set_ylabel("intact MSE on old domains  (held-out plates)", fontsize=9.2, color=INK)
    ax.set_title("(a) Held-out intact plates: does prototype memory\ncorrect a drifted Hand?",
                 loc="left", fontsize=11.2, fontweight="bold", color=INK, pad=12)
    ax.legend(fontsize=6.9, frameon=False, loc="upper right", ncol=1)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    # ---- (b) cued completion: gain over closed-book MLP ----------------------
    ax = axes[1]
    _style(ax)
    cues = cfg["cues"]
    method_specs = [
        ("kcenter_80", cfg_colors["kcenter_80"], "k-center 80"),
        ("kmeans_80", cfg_colors["kmeans_80"], "k-means 80"),
        ("kmeans_320", cfg_colors["kmeans_320"], "k-means 320"),
        ("kcenter_320", cfg_colors["kcenter_320"], "k-center 320"),
    ]
    xs = np.arange(len(cues))
    n = len(method_specs) + 1
    w = 0.8 / n
    series = []
    for c, color, short in method_specs:
        series.append((f"+ prototype resid · {short} ({mem[c]['bytes_mean']/1e6:.2f} MB)",
                       [agg["derived"][f"cue_{q}_{c}_resid_gain_pct"]["mean"] for q in cues],
                       [agg["derived"][f"cue_{q}_{c}_resid_gain_pct"]["std"] for q in cues],
                       color))
    series.append(("+ archive resid (98.2 MB, Step 9)",
                   [agg["derived"][f"cue_{q}_archive_resid_gain_pct"]["mean"] for q in cues],
                   [agg["derived"][f"cue_{q}_archive_resid_gain_pct"]["std"] for q in cues],
                   PERIOD_COLORS[0]))
    allv = []
    for j, (label, vals, errs, color) in enumerate(series):
        pos = xs + (j - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=color, label=label,
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        allv.extend([v + e for v, e in zip(vals, errs)] + [v - e for v, e in zip(vals, errs)])
    ax.axhline(0.0, color=INK, lw=1.0, alpha=0.8, zorder=2)
    lo, hi = min(allv + [0.0]), max(allv + [0.0])
    span = max(hi - lo, 1e-3)
    ax.set_ylim(lo - 0.14 * span, hi + 0.16 * span)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{q}\n(closed MLP {agg['cue_base'][q]['closed_mlp']['mean']:.4f})"
                        for q in cues], fontsize=8.8, color=INK)
    ax.set_ylabel("MSE change vs closed-book MLP  (%)   ← worse · better →",
                  fontsize=9.2, color=INK)
    ax.set_title("(b) Held-out cues: residual gain from the compressed open book",
                 loc="left", fontsize=11.2, fontweight="bold", color=INK, pad=12)
    ax.legend(fontsize=6.9, frameon=False, loc="best", ncol=1)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(cfg["seeds"])
    fig.suptitle(f"Step 12 — The Compressed Open Book (v1.9): 0.14–0.59 MB at test time, "
                 f"no raw archive  ({n_seeds} seeds, mean ± std)",
                 x=0.012, ha="left", fontsize=14.2, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(out_dir / "fig_compressed.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_longlife(out_dir: Path, agg: dict):
    """Step-13 figure: 1,000 continuous steps, bounded hot memory, lossless cold archive."""
    arms = agg["arms"]
    cfg = agg["config"]
    ar = agg["archive"]
    order = ["online_naive", "online_reservoir", "long_studio", "tiered_studio"]
    colors = {"online_naive": PERIOD_COLORS[1], "online_reservoir": PERIOD_COLORS[0],
              "long_studio": PERIOD_COLORS[3], "tiered_studio": PERIOD_COLORS[4]}
    labels = {"online_naive": "Online naive · no memory",
              "online_reservoir": "Online reservoir · 500 pairs (1.02 MB)",
              "long_studio": "Long Studio · raw Archive + Period Eye",
              "tiered_studio": "Tiered Studio · 1.02 MB hot + lossless cold Archive"}
    dom_colors = {"photo": PERIOD_COLORS[3], "art_painting": PERIOD_COLORS[1],
                  "cartoon": PERIOD_COLORS[2], "sketch": PERIOD_COLORS[5]}
    short = {"photo": "photo", "art_painting": "art", "cartoon": "cartoon", "sketch": "sketch"}

    fig, axes = _new_fig(1, 3, figsize=(16.6, 5.7),
                         gridspec_kw={"width_ratios": [1.55, 0.95, 0.72]})

    # ---- (a) closed-book MSE along 1,000 steps --------------------------------
    ax = axes[0]
    _style(ax)
    step = 0
    for dom, n in cfg["chunks"]:
        ax.axvspan(max(0.5, step), step + n, color=dom_colors[dom], alpha=0.08, lw=0, zorder=0)
        step += n
    for arm in order:
        cur = arms[arm]["curve"]
        xs = [c["step"] for c in cur]
        m = np.array([c["mean_all"]["mean"] for c in cur])
        s = np.array([c["mean_all"]["std"] for c in cur])
        ax.plot(xs, m, marker="o", ms=3.2, lw=1.9, color=colors[arm], label=labels[arm], zorder=3)
        ax.fill_between(xs, m - s, m + s, color=colors[arm], alpha=0.14, lw=0)
    allm = [c["mean_all"]["mean"] for arm in order for c in arms[arm]["curve"]]
    ax.set_ylim(min(allm) * 0.94, max(allm) * 1.07)
    ax.set_xlim(0.5, cfg["stream_steps"] + 0.5)
    ax.set_xlabel(f"stream step · {cfg['batch']} plates/step · {len(cfg['chunks'])} chunks, "
                  f"5 cycles, no boundaries declared", fontsize=8.6, color=INK)
    ax.set_ylabel("closed-book MSE  (mean over 4 domains)", fontsize=9.2, color=INK)
    ax.set_title(f"(a) One uninterrupted life: {cfg['stream_steps']:,} steps · "
                 f"{cfg['presentations']:,} plates", loc="left", fontsize=11.3,
                 fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=6.9, frameon=False, loc="best")
    ax.grid(axis="y", color=GRID)

    # ---- (b) final closed-book MSE by culture --------------------------------
    ax = axes[1]
    _style(ax)
    doms = cfg["cues_domains"]
    xs = np.arange(len(doms))
    n = len(order)
    w = 0.78 / n
    for i, arm in enumerate(order):
        vals = [arms[arm]["final"]["domains"][d]["mean"] for d in doms]
        errs = [arms[arm]["final"]["domains"][d]["std"] for d in doms]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[arm], label=labels[arm],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([short[d] for d in doms], fontsize=8.8, color=INK)
    ax.set_ylabel("final closed-book MSE  (log)", fontsize=9.2, color=INK)
    ax.set_title("(b) Final error by culture, step 1,000", loc="left", fontsize=11.3,
                 fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    # ---- (c) storage footprint ------------------------------------------------
    ax = axes[2]
    _style(ax)
    names = ["raw Archive\n(history)", "compressed cold\n(zlib, lossless)", "hot replay pool\n(tiered, 500 pairs)"]
    vals = [ar["raw_bytes_mean"] / 1e6, ar["cold_compressed_bytes_mean"] / 1e6,
            ar["hot_bytes"] / 1e6]
    cols = [PERIOD_COLORS[3], PERIOD_COLORS[4], PERIOD_COLORS[2]]
    ys = np.arange(len(names))[::-1]
    ax.barh(ys, vals, color=cols, height=0.58, zorder=3)
    ax.set_xscale("log")
    for y, v in zip(ys, vals):
        ax.text(v * 1.12, y, f"{v:.2f} MB", va="center", ha="left", fontsize=8.2,
                color=INK, family="monospace")
    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=7.8, color=INK)
    ax.set_xlim(0.4, max(vals) * 6.5)
    ax.set_xlabel("bytes (log)", fontsize=9.2, color=INK)
    ax.set_title(f"(c) Footprint: {ar['cold_ratio']:.2f}× lossless,\n"
                 f"1.02 MB hot", loc="left", fontsize=11.3, fontweight="bold",
                 color=INK, pad=10)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)

    n_seeds = len(cfg["seeds"])
    fig.suptitle(f"Step 13 — The Long Life (v2.0): 1,000 continuous steps, bounded hot memory, "
                 f"lossless cold Archive  ({n_seeds} seeds, mean ± std)",
                 x=0.012, ha="left", fontsize=14.2, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "fig_longlife.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def fig_learnedbook(out_dir: Path, agg: dict):
    """Step-16 figure: can a small parametric corrector distil the Archive's residual trim?"""
    held = agg["held_out"]
    cues = agg["config"]["cues"]
    cue_labels = {"hole16": "hole 16×16", "hole32": "hole 32×32", "half": "lower half"}
    methods = ["closed_mlp", "learned_openbook", "archive_openbook"]
    labels = {"closed_mlp": "closed-book CompletionHand64",
              "learned_openbook": "+ learned corrector (656k params, no Archive)",
              "archive_openbook": "+ Archive open book (98.2 MB, k = 16)"}
    colors = {"closed_mlp": PERIOD_COLORS[0], "learned_openbook": PERIOD_COLORS[2],
              "archive_openbook": PERIOD_COLORS[4]}

    fig, axes = _new_fig(1, 2, figsize=(14.2, 5.8),
                         gridspec_kw={"width_ratios": [1.12, 1.0]})

    # ---- (a) held-out completion MSE by cue ----------------------------------
    ax = axes[0]
    _style(ax)
    xs = np.arange(len(cues))
    n = len(methods)
    w = 0.78 / n
    allv = []
    for i, m in enumerate(methods):
        vals = [held[c][m]["mean"] for c in cues]
        errs = [held[c][m]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=colors[m], label=labels[m],
               yerr=errs, capsize=2, error_kw=dict(ecolor=INK, lw=0.9), zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v * 1.05, f"{v:.4f}", ha="center", va="bottom", fontsize=7.2, color=INK)
        allv.extend(vals)
    ax.set_yscale("log")
    ax.set_ylim(min(allv) * 0.62, max(allv) * 1.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([cue_labels[c] for c in cues], fontsize=8.8, color=INK)
    ax.set_ylabel("held-out completion MSE  (old domains, log)", fontsize=9.2, color=INK)
    ax.set_title("(a) Held-out plates: closed MLP vs learned vs Archive",
                 loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=6.9, frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    # ---- (b) relative trim vs closed-book MLP --------------------------------
    ax = axes[1]
    _style(ax)
    pairs = [("learned_gain_pct", "learned corrector", PERIOD_COLORS[2]),
             ("archive_gain_pct", "Archive open book (98.2 MB)", PERIOD_COLORS[4])]
    n = len(pairs)
    w = 0.56 / n
    vals_all = []
    for i, (key, lab, col) in enumerate(pairs):
        vals = [held[c][key]["mean"] for c in cues]
        errs = [held[c][key]["std"] for c in cues]
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, vals, width=w * 0.9, color=col, label=lab, yerr=errs, capsize=3,
               error_kw=dict(ecolor=INK, lw=1.0), zorder=3)
        for p, v, e in zip(pos, vals, errs):
            ax.text(p, v + (e if v >= 0 else -e) + (0.12 if v >= 0 else -0.12),
                    f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.8, color=INK)
        vals_all.extend([abs(v) + e for v, e in zip(vals, errs)])
    ax.axhline(0.0, color=INK, lw=1.0, alpha=0.85, zorder=2)
    span = max(vals_all + [1.0])
    ax.set_ylim(-0.45 * span, 1.35 * span)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{cue_labels[c]}\n(closed MLP {held[c]['closed_mlp']['mean']:.4f})"
                        for c in cues], fontsize=8.6, color=INK)
    ax.set_ylabel("MSE change vs closed-book MLP  (%)", fontsize=9.2, color=INK)
    ax.set_title("(b) How much of the Archive trim can be learned?",
                 loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=10)
    ax.legend(fontsize=7.4, frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID)
    ax.grid(axis="x", visible=False)

    n_seeds = len(agg["config"]["seeds"])
    fig.suptitle(f"Step 16 — The Learned Open Book (v2.3): distilling the Archive's residual trim "
                 f"into 656k weights  ({n_seeds} seeds, mean ± std)",
                 x=0.012, ha="left", fontsize=14.2, fontweight="bold", color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(out_dir / "fig_learnedbook.png", dpi=160, facecolor=PAPER)
    plt.close(fig)


def make_all(out_dir: Path, periods, naive_hist, atelier_hist, recovery, triptych, summary):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_forgetting(out_dir, periods, naive_hist, atelier_hist)
    fig_recovery(out_dir, periods, recovery)
    fig_triptych(out_dir, periods, triptych)
    fig_scorecard(out_dir, summary)
