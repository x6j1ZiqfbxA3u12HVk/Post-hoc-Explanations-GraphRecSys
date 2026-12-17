"""Figures for the deletion-test results, written as both .png and .pdf."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colour-blind-safe palette
METHOD_STYLE: dict[str, dict[str, object]] = {
    "Leave-One-Out (Beam+Swap)": {"color": "#B2182B", "marker": "*", "lw": 2.8, "ls": "-", "zorder": 9},
    "Leave-One-Out": {"color": "#D55E00", "marker": "o", "lw": 2.5, "ls": "-", "zorder": 8},
    "CoSRec": {"color": "#0072B2", "marker": "s", "lw": 2.0, "ls": "--", "zorder": 5},
    "Score Terms (Eq. 3)": {"color": "#009E73", "marker": "^", "lw": 1.9, "ls": "-.", "zorder": 4},
    "GNNExplainer": {"color": "#CC79A7", "marker": "D", "lw": 1.8, "ls": "--", "zorder": 4},
    "Embedding Similarity": {"color": "#56B4E9", "marker": "v", "lw": 1.9, "ls": ":", "zorder": 3},
    "Random": {"color": "#666666", "marker": "x", "lw": 1.6, "ls": ":", "zorder": 2},
}


def _apply_academic_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def plot_rq1_rq2_curves(
    by_method_size: Mapping[str, Mapping[int, Mapping[str, float]]],
    sizes: Sequence[int],
    out_dir: Path,
    top_k: int = 20,
    stem: str = "fig_rq1_rq2_comparison",
) -> list[Path]:
    """Plot (a) Top-K exit rate and (b) mean rank deterioration against m."""
    _apply_academic_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = np.asarray(list(sizes), dtype=int)

    for method, size_map in by_method_size.items():
        style = METHOD_STYLE.get(method, {"color": "#333333", "marker": "o", "lw": 1.8, "ls": "-"})
        exit_rates = [100.0 * float(size_map[m]["top_k_exit_rate"]) for m in x]
        rank_drops = [float(size_map[m]["mean_rank_drop"]) for m in x]

        ax1.plot(
            x,
            exit_rates,
            label=method,
            color=style["color"],
            marker=style["marker"],
            linewidth=style["lw"],
            linestyle=style["ls"],
            markersize=5.5,
            zorder=style.get("zorder", 3),
        )
        ax2.plot(
            x,
            rank_drops,
            label=method,
            color=style["color"],
            marker=style["marker"],
            linewidth=style["lw"],
            linestyle=style["ls"],
            markersize=5.5,
            zorder=style.get("zorder", 3),
        )

    ax1.set_title(f"(a) Deletion Success Rate (Exit Top-{top_k}) vs. $m$")
    ax1.set_xlabel("Explanation size $m = |S|$")
    ax1.set_ylabel(f"Top-{top_k} exit rate (%)")
    ax1.set_xticks(x)
    ax1.set_ylim(bottom=0)

    ax2.set_title("(b) Mean Rank Deterioration vs. $m$")
    ax2.set_xlabel("Explanation size $m = |S|$")
    ax2.set_ylabel("Mean rank drop $\\Delta r = r_{-S}(u,i) - r_{\\mathcal{G}}(u,i)$")
    ax2.set_xticks(x)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    return _save_both(fig, out_dir, stem)


def plot_rq3_minimal_size_and_efficiency(
    minimal_summary: Mapping[str, Mapping[str, float]],
    efficiency_ms: Mapping[str, float],
    out_dir: Path,
    max_m: int = 10,
    top_k: int = 20,
) -> list[Path]:
    """Plot (a) failure rate at max_m, (b) penalised minimal size m* and (c) time per explanation."""
    _apply_academic_rc()
    methods = list(minimal_summary.keys())
    failure_pct = [100.0 * float(minimal_summary[m]["failure_rate"]) for m in methods]
    mean_pen = [float(minimal_summary[m]["mean_min_size_penalized"]) for m in methods]
    times_ms = [max(float(efficiency_ms.get(m, 0.01)), 0.01) for m in methods]
    colors = [str(METHOD_STYLE.get(m, {}).get("color", "#555555")) for m in methods]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.3))
    y_pos = np.arange(len(methods))

    bars1 = ax1.barh(y_pos, failure_pct, color=colors, alpha=0.9, height=0.62)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(methods)
    ax1.invert_yaxis()
    ax1.set_xlabel(f"Failure rate at $m={max_m}$ (%, lower is better)")
    ax1.set_title(f"(a) Unexplained Cases Still in Top-{top_k}")
    ax1.set_xlim(0, max(105.0, max(failure_pct) * 1.18))
    for bar, val in zip(bars1, failure_pct):
        ax1.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    bars2 = ax2.barh(y_pos, mean_pen, color=colors, alpha=0.9, height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(methods))
    ax2.invert_yaxis()
    ax2.set_xlabel(f"Mean minimal size $m^*$ (cap={max_m + 1}, lower is better)")
    ax2.set_title("(b) Minimal Explanation Size $m^*$")
    ax2.set_xlim(0, (max_m + 1) * 1.18)
    for bar, val in zip(bars2, mean_pen):
        ax2.text(val + 0.14, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5)

    bars3 = ax3.barh(y_pos, times_ms, color=colors, alpha=0.9, height=0.62)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([""] * len(methods))
    ax3.invert_yaxis()
    ax3.set_xscale("log")
    ax3.set_xlabel("Time per explanation (ms, log scale)")
    ax3.set_title("(c) Runtime Efficiency")
    ax3.set_xlim(min(times_ms) * 0.5, max(times_ms) * 5.0)
    for bar, val in zip(bars3, times_ms):
        ax3.text(val * 1.18, bar.get_y() + bar.get_height() / 2, f"{val:.2f} ms", va="center", fontsize=8.0)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig_rq3_minimal_size")


def plot_k_sensitivity(
    k_results: Mapping[int, Mapping[str, Mapping[str, object]]],
    out_dir: Path,
    ref_m: int = 5,
) -> list[Path]:
    """Plot Top-K exit rate at m = ref_m across list cutoffs K."""
    _apply_academic_rc()
    ks = sorted(int(k) for k in k_results.keys())
    methods = list(k_results[ks[0]].keys())

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.3))
    x_idx = np.arange(len(ks))
    for method in methods:
        style = METHOD_STYLE.get(method, {"color": "#333333", "marker": "o", "lw": 1.8, "ls": "-"})
        vals = [100.0 * float(k_results[k][method]["by_size"][ref_m]["top_k_exit_rate"]) for k in ks]
        ax.plot(
            x_idx,
            vals,
            label=method,
            color=style["color"],
            marker=style["marker"],
            lw=style["lw"],
            ls=style["ls"],
            markersize=6,
        )

    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"K = {k}" for k in ks])
    ax.set_ylabel(f"Top-$K$ exit rate at $m={ref_m}$ (%)")
    ax.set_title(f"Sensitivity to Recommendation List Length $K \\in \\{{1, 10, 20, 50\\}}$ ($m={ref_m}$)")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    return _save_both(fig, out_dir, "fig_k_sensitivity")


def plot_rq4_layer_sweep(
    layer_results: Mapping[int, Mapping[str, object]],
    out_dir: Path,
    ref_m: int = 5,
    top_k: int = 20,
) -> list[Path]:
    """Plot recommendation accuracy and Top-K exit rate across propagation depths L."""
    _apply_academic_rc()
    layers = sorted(int(l) for l in layer_results.keys())
    recalls = [float(layer_results[l]["rec_metrics"][f"recall@{top_k}"]) for l in layers]
    ndcgs = [float(layer_results[l]["rec_metrics"][f"ndcg@{top_k}"]) for l in layers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax1.plot(layers, recalls, marker="o", lw=2.2, color="#0072B2", label=f"Recall@{top_k}")
    ax1.plot(layers, ndcgs, marker="s", lw=2.2, color="#009E73", ls="--", label=f"NDCG@{top_k}")
    ax1.set_xticks(layers)
    ax1.set_xlabel("LightGCN propagation layers $L$")
    ax1.set_ylabel("Metric value")
    ax1.set_title("(a) Recommendation Accuracy vs. Layer Depth $L$")
    ax1.legend()

    sample_methods = list(layer_results[layers[0]]["methods"].keys())
    for method in sample_methods:
        style = METHOD_STYLE.get(method, {"color": "#333333", "marker": "o", "lw": 1.8, "ls": "-"})
        exits = [
            100.0 * float(layer_results[l]["methods"][method]["by_size"][ref_m]["top_k_exit_rate"])
            for l in layers
        ]
        ax2.plot(
            layers,
            exits,
            label=method,
            color=style["color"],
            marker=style["marker"],
            lw=style["lw"],
            ls=style["ls"],
        )

    ax2.set_xticks(layers)
    ax2.set_xlabel("LightGCN propagation layers $L$")
    ax2.set_ylabel(f"Top-{top_k} exit rate at $m={ref_m}$ (%)")
    ax2.set_title(f"(b) Explanation Faithfulness ($m={ref_m}$) vs. Layer Depth $L$")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig_rq4_layer_depth")


def plot_score_vs_rank_paradox(
    decomp_diag: Mapping[str, object],
    out_dir: Path,
) -> list[Path]:
    """Plot how often a score-lowering single-edge removal also lowers the target's rank."""
    _apply_academic_rc()
    worsened = 100.0 * float(decomp_diag.get("score_drop_rank_worsened_rate", 0.0))
    unchanged = 100.0 * float(decomp_diag.get("score_drop_rank_unchanged_rate", 0.0))
    improved = 100.0 * float(decomp_diag.get("score_drop_rank_improved_rate", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    categories = [
        "Rank worsens\n($\\Delta r > 0$)",
        "Rank unchanged\n($\\Delta r = 0$)",
        "Rank improves\n($\\Delta r < 0$)",
    ]
    vals = [worsened, unchanged, improved]
    bar_colors = ["#009E73", "#E69F00", "#D55E00"]
    bars = ax1.bar(categories, vals, color=bar_colors, width=0.55, alpha=0.92)
    ax1.set_ylabel("Share of score-decreasing single-edge removals (%)")
    ax1.set_title("(a) Outcome When Edge Removal Lowers $\\hat{y}_{ui}$")
    ax1.set_ylim(0, max(100.0, max(vals) * 1.18))
    for bar, v in zip(bars, vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    top1_agree: Mapping[str, float] = decomp_diag.get("top1_agreement_with_loo", {})  # type: ignore[assignment]
    b_names = list(top1_agree.keys())
    b_vals = [100.0 * float(top1_agree[k]) for k in b_names]
    b_cols = [str(METHOD_STYLE.get(k, {}).get("color", "#555555")) for k in b_names]
    y_pos = np.arange(len(b_names))
    bars2 = ax2.barh(y_pos, b_vals, color=b_cols, height=0.58, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(b_names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Top-1 interaction match with Leave-One-Out (%)")
    ax2.set_title("(b) Top-1 Agreement with True Rank-Drop Selection")
    for bar, v in zip(bars2, b_vals):
        ax2.text(v + 1.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)

    fig.tight_layout()
    return _save_both(fig, out_dir, "fig_score_vs_rank_paradox")
