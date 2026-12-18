#!/usr/bin/env python3
"""Generate verified, 100%-data-driven V2 figures for the XTC paper.

Every single plotted value and confidence interval is read directly from the
JSON summary files under `data/summaries/` (zero hardcoded data arrays).

Outputs (written to `paper/figures/`):
  - fig_judge_27b.pdf
  - fig_judge_70b.pdf
  - fig_capability_benchmarks.pdf
  - fig_scaling.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "summaries"
OUT = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#444444",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.labelcolor": "#222222",
    "axes.titlecolor": "#222222",
    "grid.color": "#cccccc",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.65,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
})

# Colorblind-safe palette
C_OPUS = "#6A3D9A"
C_SONNET = "#1F78B4"
C_HAIKU = "#33A02C"
C_BASE = "#6C757D"
C_XTC_L = "#52B788"
C_XTC_M = "#2A9D8F"
C_XTC_S = "#1B4332"
C_TEMP = "#D95F02"
C_BLUE = "#2B6CB0"
C_TEAL = "#2A9D8F"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def plot_three_judge_panel(
    run_subdir: str,
    judge_files: list[tuple[str, str, str]],
    condition: str,
    title: str,
    out_name: str,
    ylim: tuple[float, float],
) -> None:
    """Plot exact paired deltas vs baseline for all 7 criteria across 3 judges."""
    criteria = [
        ("repetition", "Repetition"),
        ("creativity", "Creativity"),
        ("lexical", "Lexical\ndiversity"),
        ("coherence", "Coherence"),
        ("fluency", "Fluency"),
        ("relevance", "Relevance"),
        ("overall", "Overall\nquality"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    x = np.arange(len(criteria))
    w = 0.25
    n_j = len(judge_files)

    for idx, (label_prefix, fname, color) in enumerate(judge_files):
        summary = load_json(DATA / run_subdir / fname)
        deltas = summary["paired_deltas_vs_baseline"][condition]
        n_paired = deltas["overall"]["n"]
        means = np.array([deltas[k]["delta"] for k, _ in criteria])
        los = np.array([deltas[k]["ci_lo"] for k, _ in criteria])
        his = np.array([deltas[k]["ci_hi"] for k, _ in criteria])
        yerr = np.vstack([means - los, his - means])

        offset = (idx - (n_j - 1) / 2.0) * w
        ax.bar(
            x + offset,
            means,
            width=w,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            yerr=yerr,
            capsize=2.2,
            error_kw={"elinewidth": 0.85, "ecolor": "#333333"},
            label=f"{label_prefix} ($n={n_paired}$)",
        )
        for i, (lo_i, m_i, hi_i) in enumerate(zip(los, means, his)):
            if lo_i > 0.0:
                ax.text(
                    x[i] + offset,
                    hi_i + 0.03,
                    r"$\star$",
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize=10.5,
                    fontweight="bold",
                )
            elif hi_i < 0.0:
                ax.text(
                    x[i] + offset,
                    lo_i - 0.03,
                    r"$\star$",
                    ha="center",
                    va="top",
                    color=color,
                    fontsize=10.5,
                    fontweight="bold",
                )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in criteria])
    ax.set_ylabel(r"Paired $\Delta$ vs.\ baseline (1--5 scale)")
    ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left")
    ax.text(
        0.99,
        0.96,
        r"$\star$ = 95% CI strictly excludes 0",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#333333",
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.25"},
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        handlelength=1.1,
        columnspacing=1.5,
    )

    fig.savefig(OUT / out_name)
    plt.close(fig)


def plot_capability_benchmarks() -> None:
    """Plot verified Llama 3.1 8B Instruct (F16) capability benchmarks and activation rates."""
    cap_dir = DATA / "capability_llama31_8b_f16"
    tasks = [
        ("truthfulqa", "TruthfulQA\n(n=817)"),
        ("mmlu", "MMLU\n(n=800)"),
        ("trivia", "TriviaQA\n(n=500)"),
        ("gsm8k", "GSM8K\n(n=400)"),
        ("humaneval", "HumanEval\n(n=164×8)"),
    ]
    conds = [
        ("baseline", "Baseline ($T{=}1.0$)", C_BASE),
        ("xtc_light", r"XTC Light ($\rho{=}0.25$)", C_XTC_L),
        ("xtc_medium", r"XTC Med ($\rho{=}0.50$)", C_XTC_M),
        ("xtc_strong", r"XTC Strong ($\rho{=}1.00$)", C_XTC_S),
        ("temp_1.15", r"Temp ($T{=}1.15$)", C_TEMP),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28}
    )

    # Panel (a): benchmark accuracy with 95% CIs
    x = np.arange(len(tasks))
    w = 0.16
    summaries = {t: load_json(cap_dir / f"{t}_summary.json") for t, _ in tasks}
    for j, (ckey, clbl, color) in enumerate(conds):
        vals = np.array([summaries[t]["conditions"][ckey]["acc"] * 100.0 for t, _ in tasks])
        los = np.array([summaries[t]["conditions"][ckey]["ci95"][0] * 100.0 for t, _ in tasks])
        his = np.array([summaries[t]["conditions"][ckey]["ci95"][1] * 100.0 for t, _ in tasks])
        yerr = np.vstack([vals - los, his - vals])
        offset = (j - (len(conds) - 1) / 2.0) * w
        ax1.bar(
            x + offset,
            vals,
            width=w,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            yerr=yerr,
            capsize=1.8,
            error_kw={"elinewidth": 0.75, "ecolor": "#333333"},
            label=clbl,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tasks])
    ax1.set_ylabel("Accuracy / pass@1 (%)")
    ax1.set_ylim(20, 92)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Capability benchmarks (Llama 3.1 8B F16)", loc="left")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        handlelength=1.0,
        columnspacing=1.0,
    )

    # Panel (b): empirical XTC activation rate at tau=0.10 by task
    diag_tasks = [
        ("creative", "Creative"),
        ("mmlu", "MMLU"),
        ("trivia", "TriviaQA"),
        ("gsm8k", "GSM8K"),
        ("humaneval", "HumanEval"),
    ]
    act_rates = []
    mean_top1 = []
    for tkey, _ in diag_tasks:
        diag = load_json(cap_dir / f"diagnostics_{tkey}.json")
        act_rates.append(diag["curve"]["0.1"]["activation_rate"] * 100.0)
        mean_top1.append(diag["mean_top1_prob"] * 100.0)

    y = np.arange(len(diag_tasks))
    bars = ax2.barh(y, act_rates, height=0.55, color=C_BLUE, edgecolor="white", linewidth=0.7)
    for bar, rate, top1 in zip(bars, act_rates, mean_top1):
        ax2.text(
            rate + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#222222",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in diag_tasks])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 62)
    ax2.set_xlabel(r"Step activation rate at $\tau{=}0.10$ (%)")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.set_axisbelow(True)
    ax2.set_title(r"(b) Head ambiguity across tasks ($\tau{=}0.10$)", loc="left")

    fig.savefig(OUT / "fig_capability_benchmarks.pdf")
    plt.close(fig)


def plot_crossmodel_scaling() -> None:
    """Plot exact Distinct-2 % gains and Repeat Trigram % reductions across all 4 checkpoints."""
    specs = [
        ("Gemma 3\n12B (q6)", "creative_eval_12b_q6", "xtc_p075_t005"),
        ("DeepSeek R1\n14B (q6)", "creative_eval_deepseek14b_q6", "xtc_p075_t005"),
        ("Gemma 3\n27B (q4)", "creative_eval_27b_q4", "xtc_strong"),
        ("Llama 3.3\n70B (q4)", "creative_eval_70b_q4", "xtc_strong"),
    ]
    labels, d2_pcts, rt_red_pcts = [], [], []
    for lbl, sub, cond in specs:
        s = load_json(DATA / sub / "condition_summary.json")
        d2_b = s["baseline"]["distinct_2"]["mean"]
        d2_x = s[cond]["distinct_2"]["mean"]
        rt_b = s["baseline"]["repeat_trigram_rate"]["mean"]
        rt_x = s[cond]["repeat_trigram_rate"]["mean"]
        labels.append(lbl)
        d2_pcts.append((d2_x - d2_b) / d2_b * 100.0)
        rt_red_pcts.append((rt_b - rt_x) / rt_b * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(labels))

    b1 = ax1.bar(x, d2_pcts, width=0.55, color=C_TEAL, edgecolor="white", linewidth=0.8)
    for bar, val in zip(b1, d2_pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.45,
            f"+{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 19.5)
    ax1.set_ylabel("Distinct-2 relative gain (%)")
    ax1.set_title("(a) Lexical diversity gain", loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.set_axisbelow(True)

    b2 = ax2.bar(x, rt_red_pcts, width=0.55, color=C_BLUE, edgecolor="white", linewidth=0.8)
    for bar, val in zip(b2, rt_red_pcts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.2,
            f"−{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Repeat-trigram reduction (%)")
    ax2.set_title("(b) Within-sample repetition reduction", loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.set_axisbelow(True)

    fig.savefig(OUT / "fig_scaling.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plot_three_judge_panel(
        run_subdir="creative_eval_27b_q4",
        judge_files=[
            ("Claude Opus 4.7", "llm_judge_summary_anthropic_claude-opus-4-7_20260418_203521.json", C_OPUS),
            ("Claude Sonnet 4.6", "llm_judge_summary_anthropic_claude-sonnet-4-6_20260418_213819.json", C_SONNET),
            ("Claude Haiku 4.5", "llm_judge_summary_anthropic_claude-haiku-4-5-20251001_20260418_213821.json", C_HAIKU),
        ],
        condition="xtc_strong",
        title="Three-judge LLM evaluation on Gemma 3 27B q4 (XTC Strong vs. baseline)",
        out_name="fig_judge_27b.pdf",
        ylim=(-0.95, 0.95),
    )
    plot_three_judge_panel(
        run_subdir="creative_eval_70b_q4",
        judge_files=[
            ("Claude Opus 4.7", "llm_judge_summary_anthropic_claude-opus-4-7_20260419_120942.json", C_OPUS),
            ("Claude Sonnet 4.6", "llm_judge_summary_anthropic_claude-sonnet-4-6_20260419_120316.json", C_SONNET),
            ("Claude Haiku 4.5", "llm_judge_summary_anthropic_claude-haiku-4-5-20251001_20260419_115919.json", C_HAIKU),
        ],
        condition="xtc_strong",
        title="Three-judge LLM evaluation on Llama 3.3 70B q4 (XTC Strong vs. baseline)",
        out_name="fig_judge_70b.pdf",
        ylim=(-0.50, 0.80),
    )
    plot_capability_benchmarks()
    plot_crossmodel_scaling()
    print("Generated all 4 verified data-driven V2 figures in", OUT)


if __name__ == "__main__":
    main()
