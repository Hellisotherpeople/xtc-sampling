from __future__ import annotations

import random
import zlib
from collections import defaultdict
from statistics import mean
from typing import Any

from xtc_lab.config import FrontierSpec


METRIC_GOALS: dict[str, str] = {
    "unique_rate": "higher",
    "distinct_1": "higher",
    "distinct_2": "higher",
    "distinct_3": "higher",
    "ngram_diversity_3": "higher",
    "ngram_diversity_4": "higher",
    "compression_gzip": "higher",
    "compression_xz": "higher",
    "self_bleu_4": "lower",
    "homogenization_bleu": "lower",
    "homogenization_rougel": "lower",
    "pairwise_rouge_l": "lower",
    "pairwise_jaccard_2": "lower",
    "self_repetition": "lower",
    "repeat_bigram_rate": "lower",
    "repeat_trigram_rate": "lower",
    "duplicate_sentence_rate": "lower",
    "template_rate": "lower",
    "templates_per_token": "lower",
    "max_token_run": "lower",
    "eval_pass_rate": "higher",
    "field_match_rate": "higher",
    "json_format_valid_rate": "higher",
    "contains_rate": "higher",
    "tests_pass_rate": "higher",
    "code_parse_valid_rate": "higher",
    "sandbox_valid_rate": "higher",
    "embedding_pairwise_cosine_distance": "higher",
    "remote_clique": "higher",
    "chamfer_dist": "higher",
    "semantic_cluster_count": "higher",
    "semantic_cluster_entropy": "higher",
}


def metric_goal(metric_name: str) -> str:
    return METRIC_GOALS.get(metric_name, "higher")


def _stable_seed(*parts: str) -> int:
    payload = "::".join(parts).encode("utf-8")
    return zlib.adler32(payload) & 0xFFFFFFFF


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0

    if len(sorted_values) == 1:
        return sorted_values[0]

    position = (len(sorted_values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap_interval(
    diffs: list[float],
    trials: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    if not diffs:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    if len(diffs) == 1:
        return {"mean": diffs[0], "ci_low": diffs[0], "ci_high": diffs[0]}

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(trials):
        boot = [diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))]
        samples.append(mean(boot))

    samples.sort()
    return {
        "mean": mean(diffs),
        "ci_low": _percentile(samples, 0.025),
        "ci_high": _percentile(samples, 0.975),
    }


def paired_sign_permutation_pvalue(
    diffs: list[float],
    trials: int = 5000,
    seed: int = 0,
) -> float:
    if not diffs:
        return 1.0

    if all(abs(diff) < 1e-12 for diff in diffs):
        return 1.0

    observed = abs(mean(diffs))
    rng = random.Random(seed)
    exceed = 0
    for _ in range(trials):
        signed = [diff if rng.random() < 0.5 else -diff for diff in diffs]
        if abs(mean(signed)) >= observed:
            exceed += 1

    return (exceed + 1) / (trials + 1)


def build_pairwise_metric_stats(
    prompt_metric_rows: list[dict[str, Any]],
    baseline_condition: str,
    metrics: list[str] | None = None,
    bootstrap_trials: int = 2000,
    permutation_trials: int = 5000,
) -> dict[str, Any]:
    by_condition_and_prompt: dict[tuple[str, str], dict[str, Any]] = {}
    for row in prompt_metric_rows:
        by_condition_and_prompt[(str(row["condition"]), str(row["prompt_id"]))] = row

    condition_names = sorted({str(row["condition"]) for row in prompt_metric_rows})
    prompt_ids = sorted({str(row["prompt_id"]) for row in prompt_metric_rows})

    if metrics:
        metric_names = list(metrics)
    else:
        skip_fields = {"condition", "prompt_id", "tags"}
        metric_names = sorted(
            {
                key
                for row in prompt_metric_rows
                for key, value in row.items()
                if key not in skip_fields and isinstance(value, (int, float))
            }
        )

    comparisons: dict[str, Any] = {}
    for condition in condition_names:
        if condition == baseline_condition:
            continue

        metric_summary: dict[str, Any] = {}
        for metric_name in metric_names:
            diffs: list[float] = []
            wins = 0
            ties = 0
            goal = metric_goal(metric_name)
            for prompt_id in prompt_ids:
                baseline_row = by_condition_and_prompt.get((baseline_condition, prompt_id))
                condition_row = by_condition_and_prompt.get((condition, prompt_id))
                if baseline_row is None or condition_row is None:
                    continue
                if metric_name not in baseline_row or metric_name not in condition_row:
                    continue

                baseline_value = float(baseline_row[metric_name])
                condition_value = float(condition_row[metric_name])
                diff = condition_value - baseline_value
                diffs.append(diff)

                if abs(diff) < 1e-12:
                    ties += 1
                elif (goal == "higher" and diff > 0.0) or (goal == "lower" and diff < 0.0):
                    wins += 1

            if not diffs:
                continue

            interval = paired_bootstrap_interval(
                diffs,
                trials=bootstrap_trials,
                seed=_stable_seed(condition, metric_name, "bootstrap"),
            )
            p_value = paired_sign_permutation_pvalue(
                diffs,
                trials=permutation_trials,
                seed=_stable_seed(condition, metric_name, "perm"),
            )
            metric_summary[metric_name] = {
                "goal": goal,
                "mean_diff_condition_minus_baseline": interval["mean"],
                "ci_low": interval["ci_low"],
                "ci_high": interval["ci_high"],
                "p_value_two_sided": p_value,
                "paired_prompt_count": len(diffs),
                "wins": wins,
                "ties": ties,
                "losses": len(diffs) - wins - ties,
            }

        if metric_summary:
            comparisons[condition] = metric_summary

    return comparisons


def render_pairwise_stats_markdown(
    pairwise_stats: dict[str, Any],
    baseline_condition: str,
) -> str:
    lines = [
        "# Pairwise Comparisons",
        "",
        f"All comparisons are prompt-level paired tests against `{baseline_condition}`.",
        "",
    ]

    if not pairwise_stats:
        lines.append("No pairwise statistics were available.")
        lines.append("")
        return "\n".join(lines)

    for condition, metric_map in pairwise_stats.items():
        lines.append(f"## {condition} vs {baseline_condition}")
        lines.append("")
        lines.append("| metric | goal | mean diff | 95% bootstrap CI | p-value | wins | losses |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for metric_name, stat in sorted(metric_map.items()):
            ci_text = f"[{stat['ci_low']:.4f}, {stat['ci_high']:.4f}]"
            lines.append(
                "| "
                + " | ".join(
                    [
                        metric_name,
                        stat["goal"],
                        f"{stat['mean_diff_condition_minus_baseline']:.4f}",
                        ci_text,
                        f"{stat['p_value_two_sided']:.4f}",
                        str(stat["wins"]),
                        str(stat["losses"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines)


def build_frontier_report(
    condition_summary: dict[str, Any],
    frontiers: list[FrontierSpec],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for spec in frontiers:
        points: dict[str, dict[str, float]] = {}
        for condition, metrics in condition_summary.items():
            if spec.x_metric not in metrics or spec.y_metric not in metrics:
                continue
            points[condition] = {
                "x": float(metrics[spec.x_metric]["mean"]),
                "y": float(metrics[spec.y_metric]["mean"]),
            }

        if not points:
            continue

        oriented = {
            condition: {
                "x": point["x"] if spec.x_goal == "higher" else -point["x"],
                "y": point["y"] if spec.y_goal == "higher" else -point["y"],
            }
            for condition, point in points.items()
        }

        frontier_conditions: list[str] = []
        for condition, point in oriented.items():
            dominated = False
            for other_condition, other_point in oriented.items():
                if other_condition == condition:
                    continue
                if (
                    other_point["x"] >= point["x"]
                    and other_point["y"] >= point["y"]
                    and (
                        other_point["x"] > point["x"]
                        or other_point["y"] > point["y"]
                    )
                ):
                    dominated = True
                    break

            if not dominated:
                frontier_conditions.append(condition)

        report[spec.name] = {
            "x_metric": spec.x_metric,
            "y_metric": spec.y_metric,
            "x_goal": spec.x_goal,
            "y_goal": spec.y_goal,
            "points": points,
            "frontier_conditions": sorted(frontier_conditions),
        }

    return report


def render_frontier_markdown(frontier_report: dict[str, Any]) -> str:
    lines = ["# Pareto Frontiers", ""]
    if not frontier_report:
        lines.append("No frontier specifications were configured.")
        lines.append("")
        return "\n".join(lines)

    for name, entry in frontier_report.items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(
            f"Metrics: `{entry['x_metric']}` ({entry['x_goal']}) vs "
            f"`{entry['y_metric']}` ({entry['y_goal']})."
        )
        lines.append("")
        lines.append(f"Frontier conditions: {', '.join(entry['frontier_conditions'])}")
        lines.append("")
        lines.append("| condition | x | y |")
        lines.append("| --- | --- | --- |")
        for condition, point in sorted(entry["points"].items()):
            lines.append(f"| {condition} | {point['x']:.4f} | {point['y']:.4f} |")
        lines.append("")

    return "\n".join(lines)
