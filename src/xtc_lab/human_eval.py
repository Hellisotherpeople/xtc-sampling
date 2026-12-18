from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


QUESTION_FIELDS = [
    "better_quality",
    "more_interesting",
    "less_repetitive",
]

TIE_LABELS = {
    "tie",
    "tied",
    "equal",
    "same",
    "both",
    "neither",
    "draw",
}

A_LABELS = {"a", "left"}
B_LABELS = {"b", "right"}


def _normalize_vote(raw_value: str) -> str | None:
    value = raw_value.strip()
    if not value:
        return None

    lowered = value.lower()
    if lowered in A_LABELS or value.upper() == "A":
        return "A"
    if lowered in B_LABELS or value.upper() == "B":
        return "B"
    if lowered in TIE_LABELS:
        return "tie"
    return None


def _resolve_inputs(paths: list[Path]) -> list[Path]:
    csv_paths: list[Path] = []
    for path in paths:
        if path.is_dir():
            csv_paths.extend(sorted(path.rglob("human_eval*.csv")))
        elif path.is_file() and path.suffix.lower() == ".csv":
            csv_paths.append(path)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in sorted(csv_paths):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(resolved)
    return deduped


def _resolve_key_path(csv_path: Path) -> Path:
    exact = csv_path.with_name(f"{csv_path.stem}_key.json")
    if exact.exists():
        return exact

    for candidate in sorted(csv_path.parent.glob("human_eval_*_key.json")):
        prefix = candidate.stem.removesuffix("_key")
        if csv_path.stem == prefix or csv_path.stem.startswith(f"{prefix}_"):
            return candidate

    raise FileNotFoundError(f"Could not find key JSON for {csv_path}")


def _comparison_name(key_path: Path) -> str:
    stem = key_path.stem.removesuffix("_key")
    if stem.startswith("human_eval_"):
        return stem[len("human_eval_") :]
    return stem


def _comparison_conditions(comparison_name: str, key_map: dict[str, Any]) -> tuple[str, str]:
    if "_vs_" in comparison_name:
        left, right = comparison_name.split("_vs_", 1)
        return left, right

    condition_names = sorted(
        {
            str(condition)
            for mapping in key_map.values()
            for condition in mapping.values()
        }
    )
    if len(condition_names) >= 2:
        return condition_names[0], condition_names[1]
    if len(condition_names) == 1:
        return condition_names[0], condition_names[0]
    return "left", "right"


def summarize_human_eval(inputs: list[Path]) -> dict[str, Any]:
    csv_paths = _resolve_inputs(inputs)
    if not csv_paths:
        raise FileNotFoundError("No human-eval CSV files were found.")

    comparison_votes: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    comparison_pair_ids: dict[str, set[str]] = defaultdict(set)
    comparison_conditions: dict[str, tuple[str, str]] = {}

    for csv_path in csv_paths:
        key_path = _resolve_key_path(csv_path)
        key_map = json.loads(key_path.read_text(encoding="utf-8"))
        comparison_name = _comparison_name(key_path)
        comparison_conditions[comparison_name] = _comparison_conditions(comparison_name, key_map)
        comparison_pair_ids[comparison_name].update(str(pair_id) for pair_id in key_map)

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                pair_id = str(row.get("pair_id", "")).strip()
                if not pair_id or pair_id not in key_map:
                    continue

                mapping = key_map[pair_id]
                for question in QUESTION_FIELDS:
                    vote = _normalize_vote(str(row.get(question, "")))
                    if vote is None:
                        continue
                    if vote == "tie":
                        canonical_vote = "tie"
                    else:
                        canonical_vote = str(mapping[vote])
                    comparison_votes[comparison_name][question][pair_id].append(canonical_vote)

    comparisons: dict[str, Any] = {}
    for comparison_name, question_map in sorted(comparison_votes.items()):
        left_condition, right_condition = comparison_conditions[comparison_name]
        total_pairs = len(comparison_pair_ids[comparison_name])
        question_summary: dict[str, Any] = {}
        for question in QUESTION_FIELDS:
            pair_votes = question_map.get(question, {})
            vote_totals: Counter[str] = Counter()
            majority_pairs: Counter[str] = Counter()

            for pair_id, votes in pair_votes.items():
                counts = Counter(votes)
                vote_totals.update(counts)
                if not counts:
                    continue
                max_votes = max(counts.values())
                leaders = sorted(label for label, count in counts.items() if count == max_votes)
                if len(leaders) == 1:
                    majority_pairs[leaders[0]] += 1
                else:
                    majority_pairs["tie"] += 1

            non_tie_votes = vote_totals[left_condition] + vote_totals[right_condition]
            left_vote_share = vote_totals[left_condition] / non_tie_votes if non_tie_votes else 0.0
            right_vote_share = vote_totals[right_condition] / non_tie_votes if non_tie_votes else 0.0

            question_summary[question] = {
                "left_condition": left_condition,
                "right_condition": right_condition,
                "total_pairs": total_pairs,
                "rated_pairs": len(pair_votes),
                "total_votes": int(sum(vote_totals.values())),
                "non_tie_votes": int(non_tie_votes),
                "left_votes": int(vote_totals[left_condition]),
                "right_votes": int(vote_totals[right_condition]),
                "tie_votes": int(vote_totals["tie"]),
                "left_vote_share_non_tie": left_vote_share,
                "right_vote_share_non_tie": right_vote_share,
                "left_majority_pairs": int(majority_pairs[left_condition]),
                "right_majority_pairs": int(majority_pairs[right_condition]),
                "tie_majority_pairs": int(majority_pairs["tie"]),
            }

        comparisons[comparison_name] = {
            "left_condition": left_condition,
            "right_condition": right_condition,
            "questions": question_summary,
            "source_csvs": [
                str(path)
                for path in csv_paths
                if _comparison_name(_resolve_key_path(path)) == comparison_name
            ],
        }

    return {
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
    }


def render_human_eval_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Human Evaluation Summary",
        "",
    ]

    comparisons = summary.get("comparisons", {})
    if not comparisons:
        lines.append("No human-eval ratings were available.")
        lines.append("")
        return "\n".join(lines)

    for comparison_name, comparison in comparisons.items():
        display_name = comparison_name.replace("_vs_", " vs ")
        lines.append(f"## {display_name}")
        lines.append("")
        lines.append(
            "| question | left_condition | right_condition | left_votes | right_votes | "
            "tie_votes | left_vote_share_non_tie | right_vote_share_non_tie | "
            "left_majority_pairs | right_majority_pairs | tie_majority_pairs | rated_pairs | total_pairs |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for question in QUESTION_FIELDS:
            stats = comparison["questions"].get(question)
            if stats is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        question,
                        stats["left_condition"],
                        stats["right_condition"],
                        str(stats["left_votes"]),
                        str(stats["right_votes"]),
                        str(stats["tie_votes"]),
                        f"{stats['left_vote_share_non_tie']:.3f}",
                        f"{stats['right_vote_share_non_tie']:.3f}",
                        str(stats["left_majority_pairs"]),
                        str(stats["right_majority_pairs"]),
                        str(stats["tie_majority_pairs"]),
                        str(stats["rated_pairs"]),
                        str(stats["total_pairs"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines)
