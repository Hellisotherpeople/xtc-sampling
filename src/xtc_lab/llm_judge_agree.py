"""Inter-judge agreement across `llm_judge_*.csv` files in a run directory.

Reads every `llm_judge_<provider>_<model>_<ts>.csv` under a run dir,
aligns rows by (condition, prompt_id, sample_index), and reports:

- Per-criterion Spearman rank correlation for each judge pair.
- Overall pooled Spearman correlation across all criteria.
- Per-judge score distribution (mean, std, n).

Usage:
    uv run python -m xtc_lab.llm_judge_agree --run-dir runs/<ts>_<name>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from xtc_lab.llm_judge import CRITERIA


JUDGE_FILE_RE = re.compile(r"llm_judge_([^_]+)_([^.]+?)_\d{8}_\d{6}\.csv$")


def _load_judge_csv(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    match = JUDGE_FILE_RE.match(path.name)
    if not match:
        raise ValueError(f"unrecognized judge filename: {path.name}")
    provider = match.group(1)
    model = match.group(2)
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rec: dict[str, Any] = {
                "condition": row["condition"],
                "prompt_id": row["prompt_id"],
                "sample_index": int(row["sample_index"]),
            }
            for c in CRITERIA:
                try:
                    rec[c] = int(row[c])
                except (KeyError, ValueError):
                    rec[c] = None
            rows.append(rec)
    return provider, model, rows


def _rank(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    rx = _rank(xs)
    ry = _rank(ys)
    n = len(xs)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def compute_agreement(run_dir: Path) -> dict[str, Any]:
    judge_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for path in sorted(run_dir.glob("llm_judge_*.csv")):
        if path.name.startswith("llm_judge_summary"):
            continue
        try:
            provider, model, rows = _load_judge_csv(path)
        except ValueError:
            continue
        key = (provider, model)
        if key in judge_rows:
            judge_rows[key].extend(rows)
        else:
            judge_rows[key] = rows

    if len(judge_rows) < 2:
        return {
            "judges": [f"{p}:{m}" for (p, m) in judge_rows.keys()],
            "note": "need at least two distinct judges to compute agreement",
            "per_pair": {},
        }

    per_judge_index: dict[tuple[str, str], dict[tuple[str, str, int], dict[str, Any]]] = {}
    for key, rows in judge_rows.items():
        idx = {(r["condition"], r["prompt_id"], r["sample_index"]): r for r in rows}
        per_judge_index[key] = idx

    per_judge_stats: dict[str, dict[str, Any]] = {}
    for (provider, model), rows in judge_rows.items():
        name = f"{provider}:{model}"
        criterion_stats: dict[str, dict[str, float]] = {}
        for c in CRITERIA:
            values = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
            if values:
                criterion_stats[c] = {
                    "mean": sum(values) / len(values),
                    "std": pstdev(values) if len(values) > 1 else 0.0,
                    "n": len(values),
                }
            else:
                criterion_stats[c] = {"mean": float("nan"), "std": float("nan"), "n": 0}
        per_judge_stats[name] = {"n_rows": len(rows), "criteria": criterion_stats}

    keys = sorted(judge_rows.keys())
    per_pair: dict[str, dict[str, Any]] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a_key = keys[i]
            b_key = keys[j]
            a_idx = per_judge_index[a_key]
            b_idx = per_judge_index[b_key]
            shared = sorted(set(a_idx.keys()) & set(b_idx.keys()))
            pair_label = f"{a_key[0]}:{a_key[1]} vs {b_key[0]}:{b_key[1]}"
            per_criterion: dict[str, dict[str, float]] = {}
            pooled_a: list[float] = []
            pooled_b: list[float] = []
            for c in CRITERIA:
                xs: list[float] = []
                ys: list[float] = []
                for key in shared:
                    av = a_idx[key].get(c)
                    bv = b_idx[key].get(c)
                    if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                        xs.append(float(av))
                        ys.append(float(bv))
                rho = _spearman(xs, ys)
                # exact-match rate is another useful calibration number
                matches = sum(1 for x, y in zip(xs, ys) if x == y)
                per_criterion[c] = {
                    "spearman": rho,
                    "exact_agreement": (matches / len(xs)) if xs else float("nan"),
                    "n": len(xs),
                }
                pooled_a.extend(xs)
                pooled_b.extend(ys)
            pooled_rho = _spearman(pooled_a, pooled_b)
            pooled_matches = sum(1 for x, y in zip(pooled_a, pooled_b) if x == y)
            per_pair[pair_label] = {
                "n_pairs_shared": len(shared),
                "pooled_spearman": pooled_rho,
                "pooled_exact_agreement": (
                    pooled_matches / len(pooled_a) if pooled_a else float("nan")
                ),
                "per_criterion": per_criterion,
            }

    return {
        "judges": [f"{p}:{m}" for (p, m) in keys],
        "per_judge_stats": per_judge_stats,
        "per_pair": per_pair,
    }


def _render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Inter-judge agreement")
    lines.append("")
    lines.append(f"- judges: {', '.join(result.get('judges', []))}")
    if result.get("note"):
        lines.append(f"- note: {result['note']}")
        return "\n".join(lines) + "\n"
    lines.append("")
    lines.append("## Per-judge summary")
    lines.append("")
    lines.append("| judge | n | overall | creativity | coherence | fluency | repetition | lexical | relevance |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    stats = result.get("per_judge_stats", {})
    for name in sorted(stats):
        s = stats[name]
        row = [name, str(s["n_rows"])]
        for c in CRITERIA:
            m = s["criteria"][c]["mean"]
            sd = s["criteria"][c]["std"]
            row.append(f"{m:.2f}±{sd:.2f}" if not math.isnan(m) else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Pairwise agreement (pooled Spearman and exact-match rate)")
    lines.append("")
    lines.append("| pair | n_pairs | pooled ρ | pooled exact-match |")
    lines.append("| --- | --- | --- | --- |")
    for pair_label, info in sorted(result.get("per_pair", {}).items()):
        rho = info["pooled_spearman"]
        exact = info["pooled_exact_agreement"]
        lines.append(
            f"| {pair_label} | {info['n_pairs_shared']} | "
            f"{rho:.3f} | {exact:.3f} |"
        )
    lines.append("")
    lines.append("## Per-criterion Spearman (per pair)")
    lines.append("")
    lines.append("| pair | " + " | ".join(CRITERIA) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(CRITERIA)) + " |")
    for pair_label, info in sorted(result.get("per_pair", {}).items()):
        cells = [pair_label]
        for c in CRITERIA:
            rho = info["per_criterion"][c]["spearman"]
            cells.append(f"{rho:.3f}" if not math.isnan(rho) else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xtc-lab judge-agree",
        description="Inter-judge agreement across llm_judge_*.csv files in a run.",
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"run dir does not exist: {run_dir}")
    output_dir = (args.output_dir or run_dir).resolve()
    result = compute_agreement(run_dir)
    json_path = output_dir / "llm_judge_agreement.json"
    md_path = output_dir / "llm_judge_agreement.md"
    json_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_render_markdown(result), encoding="utf-8")
    print(_render_markdown(result), flush=True)
    print(f"json: {json_path}", flush=True)
    print(f"md:   {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
