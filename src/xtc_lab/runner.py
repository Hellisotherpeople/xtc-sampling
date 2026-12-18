from __future__ import annotations

import csv
import json
import random
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from xtc_lab.api import LlamaServerClient, WebUIClient, WebUIError, detect_llama_server_port
from xtc_lab.custom_sampling import generate_with_custom_xtc_variant
from xtc_lab.config import ExperimentConfig, HumanEvalPair, PromptCase, PromptSuite, load_prompt_suite
from xtc_lab.metrics import summarize_embeddings, summarize_texts
from xtc_lab.stats import (
    build_frontier_report,
    build_pairwise_metric_stats,
    render_frontier_markdown,
    render_pairwise_stats_markdown,
)


SPECIAL_XTC_TOKENS = {"\n", "\n\n", "<eos>", "</s>"}


@dataclass
class RunArtifacts:
    run_dir: Path
    generations_path: Path
    prompt_metrics_path: Path
    summary_json_path: Path
    summary_markdown_path: Path
    pairwise_stats_path: Path | None = None
    frontier_path: Path | None = None
    human_eval_csv_path: Path | None = None
    diagnostics_path: Path | None = None
    token_trace_path: Path | None = None
    tag_summary_path: Path | None = None
    tag_pairwise_stats_path: Path | None = None
    token_position_summary_path: Path | None = None
    activation_analysis_path: Path | None = None


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_dump(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _make_run_dir(config: ExperimentConfig) -> Path:
    output_root = config.output_root or (Path.cwd() / "runs")
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"{_timestamp()}_{config.name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _mean_ci95(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95": 0.0, "count": 0}
    if len(values) == 1:
        return {"mean": values[0], "ci95": 0.0, "count": 1}

    sample_mean = statistics.mean(values)
    sample_stdev = statistics.stdev(values)
    ci95 = 1.96 * sample_stdev / (len(values) ** 0.5)
    return {"mean": sample_mean, "ci95": ci95, "count": len(values)}


def _extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None

    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _compare_scalar(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected

    return str(actual).strip().lower() == str(expected).strip().lower()


CODE_BLOCK_PATTERN = re.compile(r"```(?:python)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
CODE_FUNCTION_PATTERN = re.compile(r"(?m)^(?:def|class)\s+")
_PYTHON_UNIT_TEST_DRIVER = r"""
import ast
import json
import math
import sys

BANNED_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}
BANNED_MODULE_NAMES = {
    "builtins",
    "importlib",
    "io",
    "os",
    "pathlib",
    "resource",
    "shutil",
    "socket",
    "subprocess",
    "sys",
}
SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

payload = json.loads(sys.stdin.read())
code = payload.get("code", "")
tests = [str(item) for item in payload.get("tests", [])]
helpers = payload.get("helpers", "")
timeout_seconds = float(payload.get("timeout_seconds", 2.0))

result = {
    "code_parse_valid_rate": 0.0,
    "sandbox_valid_rate": 0.0,
    "tests_pass_rate": 0.0,
    "eval_pass": False,
    "failure_preview": "",
}

try:
    module = ast.parse(code, mode="exec")
except SyntaxError as exc:
    result["failure_preview"] = f"syntax:{exc.lineno}:{exc.msg}"
    print(json.dumps(result))
    raise SystemExit(0)

for node in ast.walk(module):
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith)):
        result["failure_preview"] = f"unsupported_node:{type(node).__name__}"
        print(json.dumps(result))
        raise SystemExit(0)
    if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
        result["failure_preview"] = "dunder_attribute"
        print(json.dumps(result))
        raise SystemExit(0)
    if isinstance(node, ast.Name):
        if node.id in BANNED_NAMES or node.id in BANNED_MODULE_NAMES:
            result["failure_preview"] = f"banned_name:{node.id}"
            print(json.dumps(result))
            raise SystemExit(0)

namespace = {
    "__builtins__": SAFE_BUILTINS,
    "math": math,
}
try:
    if helpers:
        helper_module = ast.parse(helpers, mode="exec")
        exec(compile(helper_module, "<helpers>", "exec"), namespace, namespace)
    exec(compile(module, "<model>", "exec"), namespace, namespace)
except Exception as exc:
    result["code_parse_valid_rate"] = 1.0
    result["failure_preview"] = f"exec:{type(exc).__name__}:{exc}"
    print(json.dumps(result))
    raise SystemExit(0)

result["code_parse_valid_rate"] = 1.0
result["sandbox_valid_rate"] = 1.0
passed = 0
failures = []
for test in tests:
    try:
        exec(test, namespace, namespace)
        passed += 1
    except Exception as exc:
        failures.append(f"{type(exc).__name__}:{exc}")

total = len(tests) if tests else 1
result["tests_pass_rate"] = passed / total
result["eval_pass"] = passed == len(tests)
if failures:
    result["failure_preview"] = failures[0][:200]

print(json.dumps(result))
"""


def _extract_code_candidate(text: str) -> str:
    match = CODE_BLOCK_PATTERN.search(text)
    if match:
        return match.group(1).strip()

    stripped = text.strip()
    function_match = CODE_FUNCTION_PATTERN.search(stripped)
    if function_match:
        return stripped[function_match.start():].strip()

    return stripped


def _run_python_unit_tests(output: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    code = _extract_code_candidate(output)
    tests = [str(item) for item in evaluation.get("tests", [])]
    helpers = str(evaluation.get("helpers", ""))
    timeout_seconds = float(evaluation.get("timeout_seconds", 2.0))

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", _PYTHON_UNIT_TEST_DRIVER],
            input=json.dumps(
                {
                    "code": code,
                    "tests": tests,
                    "helpers": helpers,
                    "timeout_seconds": timeout_seconds,
                }
            ),
            text=True,
            capture_output=True,
            timeout=max(timeout_seconds, 0.1) + 0.5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "eval_type": "python_unit_tests",
            "code_parse_valid_rate": 1.0 if code else 0.0,
            "sandbox_valid_rate": 1.0,
            "tests_pass_rate": 0.0,
            "eval_pass": False,
            "failure_preview": "timeout",
        }

    stdout = completed.stdout.strip()
    if not stdout:
        return {
            "eval_type": "python_unit_tests",
            "code_parse_valid_rate": 0.0,
            "sandbox_valid_rate": 0.0,
            "tests_pass_rate": 0.0,
            "eval_pass": False,
            "failure_preview": completed.stderr.strip()[:200],
        }

    try:
        parsed = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError:
        return {
            "eval_type": "python_unit_tests",
            "code_parse_valid_rate": 0.0,
            "sandbox_valid_rate": 0.0,
            "tests_pass_rate": 0.0,
            "eval_pass": False,
            "failure_preview": stdout[:200],
        }

    return {
        "eval_type": "python_unit_tests",
        "code_parse_valid_rate": float(parsed.get("code_parse_valid_rate", 0.0)),
        "sandbox_valid_rate": float(parsed.get("sandbox_valid_rate", 0.0)),
        "tests_pass_rate": float(parsed.get("tests_pass_rate", 0.0)),
        "eval_pass": bool(parsed.get("eval_pass", False)),
        "failure_preview": str(parsed.get("failure_preview", ""))[:200],
    }


def evaluate_output(prompt_case: PromptCase, output: str) -> dict[str, Any]:
    evaluation = prompt_case.evaluation
    if not evaluation:
        return {}

    kind = evaluation.get("type")
    if kind == "json_fields":
        parsed = _extract_json_object(output)
        required = dict(evaluation.get("required", {}))
        if parsed is None:
            return {
                "eval_type": kind,
                "format_valid": False,
                "field_match_rate": 0.0,
                "eval_pass": False,
            }

        matches = 0
        for key, expected in required.items():
            if key in parsed and _compare_scalar(parsed[key], expected):
                matches += 1

        total = len(required) if required else 1
        return {
            "eval_type": kind,
            "format_valid": True,
            "field_match_rate": matches / total,
            "eval_pass": matches == len(required),
        }

    if kind == "contains_all":
        values = [str(value) for value in evaluation.get("values", [])]
        normalized_output = output.lower()
        matches = sum(value.lower() in normalized_output for value in values)
        total = len(values) if values else 1
        return {
            "eval_type": kind,
            "contains_rate": matches / total,
            "eval_pass": matches == len(values),
        }

    if kind == "exact_match":
        expected = str(evaluation.get("value", "")).strip()
        actual = output.strip()
        return {
            "eval_type": kind,
            "eval_pass": actual == expected,
        }

    if kind == "python_unit_tests":
        return _run_python_unit_tests(output, evaluation)

    raise ValueError(f"Unsupported evaluation type for prompt {prompt_case.id}: {kind}")


def _build_request(
    config: ExperimentConfig,
    prompt_case: PromptCase,
    condition_params: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    payload = dict(config.generation_defaults)
    payload.update(condition_params)
    payload.update(prompt_case.request_overrides)
    payload["seed"] = seed
    payload["messages"] = prompt_case.resolved_messages()
    payload.setdefault("stream", False)
    return payload


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return " ".join(parts)

    return str(content)


def _messages_to_completion_prompt(messages: list[dict[str, Any]]) -> str:
    if not messages:
        return ""

    if len(messages) == 1 and messages[0].get("role") == "user":
        return _message_content_to_text(messages[0].get("content", ""))

    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user"))
        text = _message_content_to_text(message.get("content", ""))
        if not text:
            continue
        lines.append(f"{role}: {text}")

    return "\n\n".join(lines).strip()


def _extract_chat_text(response: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    choice = response["choices"][0]
    message = choice.get("message", {})
    text = str(message.get("content", ""))
    finish_reason = str(choice.get("finish_reason", "unknown"))
    usage = dict(response.get("usage", {}))
    return text, finish_reason, usage


def _extract_completion_text(response: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    choice = response["choices"][0]
    text = str(choice.get("text", ""))
    finish_reason = str(choice.get("finish_reason", "unknown"))
    usage = dict(response.get("usage", {}))
    return text, finish_reason, usage


def _payload_prompt_string(
    client: WebUIClient,
    payload: dict[str, Any],
    condition_runner: str,
) -> str:
    if condition_runner == "api":
        return client.chat_prompt(payload)
    if condition_runner == "api_completion":
        return _messages_to_completion_prompt(list(payload.get("messages", [])))
    raise ValueError(f"Unsupported prompt builder for runner: {condition_runner}")


def _ensure_model_loaded(client: WebUIClient, config: ExperimentConfig) -> dict[str, Any]:
    health = client.health()
    if health.get("status") != "ok":
        raise RuntimeError("API health check failed")

    if isinstance(client, LlamaServerClient):
        return {"model_name": config.model_name, "mode": "direct_llama_server"}

    model_info = client.model_info()
    if model_info.get("model_name") != config.model_name:
        client.load_model(
            config.model_name,
            args=config.load_args or None,
            settings=config.load_settings or None,
        )
        model_info = client.model_info()

    if model_info.get("model_name") != config.model_name:
        raise RuntimeError(f"Requested model {config.model_name} did not become active")

    return model_info


def _prompt_seed(config: ExperimentConfig, prompt_index: int, sample_index: int) -> int:
    return config.seed_start + (prompt_index * config.prompt_seed_stride) + sample_index


def _request_without_messages(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "messages"}


def _embed_text_batches(
    client: WebUIClient,
    texts: list[str],
    batch_size: int,
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        embeddings.extend(client.embeddings(texts[start:start + batch_size]))

    return embeddings


def _fetch_embeddings_for_records(
    client: WebUIClient,
    config: ExperimentConfig,
    records: list[dict[str, Any]],
) -> dict[int, list[float]]:
    if not config.semantic.enabled or not records:
        return {}

    texts = [str(record["output"]) for record in records]
    embeddings = _embed_text_batches(
        client,
        texts,
        batch_size=max(config.semantic.batch_size, 1),
    )
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Embedding endpoint returned {len(embeddings)} vectors for {len(texts)} texts"
        )
    return {index: embedding for index, embedding in enumerate(embeddings)}


def _execute_single_request(
    client: WebUIClient,
    payload: dict[str, Any],
    condition_runner: str,
    custom_sampler: dict[str, Any],
    seed: int,
) -> tuple[str, str, dict[str, Any], str]:
    if condition_runner == "api":
        response = client.chat_completion(payload)
        output, finish_reason, usage = _extract_chat_text(response)
        return output, finish_reason, usage, "api"

    if condition_runner == "api_completion":
        completion_payload = _request_without_messages(payload)
        completion_payload["prompt"] = _messages_to_completion_prompt(list(payload.get("messages", [])))
        response = client.completion(completion_payload)
        output, finish_reason, usage = _extract_completion_text(response)
        return output, finish_reason, usage, "api_completion"

    if condition_runner == "custom_xtc":
        result = generate_with_custom_xtc_variant(
            client=client,
            payload=payload,
            seed=seed,
            custom_sampler=custom_sampler,
        )
        return result.output, result.finish_reason, result.usage, result.request_backend

    raise ValueError(f"Unsupported condition runner: {condition_runner}")


def _group_prompt_metrics(
    records: list[dict[str, Any]],
    embeddings_by_index: dict[int, list[float]] | None = None,
    cluster_similarity_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[(record["condition"], record["prompt_id"])].append((index, record))

    prompt_metrics_rows: list[dict[str, Any]] = []
    condition_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for (condition, prompt_id), rows in sorted(grouped.items()):
        texts = [row["output"] for _, row in rows]
        metrics = summarize_texts(texts)
        if embeddings_by_index:
            prompt_embeddings = [
                embeddings_by_index[index]
                for index, _ in rows
                if index in embeddings_by_index
            ]
            if len(prompt_embeddings) == len(rows):
                metrics.update(
                    summarize_embeddings(
                        prompt_embeddings,
                        similarity_threshold=cluster_similarity_threshold,
                    )
                )

        completion_tokens = [float(row["usage"].get("completion_tokens", 0)) for _, row in rows]
        elapsed = [float(row["elapsed_seconds"]) for _, row in rows]
        total_completion_tokens = sum(completion_tokens)
        total_elapsed = sum(elapsed)
        metrics["outputs"] = float(len(rows))
        metrics["stop_rate"] = sum(row["finish_reason"] == "stop" for _, row in rows) / len(rows)
        metrics["mean_completion_tokens"] = statistics.mean(completion_tokens) if completion_tokens else 0.0
        metrics["tokens_per_second"] = (
            total_completion_tokens / total_elapsed if total_elapsed > 0 else 0.0
        )

        evaluation_rows = [row["evaluation"] for _, row in rows if row["evaluation"]]
        if evaluation_rows:
            eval_passes = [1.0 if entry.get("eval_pass") else 0.0 for entry in evaluation_rows]
            metrics["eval_pass_rate"] = statistics.mean(eval_passes)
            numeric_eval_keys = sorted(
                {
                    key
                    for entry in evaluation_rows
                    for key, value in entry.items()
                    if isinstance(value, (int, float))
                    and key not in {"eval_pass", "format_valid"}
                }
            )
            for key in numeric_eval_keys:
                metrics[key] = statistics.mean(float(entry.get(key, 0.0)) for entry in evaluation_rows)
            if any("field_match_rate" in entry for entry in evaluation_rows):
                metrics["field_match_rate"] = statistics.mean(
                    float(entry.get("field_match_rate", 0.0)) for entry in evaluation_rows
                )
            if any("format_valid" in entry for entry in evaluation_rows):
                metrics["json_format_valid_rate"] = statistics.mean(
                    1.0 if entry.get("format_valid") else 0.0 for entry in evaluation_rows
                )

        prompt_row = {
            "condition": condition,
            "prompt_id": prompt_id,
            "tags": ",".join(rows[0][1].get("tags", [])),
            **metrics,
        }
        prompt_metrics_rows.append(prompt_row)

        for metric_name, metric_value in metrics.items():
            condition_metrics[condition][metric_name].append(float(metric_value))

    condition_summary = {
        condition: {
            metric_name: _mean_ci95(values)
            for metric_name, values in sorted(metric_map.items())
        }
        for condition, metric_map in sorted(condition_metrics.items())
    }

    return prompt_metrics_rows, condition_summary


def _write_prompt_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _condition_summary_table_lines(condition_summary: dict[str, Any]) -> list[str]:
    metric_names = []
    for metrics in condition_summary.values():
        for metric_name in metrics.keys():
            if metric_name not in metric_names:
                metric_names.append(metric_name)

    primary_metrics = [
        "unique_rate",
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "ngram_diversity_3",
        "ngram_diversity_4",
        "compression_gzip",
        "compression_xz",
        "embedding_pairwise_cosine_distance",
        "remote_clique",
        "chamfer_dist",
        "semantic_cluster_entropy",
        "self_bleu_4",
        "homogenization_rougel",
        "homogenization_bleu",
        "pairwise_rouge_l",
        "self_repetition",
        "repeat_trigram_rate",
        "repeat_bigram_rate",
        "duplicate_sentence_rate",
        "template_rate",
        "templates_per_token",
        "max_token_run",
        "eval_pass_rate",
        "tests_pass_rate",
        "code_parse_valid_rate",
        "tokens_per_second",
    ]
    ordered_metrics = [name for name in primary_metrics if name in metric_names]
    ordered_metrics.extend(name for name in metric_names if name not in ordered_metrics)

    header = "| condition | " + " | ".join(ordered_metrics) + " |"
    divider = "| --- | " + " | ".join("---" for _ in ordered_metrics) + " |"
    lines = [header, divider]

    for condition, metrics in condition_summary.items():
        values = []
        for metric_name in ordered_metrics:
            stat = metrics.get(metric_name, {"mean": 0.0, "ci95": 0.0})
            values.append(f"{stat['mean']:.4f} ± {stat['ci95']:.4f}")

        lines.append("| " + " | ".join([condition, *values]) + " |")

    return lines


def _render_markdown_summary(condition_summary: dict[str, Any]) -> str:
    lines = ["# Condition Summary", ""]
    lines.extend(_condition_summary_table_lines(condition_summary))
    lines.append("")
    return "\n".join(lines)


def _row_tags(row: dict[str, Any]) -> list[str]:
    raw_tags = row.get("tags", "")
    if isinstance(raw_tags, list):
        return [str(tag) for tag in raw_tags if str(tag)]
    if not raw_tags:
        return []
    return [tag.strip() for tag in str(raw_tags).split(",") if tag.strip()]


def _numeric_metric_keys(rows: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for row in rows:
        for key, value in row.items():
            if key in {"condition", "prompt_id", "tags"}:
                continue
            if isinstance(value, (int, float)) and key not in keys:
                keys.append(key)
    return keys


def _summarize_prompt_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    condition_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        condition = str(row["condition"])
        for key, value in row.items():
            if key in {"condition", "prompt_id", "tags"}:
                continue
            if isinstance(value, (int, float)):
                condition_metrics[condition][key].append(float(value))

    return {
        condition: {
            metric_name: _mean_ci95(values)
            for metric_name, values in sorted(metric_map.items())
        }
        for condition, metric_map in sorted(condition_metrics.items())
    }


def _build_tag_summary(prompt_metric_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in prompt_metric_rows:
        for tag in _row_tags(row):
            by_tag[tag].append(row)

    return {
        tag: _summarize_prompt_metric_rows(rows)
        for tag, rows in sorted(by_tag.items())
    }


def _render_tag_summary(tag_summary: dict[str, Any]) -> str:
    lines = ["# Tag Summary", ""]
    if not tag_summary:
        lines.append("No prompt tags were available for subgroup analysis.")
        lines.append("")
        return "\n".join(lines)

    for tag, summary in tag_summary.items():
        lines.append(f"## {tag}")
        lines.append("")
        lines.extend(_condition_summary_table_lines(summary))
        lines.append("")

    return "\n".join(lines)


def _build_tag_pairwise_stats(
    prompt_metric_rows: list[dict[str, Any]],
    baseline_condition: str,
    metrics: list[str] | None = None,
    bootstrap_trials: int = 2000,
    permutation_trials: int = 5000,
) -> dict[str, Any]:
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in prompt_metric_rows:
        for tag in _row_tags(row):
            by_tag[tag].append(row)

    report: dict[str, Any] = {}
    for tag, rows in sorted(by_tag.items()):
        stats = build_pairwise_metric_stats(
            rows,
            baseline_condition=baseline_condition,
            metrics=metrics,
            bootstrap_trials=bootstrap_trials,
            permutation_trials=permutation_trials,
        )
        if stats:
            report[tag] = stats

    return report


def _render_tag_pairwise_stats(
    tag_pairwise_stats: dict[str, Any],
    baseline_condition: str,
) -> str:
    lines = ["# Tag Pairwise Comparisons", ""]
    if not tag_pairwise_stats:
        lines.append("No tag-level pairwise statistics were available.")
        lines.append("")
        return "\n".join(lines)

    for tag, stats in tag_pairwise_stats.items():
        lines.append(f"## {tag}")
        lines.append("")
        rendered = render_pairwise_stats_markdown(stats, baseline_condition=baseline_condition)
        lines.extend(rendered.splitlines()[2:])
        lines.append("")

    return "\n".join(lines)


def _build_human_eval_pack(
    run_dir: Path,
    records: list[dict[str, Any]],
    left_condition: str,
    right_condition: str,
) -> Path | None:
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        if record["condition"] not in {left_condition, right_condition}:
            continue
        grouped[(record["prompt_id"], record["sample_index"])][record["condition"]] = record

    rows: list[dict[str, Any]] = []
    answer_key: dict[str, Any] = {}
    rng = random.Random(0)
    pair_index = 0
    for key in sorted(grouped.keys()):
        pair = grouped[key]
        if left_condition not in pair or right_condition not in pair:
            continue

        left = pair[left_condition]
        right = pair[right_condition]
        pair_id = f"pair_{pair_index:04d}"
        pair_index += 1

        if rng.random() < 0.5:
            output_a = left["output"]
            output_b = right["output"]
            answer_key[pair_id] = {"A": left_condition, "B": right_condition}
        else:
            output_a = right["output"]
            output_b = left["output"]
            answer_key[pair_id] = {"A": right_condition, "B": left_condition}

        rows.append(
            {
                "pair_id": pair_id,
                "prompt_id": left["prompt_id"],
                "sample_index": left["sample_index"],
                "prompt": left["prompt_preview"],
                "output_a": output_a,
                "output_b": output_b,
                "better_quality": "",
                "more_interesting": "",
                "less_repetitive": "",
                "notes": "",
            }
        )

    if not rows:
        return None

    csv_path = run_dir / f"human_eval_{left_condition}_vs_{right_condition}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _json_dump(run_dir / f"human_eval_{left_condition}_vs_{right_condition}_key.json", answer_key)
    return csv_path


def _analyze_xtc_visible_logits(
    raw_logits: dict[str, float],
    sampled_logits: dict[str, float],
    threshold: float,
    actual_token: str = "",
) -> dict[str, Any]:
    raw_items = list(raw_logits.items())
    sampled_items = list(sampled_logits.items())
    eligible = [(token, prob) for token, prob in raw_items if prob >= threshold]
    removed = eligible[:-1] if len(eligible) >= 2 else []
    blocked = any(token in SPECIAL_XTC_TOKENS for token, _ in removed)
    raw_top_token = raw_items[0][0] if raw_items else ""
    sampled_top_token = sampled_items[0][0] if sampled_items else ""
    visible_removed_mass = sum(prob for _, prob in removed)
    total_visible_mass = sum(prob for _, prob in raw_items)
    raw_rank = next((index + 1 for index, (token, _) in enumerate(raw_items) if token == actual_token), None)
    sampled_rank = next(
        (index + 1 for index, (token, _) in enumerate(sampled_items) if token == actual_token),
        None,
    )

    return {
        "eligible_token_count": len(eligible),
        "removed_token_count": len(removed),
        "blocked_by_special_token": blocked,
        "activation_visible": bool(removed) and not blocked,
        "raw_top_token": raw_top_token,
        "sampled_top_token": sampled_top_token,
        "top1_removed_visible": any(token == raw_top_token for token, _ in removed),
        "top1_changed": raw_top_token != sampled_top_token,
        "visible_removed_mass": visible_removed_mass,
        "visible_removed_mass_ratio": (
            visible_removed_mass / total_visible_mass if total_visible_mass > 0 else 0.0
        ),
        "actual_token": actual_token,
        "actual_token_visible_raw": raw_rank is not None,
        "actual_token_removed_visible": any(token == actual_token for token, _ in removed),
        "actual_token_rank_raw": raw_rank,
        "actual_token_rank_post_xtc": sampled_rank,
        "removed_tokens": [token for token, _ in removed],
    }


def _run_first_token_diagnostics(
    client: WebUIClient,
    config: ExperimentConfig,
    suite: PromptSuite,
    run_dir: Path,
) -> Path | None:
    if isinstance(client, LlamaServerClient):
        print("[WARN] Skipping first-token diagnostics (requires webui logits endpoint)")
        return None
    if not config.diagnostics.first_token_xtc:
        return None

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for condition in config.conditions:
        if float(condition.params.get("xtc_probability", 0.0)) <= 0.0:
            continue
        if condition.runner not in {"api", "api_completion"}:
            continue

        for prompt_case in suite.prompts:
            payload = dict(config.generation_defaults)
            payload.update(condition.params)
            payload.update(prompt_case.request_overrides)
            payload["messages"] = prompt_case.resolved_messages()
            payload.setdefault("stream", False)

            try:
                prompt_string = _payload_prompt_string(client, payload, condition.runner)
                pre_xtc_payload = dict(payload)
                pre_xtc_payload["xtc_probability"] = 0.0
                raw_logits = client.logits(
                    {
                        "prompt": prompt_string,
                        "use_samplers": True,
                        "top_logits": config.diagnostics.top_logits,
                        **_request_without_messages(pre_xtc_payload),
                    }
                )

                forced_payload = dict(payload)
                forced_payload["xtc_probability"] = 1.0
                sampled_logits = client.logits(
                    {
                        "prompt": prompt_string,
                        "use_samplers": True,
                        "top_logits": config.diagnostics.top_logits,
                        **{key: value for key, value in forced_payload.items() if key != "messages"},
                    }
                )
            except WebUIError as exc:
                errors.append(
                    {
                        "condition": condition.name,
                        "prompt_id": prompt_case.id,
                        "stage": "first_token_diagnostics",
                        "error": str(exc),
                    }
                )
                continue

            rows.append(
                {
                    "condition": condition.name,
                    "prompt_id": prompt_case.id,
                    **_analyze_xtc_visible_logits(
                        raw_logits=raw_logits,
                        sampled_logits=sampled_logits,
                        threshold=float(condition.params.get("xtc_threshold", 0.1)),
                    ),
                }
            )

    if not rows:
        return None

    diagnostics_path = run_dir / "first_token_xtc_diagnostics.json"
    _json_dump(diagnostics_path, rows)
    if errors:
        _json_dump(run_dir / "first_token_xtc_diagnostics_errors.json", errors)
    return diagnostics_path


def _summarize_token_trace_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row["condition"])]["activation_visible_rate"].append(
            1.0 if row["activation_visible"] else 0.0
        )
        grouped[str(row["condition"])]["top1_changed_rate"].append(
            1.0 if row["top1_changed"] else 0.0
        )
        grouped[str(row["condition"])]["actual_token_removed_visible_rate"].append(
            1.0 if row["actual_token_removed_visible"] else 0.0
        )
        grouped[str(row["condition"])]["eligible_token_count"].append(
            float(row["eligible_token_count"])
        )
        grouped[str(row["condition"])]["visible_removed_mass_ratio"].append(
            float(row["visible_removed_mass_ratio"])
        )

    return {
        condition: {
            metric_name: _mean_ci95(values)
            for metric_name, values in metric_map.items()
        }
        for condition, metric_map in grouped.items()
    }


def _render_token_trace_summary(summary: dict[str, Any]) -> str:
    lines = ["# Token Trace Summary", ""]
    if not summary:
        lines.append("No token-trace diagnostics were collected.")
        lines.append("")
        return "\n".join(lines)

    lines.append(
        "| condition | activation_visible_rate | top1_changed_rate | "
        "actual_token_removed_visible_rate | eligible_token_count | visible_removed_mass_ratio |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for condition, metrics in sorted(summary.items()):
        fields = [
            "activation_visible_rate",
            "top1_changed_rate",
            "actual_token_removed_visible_rate",
            "eligible_token_count",
            "visible_removed_mass_ratio",
        ]
        values = []
        for field in fields:
            stat = metrics.get(field, {"mean": 0.0, "ci95": 0.0})
            values.append(f"{stat['mean']:.4f} ± {stat['ci95']:.4f}")
        lines.append("| " + " | ".join([condition, *values]) + " |")

    lines.append("")
    return "\n".join(lines)


def _build_token_position_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (str(row["condition"]), int(row["token_position"]))
        grouped[key]["activation_visible_rate"].append(1.0 if row["activation_visible"] else 0.0)
        grouped[key]["top1_changed_rate"].append(1.0 if row["top1_changed"] else 0.0)
        grouped[key]["actual_token_removed_visible_rate"].append(
            1.0 if row["actual_token_removed_visible"] else 0.0
        )
        grouped[key]["eligible_token_count"].append(float(row["eligible_token_count"]))
        grouped[key]["visible_removed_mass_ratio"].append(float(row["visible_removed_mass_ratio"]))

    summary: dict[str, Any] = defaultdict(dict)
    for (condition, token_position), metric_map in sorted(grouped.items()):
        summary[condition][str(token_position)] = {
            metric_name: _mean_ci95(values)
            for metric_name, values in sorted(metric_map.items())
        }

    return dict(summary)


def _render_token_position_summary(summary: dict[str, Any]) -> str:
    lines = ["# Token Trace By Position", ""]
    if not summary:
        lines.append("No token-trace rows were available for position-level analysis.")
        lines.append("")
        return "\n".join(lines)

    lines.append(
        "| condition | token_position | activation_visible_rate | top1_changed_rate | "
        "actual_token_removed_visible_rate | eligible_token_count | visible_removed_mass_ratio |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for condition, by_position in sorted(summary.items()):
        for token_position, metrics in sorted(by_position.items(), key=lambda item: int(item[0])):
            row = [condition, token_position]
            for field in [
                "activation_visible_rate",
                "top1_changed_rate",
                "actual_token_removed_visible_rate",
                "eligible_token_count",
                "visible_removed_mass_ratio",
            ]:
                stat = metrics.get(field, {"mean": 0.0, "ci95": 0.0})
                row.append(f"{stat['mean']:.4f} ± {stat['ci95']:.4f}")
            lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def _select_activation_delta_metrics(prompt_metric_rows: list[dict[str, Any]]) -> list[str]:
    available = set(_numeric_metric_keys(prompt_metric_rows))
    preferred = [
        "distinct_2",
        "distinct_3",
        "self_bleu_4",
        "repeat_trigram_rate",
        "duplicate_sentence_rate",
        "embedding_pairwise_cosine_distance",
        "semantic_cluster_entropy",
        "eval_pass_rate",
        "tests_pass_rate",
    ]
    return [metric for metric in preferred if metric in available]


def _bucket_prompt_entries(
    entries: list[dict[str, Any]],
    key: str,
) -> dict[str, list[dict[str, Any]]]:
    if len(entries) < 3:
        return {}

    ordered = sorted(entries, key=lambda entry: (float(entry[key]), str(entry["prompt_id"])))
    cuts = [0, len(ordered) // 3, (2 * len(ordered)) // 3, len(ordered)]
    labels = ["low", "mid", "high"]
    buckets: dict[str, list[dict[str, Any]]] = {}
    for label, start, end in zip(labels, cuts, cuts[1:]):
        if start == end:
            continue
        buckets[label] = ordered[start:end]
    return buckets


def _build_activation_conditioned_report(
    prompt_metric_rows: list[dict[str, Any]],
    token_trace_rows: list[dict[str, Any]],
    baseline_condition: str,
) -> dict[str, Any]:
    if not prompt_metric_rows or not token_trace_rows:
        return {}

    prompt_metrics = {
        (str(row["condition"]), str(row["prompt_id"])): row
        for row in prompt_metric_rows
    }
    token_trace_prompt: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in token_trace_rows:
        key = (str(row["condition"]), str(row["prompt_id"]))
        token_trace_prompt[key]["activation_visible_rate"].append(
            1.0 if row["activation_visible"] else 0.0
        )
        token_trace_prompt[key]["top1_changed_rate"].append(1.0 if row["top1_changed"] else 0.0)
        token_trace_prompt[key]["visible_removed_mass_ratio"].append(
            float(row["visible_removed_mass_ratio"])
        )
        token_trace_prompt[key]["eligible_token_count"].append(float(row["eligible_token_count"]))

    delta_metrics = _select_activation_delta_metrics(prompt_metric_rows)
    if not delta_metrics:
        return {}

    per_condition_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (condition, prompt_id), metric_lists in token_trace_prompt.items():
        if condition == baseline_condition:
            continue

        condition_metrics = prompt_metrics.get((condition, prompt_id))
        baseline_metrics = prompt_metrics.get((baseline_condition, prompt_id))
        if condition_metrics is None or baseline_metrics is None:
            continue

        entry: dict[str, Any] = {
            "prompt_id": prompt_id,
            "activation_visible_rate": statistics.mean(metric_lists["activation_visible_rate"]),
            "top1_changed_rate": statistics.mean(metric_lists["top1_changed_rate"]),
            "visible_removed_mass_ratio": statistics.mean(metric_lists["visible_removed_mass_ratio"]),
            "eligible_token_count": statistics.mean(metric_lists["eligible_token_count"]),
        }
        for metric_name in delta_metrics:
            if metric_name not in condition_metrics or metric_name not in baseline_metrics:
                continue
            entry[f"delta_{metric_name}"] = float(condition_metrics[metric_name]) - float(
                baseline_metrics[metric_name]
            )

        per_condition_entries[condition].append(entry)

    report: dict[str, Any] = {}
    for condition, entries in sorted(per_condition_entries.items()):
        bucketed_metrics: dict[str, Any] = {}
        for bucket_metric in ["activation_visible_rate", "visible_removed_mass_ratio"]:
            buckets = _bucket_prompt_entries(entries, key=bucket_metric)
            if not buckets:
                continue

            bucketed_metrics[bucket_metric] = {}
            for bucket_name, bucket_entries in buckets.items():
                delta_summary: dict[str, Any] = {}
                for metric_name in delta_metrics:
                    delta_key = f"delta_{metric_name}"
                    values = [float(entry[delta_key]) for entry in bucket_entries if delta_key in entry]
                    if values:
                        delta_summary[metric_name] = _mean_ci95(values)

                bucketed_metrics[bucket_metric][bucket_name] = {
                    "count": len(bucket_entries),
                    "bucket_metric_mean": statistics.mean(
                        float(entry[bucket_metric]) for entry in bucket_entries
                    ),
                    "delta_metrics": delta_summary,
                }

        if bucketed_metrics:
            report[condition] = bucketed_metrics

    return report


def _render_activation_conditioned_report(report: dict[str, Any]) -> str:
    lines = ["# Activation-Conditioned Deltas", ""]
    if not report:
        lines.append("No activation-conditioned report was available.")
        lines.append("")
        return "\n".join(lines)

    for condition, bucket_metrics in report.items():
        lines.append(f"## {condition}")
        lines.append("")
        for bucket_metric, buckets in bucket_metrics.items():
            all_metrics = []
            for bucket in buckets.values():
                for metric_name in bucket.get("delta_metrics", {}).keys():
                    if metric_name not in all_metrics:
                        all_metrics.append(metric_name)

            lines.append(f"### bucketed by {bucket_metric}")
            lines.append("")
            header = ["bucket", "n", "bucket_metric_mean", *[f"delta_{metric}" for metric in all_metrics]]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join("---" for _ in header) + " |")
            for bucket_name in ["low", "mid", "high"]:
                bucket = buckets.get(bucket_name)
                if bucket is None:
                    continue
                row = [
                    bucket_name,
                    str(bucket["count"]),
                    f"{bucket['bucket_metric_mean']:.4f}",
                ]
                for metric_name in all_metrics:
                    stat = bucket["delta_metrics"].get(metric_name)
                    if stat is None:
                        row.append("n/a")
                    else:
                        row.append(f"{stat['mean']:.4f} ± {stat['ci95']:.4f}")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    return "\n".join(lines)


def _run_token_trace_diagnostics(
    client: WebUIClient,
    config: ExperimentConfig,
    records: list[dict[str, Any]],
    run_dir: Path,
) -> Path | None:
    if isinstance(client, LlamaServerClient):
        print("[WARN] Skipping token-trace diagnostics (requires webui logits endpoint)")
        return None
    if config.diagnostics.trace_tokens <= 0:
        return None

    condition_map = {condition.name: condition for condition in config.conditions}
    per_prompt_counts: dict[tuple[str, str], int] = defaultdict(int)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for record in records:
        condition = condition_map.get(str(record["condition"]))
        if condition is None or condition.runner not in {"api", "api_completion"}:
            continue
        if float(condition.params.get("xtc_probability", 0.0)) <= 0.0:
            continue

        key = (condition.name, str(record["prompt_id"]))
        if per_prompt_counts[key] >= config.diagnostics.trace_samples_per_prompt:
            continue
        per_prompt_counts[key] += 1

        payload = dict(record["request"])
        payload["messages"] = list(record["messages"])
        try:
            prompt_string = _payload_prompt_string(client, payload, condition.runner)
            token_ids = client.encode(str(record["output"]))
            start_token = max(0, config.diagnostics.trace_start_token)
            token_ids = token_ids[start_token : start_token + config.diagnostics.trace_tokens]
            token_texts = [client.decode([token_id]) for token_id in token_ids]
        except WebUIError as exc:
            errors.append(
                {
                    "condition": condition.name,
                    "prompt_id": record["prompt_id"],
                    "sample_index": record["sample_index"],
                    "stage": "token_trace_setup",
                    "error": str(exc),
                }
            )
            continue

        prefix = ""
        start_token = max(0, config.diagnostics.trace_start_token)
        for token_offset, actual_token in enumerate(token_texts):
            token_position = start_token + token_offset
            try:
                pre_xtc_request = dict(record["request"])
                pre_xtc_request["xtc_probability"] = 0.0
                pre_xtc_logits = client.logits(
                    {
                        "prompt": prompt_string + prefix,
                        "use_samplers": True,
                        "top_logits": config.diagnostics.top_logits,
                        **pre_xtc_request,
                    }
                )

                forced_request = dict(record["request"])
                forced_request["xtc_probability"] = 1.0
                forced_logits = client.logits(
                    {
                        "prompt": prompt_string + prefix,
                        "use_samplers": True,
                        "top_logits": config.diagnostics.top_logits,
                        **forced_request,
                    }
                )
            except WebUIError as exc:
                errors.append(
                    {
                        "condition": condition.name,
                        "prompt_id": record["prompt_id"],
                        "sample_index": record["sample_index"],
                        "token_position": token_position,
                        "stage": "token_trace_logits",
                        "error": str(exc),
                    }
                )
                break

            rows.append(
                {
                    "condition": condition.name,
                    "prompt_id": record["prompt_id"],
                    "sample_index": record["sample_index"],
                    "token_position": token_position,
                    **_analyze_xtc_visible_logits(
                        raw_logits=pre_xtc_logits,
                        sampled_logits=forced_logits,
                        threshold=float(condition.params.get("xtc_threshold", 0.1)),
                        actual_token=actual_token,
                    ),
                }
            )
            prefix += actual_token

    if not rows:
        if errors:
            _json_dump(run_dir / "token_trace_xtc_errors.json", errors)
        return None

    trace_path = run_dir / "token_trace_xtc.jsonl"
    _write_jsonl(trace_path, rows)
    summary = _summarize_token_trace_rows(rows)
    _json_dump(run_dir / "token_trace_xtc_summary.json", summary)
    (run_dir / "token_trace_xtc_summary.md").write_text(
        _render_token_trace_summary(summary),
        encoding="utf-8",
    )
    position_summary = _build_token_position_summary(rows)
    _json_dump(run_dir / "token_trace_by_position.json", position_summary)
    (run_dir / "token_trace_by_position.md").write_text(
        _render_token_position_summary(position_summary),
        encoding="utf-8",
    )
    if errors:
        _json_dump(run_dir / "token_trace_xtc_errors.json", errors)
    return trace_path


def execute_experiment(
    client: WebUIClient,
    config: ExperimentConfig,
    suite: PromptSuite,
) -> RunArtifacts:
    run_dir = _make_run_dir(config)
    active_model = _ensure_model_loaded(client, config)
    manifest = {
        "config": config.serializable(),
        "prompt_suite": {
            "name": suite.name,
            "description": suite.description,
            "source_path": str(suite.source_path),
            "prompt_count": len(suite.prompts),
        },
        "active_model": active_model,
        "started_at": datetime.now().isoformat(),
    }
    _json_dump(run_dir / "manifest.json", manifest)
    print(f"[DEBUG] Manifest written to {run_dir}", flush=True)

    # Stream records to JSONL incrementally to avoid OOM on large experiments
    generations_path = run_dir / "generations.jsonl"
    _total = len(config.conditions) * len(suite.prompts) * config.samples_per_prompt
    _done = 0
    with open(generations_path, "w", encoding="utf-8") as _gen_fh:
        for condition in config.conditions:
            print(f"[DEBUG] Starting condition: {condition.name}", flush=True)
            for prompt_index, prompt_case in enumerate(suite.prompts):
                for sample_index in range(config.samples_per_prompt):
                    seed = _prompt_seed(config, prompt_index, sample_index)
                    payload = _build_request(config, prompt_case, condition.params, seed)
                    if _done == 0:
                        print(f"[DEBUG] First request: cond={condition.name} prompt={prompt_case.id} seed={seed}", flush=True)
                    sys.stdout.write(f"[TRACE] req {_done+1}/{_total}\n")
                    sys.stdout.flush()
                    started = time.perf_counter()
                    output, finish_reason, usage, request_backend = _execute_single_request(
                        client=client,
                        payload=payload,
                        condition_runner=condition.runner,
                        custom_sampler=condition.custom_sampler,
                        seed=seed,
                    )
                    elapsed = time.perf_counter() - started
                    _done += 1
                    if _done <= 3 or _done % 10 == 0:
                        print(f"[DEBUG] {_done}/{_total} done ({elapsed:.1f}s): {condition.name}/{prompt_case.id}[{sample_index}]", flush=True)
                    evaluation = evaluate_output(prompt_case, output)

                    record = {
                        "condition": condition.name,
                        "runner": condition.runner,
                        "request_backend": request_backend,
                        "prompt_id": prompt_case.id,
                        "prompt_preview": prompt_case.prompt_preview(),
                        "sample_index": sample_index,
                        "seed": seed,
                        "tags": prompt_case.tags,
                        "request": _request_without_messages(payload),
                        "messages": prompt_case.resolved_messages(),
                        "output": output,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "elapsed_seconds": elapsed,
                        "evaluation": evaluation,
                    }
                    _gen_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    _gen_fh.flush()

                    if config.pause_between_requests_s > 0:
                        time.sleep(config.pause_between_requests_s)

    # Reload records for analysis (reads from disk instead of holding all in memory)
    records: list[dict[str, Any]] = []
    with open(generations_path, "r", encoding="utf-8") as _gen_fh:
        for line in _gen_fh:
            if line.strip():
                records.append(json.loads(line))

    semantic_enabled = config.semantic.enabled
    embeddings_by_index: dict[int, list[float]] = {}
    semantic_error: str | None = None
    if semantic_enabled:
        try:
            embeddings_by_index = _fetch_embeddings_for_records(client, config, records)
        except Exception as exc:
            semantic_error = str(exc)

    if semantic_error:
        manifest["semantic_metrics"] = {
            "enabled": False,
            "error": semantic_error,
        }
    elif semantic_enabled:
        manifest["semantic_metrics"] = {
            "enabled": True,
            "embedding_count": len(embeddings_by_index),
        }
    _json_dump(run_dir / "manifest.json", manifest)

    prompt_metrics_rows, condition_summary = _group_prompt_metrics(
        records,
        embeddings_by_index=embeddings_by_index,
        cluster_similarity_threshold=config.semantic.cluster_similarity_threshold,
    )
    prompt_metrics_path = run_dir / "prompt_metrics.csv"
    _write_prompt_metrics_csv(prompt_metrics_path, prompt_metrics_rows)

    summary_json_path = run_dir / "condition_summary.json"
    _json_dump(summary_json_path, condition_summary)

    summary_markdown_path = run_dir / "condition_summary.md"
    summary_markdown_path.write_text(_render_markdown_summary(condition_summary), encoding="utf-8")

    analysis_warnings: dict[str, str] = {}
    diagnostics_path: Path | None = None
    token_trace_path: Path | None = None
    try:
        diagnostics_path = _run_first_token_diagnostics(client, config, suite, run_dir)
    except Exception as exc:
        analysis_warnings["first_token_diagnostics"] = str(exc)

    try:
        token_trace_path = _run_token_trace_diagnostics(client, config, records, run_dir)
    except Exception as exc:
        analysis_warnings["token_trace_diagnostics"] = str(exc)

    if analysis_warnings:
        manifest["analysis_warnings"] = analysis_warnings
        _json_dump(run_dir / "manifest.json", manifest)
    token_position_summary_path = (
        run_dir / "token_trace_by_position.md"
        if (run_dir / "token_trace_by_position.md").exists()
        else None
    )

    requested_stats_metrics = config.analysis.significance_metrics or []
    pairwise_stats = build_pairwise_metric_stats(
        prompt_metrics_rows,
        baseline_condition=config.analysis.baseline_condition,
        metrics=requested_stats_metrics if requested_stats_metrics else None,
        bootstrap_trials=config.analysis.bootstrap_trials,
        permutation_trials=config.analysis.permutation_trials,
    )
    pairwise_stats_path: Path | None = None
    if pairwise_stats:
        pairwise_stats_path = run_dir / "pairwise_comparisons.json"
        _json_dump(pairwise_stats_path, pairwise_stats)
        (run_dir / "pairwise_comparisons.md").write_text(
            render_pairwise_stats_markdown(
                pairwise_stats,
                baseline_condition=config.analysis.baseline_condition,
            ),
            encoding="utf-8",
        )

    tag_summary = _build_tag_summary(prompt_metrics_rows)
    tag_summary_path: Path | None = None
    if tag_summary:
        tag_summary_path = run_dir / "tag_summary.json"
        _json_dump(tag_summary_path, tag_summary)
        (run_dir / "tag_summary.md").write_text(
            _render_tag_summary(tag_summary),
            encoding="utf-8",
        )

    tag_pairwise_stats = _build_tag_pairwise_stats(
        prompt_metrics_rows,
        baseline_condition=config.analysis.baseline_condition,
        metrics=requested_stats_metrics if requested_stats_metrics else None,
        bootstrap_trials=config.analysis.bootstrap_trials,
        permutation_trials=config.analysis.permutation_trials,
    )
    tag_pairwise_stats_path: Path | None = None
    if tag_pairwise_stats:
        tag_pairwise_stats_path = run_dir / "tag_pairwise_comparisons.json"
        _json_dump(tag_pairwise_stats_path, tag_pairwise_stats)
        (run_dir / "tag_pairwise_comparisons.md").write_text(
            _render_tag_pairwise_stats(
                tag_pairwise_stats,
                baseline_condition=config.analysis.baseline_condition,
            ),
            encoding="utf-8",
        )

    frontier_report = build_frontier_report(condition_summary, config.analysis.frontiers)
    frontier_path: Path | None = None
    if frontier_report:
        frontier_path = run_dir / "pareto_frontiers.json"
        _json_dump(frontier_path, frontier_report)
        (run_dir / "pareto_frontiers.md").write_text(
            render_frontier_markdown(frontier_report),
            encoding="utf-8",
        )

    activation_analysis_path: Path | None = None
    if token_trace_path is not None:
        token_trace_rows = _read_jsonl(token_trace_path)
        activation_report = _build_activation_conditioned_report(
            prompt_metrics_rows,
            token_trace_rows,
            baseline_condition=config.analysis.baseline_condition,
        )
        if activation_report:
            activation_analysis_path = run_dir / "activation_conditioned_deltas.json"
            _json_dump(activation_analysis_path, activation_report)
            (run_dir / "activation_conditioned_deltas.md").write_text(
                _render_activation_conditioned_report(activation_report),
                encoding="utf-8",
            )

    human_eval_csv_path: Path | None = None
    human_eval_pairs = list(config.human_eval_pairs)
    if not human_eval_pairs and len(config.conditions) >= 2:
        human_eval_pairs = [
            HumanEvalPair(
                left=config.conditions[0].name,
                right=config.conditions[1].name,
            )
        ]

    human_eval_outputs: list[str] = []
    for index, pair in enumerate(human_eval_pairs):
        csv_path = _build_human_eval_pack(
            run_dir,
            records,
            pair.left,
            pair.right,
        )
        if csv_path is not None:
            human_eval_outputs.append(str(csv_path))
            if index == 0:
                human_eval_csv_path = csv_path

    if human_eval_outputs:
        _json_dump(run_dir / "human_eval_packs.json", {"paths": human_eval_outputs})

    return RunArtifacts(
        run_dir=run_dir,
        generations_path=generations_path,
        prompt_metrics_path=prompt_metrics_path,
        summary_json_path=summary_json_path,
        summary_markdown_path=summary_markdown_path,
        pairwise_stats_path=pairwise_stats_path,
        frontier_path=frontier_path,
        human_eval_csv_path=human_eval_csv_path,
        diagnostics_path=diagnostics_path,
        token_trace_path=token_trace_path,
        tag_summary_path=tag_summary_path,
        tag_pairwise_stats_path=tag_pairwise_stats_path,
        token_position_summary_path=token_position_summary_path,
        activation_analysis_path=activation_analysis_path,
    )


def _resolve_llama_server_base(config: ExperimentConfig) -> str:
    """Resolve the llama-server API base URL, with auto-detection."""
    api_base = config.api_base
    if api_base not in ("http://127.0.0.1:5005", "auto"):
        return api_base

    detected_port = detect_llama_server_port()
    if detected_port is not None:
        url = f"http://127.0.0.1:{detected_port}"
        print(f"[INFO] Auto-detected llama-server at {url}")
        return url

    # llama-server not running — try loading the model through webui first
    print("[INFO] No llama-server detected. Attempting to load model via webui...")
    webui = WebUIClient("http://127.0.0.1:5005", timeout_seconds=config.client_timeout_seconds)
    try:
        webui.load_model(
            config.model_name,
            args=config.load_args or None,
            settings=config.load_settings or None,
        )
    except WebUIError as exc:
        raise RuntimeError(
            f"Could not auto-detect llama-server port and webui model load failed: {exc}. "
            "Set api_base explicitly or start llama-server manually."
        ) from exc

    # Wait for llama-server to come up after model load
    import time as _time
    for _ in range(10):
        _time.sleep(2)
        detected_port = detect_llama_server_port()
        if detected_port is not None:
            url = f"http://127.0.0.1:{detected_port}"
            print(f"[INFO] Auto-detected llama-server at {url} (after model load)")
            return url

    raise RuntimeError(
        "Loaded model via webui but could not detect llama-server port. "
        "Set api_base explicitly."
    )


def run_experiment(config: ExperimentConfig) -> RunArtifacts:
    if config.api_mode == "llama_server":
        api_base = _resolve_llama_server_base(config)
        client: WebUIClient = LlamaServerClient(
            api_base, timeout_seconds=config.client_timeout_seconds
        )
    else:
        client = WebUIClient(
            config.api_base,
            timeout_seconds=config.client_timeout_seconds,
        )
    suite = load_prompt_suite(config.prompt_suite_path, prompt_limit=config.prompt_limit)
    return execute_experiment(client, config, suite)
