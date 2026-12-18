from __future__ import annotations

import argparse
import sys
from pathlib import Path

from xtc_lab.config import (
    AnalysisConfig,
    Condition,
    DiagnosticsConfig,
    ExperimentConfig,
    HumanEvalPair,
    SemanticConfig,
    load_experiment_config,
)
from xtc_lab.human_eval import render_human_eval_summary_markdown, summarize_human_eval
from xtc_lab.llm_judge import cli_main as llm_judge_cli_main
from xtc_lab.llm_judge_agree import main as llm_judge_agree_main
from xtc_lab.runner import run_experiment


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_load_args() -> dict[str, object]:
    return {
        "gpu_layers": 63,
        "ctx_size": 8192,
        "threads": 0,
        "threads_batch": 0,
        "batch_size": 256,
        "cache_type": "q4_0",
    }


def build_smoke_config(args: argparse.Namespace) -> ExperimentConfig:
    root = _project_root()
    return ExperimentConfig(
        name="smoke_baseline_vs_xtc",
        description="Quick local sanity check for baseline vs XTC",
        api_base=args.api_base,
        model_name=args.model,
        prompt_suite_path=root / "prompt_suites" / "creative_v1.yaml",
        conditions=[
            Condition(
                name="baseline",
                params={
                    "xtc_probability": 0.0,
                    "xtc_threshold": 0.1,
                },
            ),
            Condition(
                name="xtc_medium",
                params={
                    "xtc_probability": 0.5,
                    "xtc_threshold": 0.1,
                },
            ),
        ],
        load_args=_default_load_args(),
        generation_defaults={
            "max_tokens": 96,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.02,
            "stream": False,
            "enable_thinking": False,
        },
        samples_per_prompt=args.samples_per_prompt,
        seed_start=100,
        prompt_seed_stride=1000,
        output_root=(Path(args.output_root).resolve() if args.output_root else root / "runs"),
        prompt_limit=args.prompt_limit,
        diagnostics=DiagnosticsConfig(
            first_token_xtc=bool(args.first_token_diagnostics),
            top_logits=50,
            trace_tokens=8 if args.first_token_diagnostics else 0,
            trace_samples_per_prompt=1,
        ),
        semantic=SemanticConfig(enabled=False),
        analysis=AnalysisConfig(baseline_condition="baseline"),
        human_eval_pairs=[HumanEvalPair(left="baseline", right="xtc_medium")],
    )


def main(argv: list[str] | None = None) -> int:
    # Route subcommands that take their own argparse config through a
    # pre-pass so argparse here does not eat their --flags.
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] == "judge":
        return llm_judge_cli_main(raw[1:])
    if raw and raw[0] == "judge-agree":
        return llm_judge_agree_main(raw[1:])

    parser = argparse.ArgumentParser(description="Local XTC experiment harness")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a config-defined experiment")
    run_parser.add_argument("config", help="Path to a YAML config file")

    human_eval_parser = subparsers.add_parser(
        "human-eval-summary",
        help="Summarize one or more filled human-eval CSV files",
    )
    human_eval_parser.add_argument(
        "inputs",
        nargs="+",
        help="CSV files or directories containing filled human-eval CSVs",
    )
    human_eval_parser.add_argument(
        "--output-dir",
        default="",
        help="Optional directory for writing human_eval_summary.{json,md}",
    )

    smoke_parser = subparsers.add_parser("smoke", help="Run a short baseline vs XTC sanity check")
    smoke_parser.add_argument("--api-base", default="http://127.0.0.1:5005")
    smoke_parser.add_argument("--model", required=True)
    smoke_parser.add_argument("--samples-per-prompt", type=int, default=2)
    smoke_parser.add_argument("--prompt-limit", type=int, default=2)
    smoke_parser.add_argument("--output-root", default="")
    smoke_parser.add_argument(
        "--first-token-diagnostics",
        action="store_true",
        help="Run visible-logits first-token diagnostics after the smoke generation pass",
    )

    args = parser.parse_args(argv)

    if args.command == "human-eval-summary":
        input_paths = [Path(value).resolve() for value in args.inputs]
        summary = summarize_human_eval(input_paths)
        markdown = render_human_eval_summary_markdown(summary)
        if args.output_dir:
            output_dir = Path(args.output_dir).resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "human_eval_summary.json").write_text(
                __import__("json").dumps(summary, indent=2),
                encoding="utf-8",
            )
            (output_dir / "human_eval_summary.md").write_text(markdown, encoding="utf-8")
            print(f"Human eval summary JSON: {output_dir / 'human_eval_summary.json'}")
            print(f"Human eval summary Markdown: {output_dir / 'human_eval_summary.md'}")
        else:
            print(markdown)
        return 0

    if args.command == "run":
        config = load_experiment_config(Path(args.config).resolve())
    else:
        config = build_smoke_config(args)

    artifacts = run_experiment(config)
    print(f"Run complete: {artifacts.run_dir}")
    print(f"Summary: {artifacts.summary_markdown_path}")
    if artifacts.pairwise_stats_path:
        print(f"Pairwise stats: {artifacts.pairwise_stats_path}")
    if artifacts.frontier_path:
        print(f"Pareto frontiers: {artifacts.frontier_path}")
    if artifacts.human_eval_csv_path:
        print(f"Human eval pack: {artifacts.human_eval_csv_path}")
    if artifacts.diagnostics_path:
        print(f"Diagnostics: {artifacts.diagnostics_path}")
    if artifacts.token_trace_path:
        print(f"Token trace: {artifacts.token_trace_path}")
    if artifacts.tag_summary_path:
        print(f"Tag summary: {artifacts.tag_summary_path}")
    if artifacts.tag_pairwise_stats_path:
        print(f"Tag pairwise stats: {artifacts.tag_pairwise_stats_path}")
    if artifacts.token_position_summary_path:
        print(f"Token position summary: {artifacts.token_position_summary_path}")
    if artifacts.activation_analysis_path:
        print(f"Activation analysis: {artifacts.activation_analysis_path}")

    return 0
