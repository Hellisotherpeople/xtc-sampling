from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=yaml.SafeLoader)  # Force pure Python loader (CSafeLoader breaks sockets on macOS)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping at {path}")

    return data


def _resolve_path(base_dir: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate

    return (base_dir / candidate).resolve()


@dataclass
class PromptCase:
    id: str
    prompt: str | None = None
    messages: list[dict[str, Any]] | None = None
    tags: list[str] = field(default_factory=list)
    request_overrides: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prompt is None and self.messages is None:
            raise ValueError(f"Prompt case {self.id} must define either prompt or messages")

    def resolved_messages(self) -> list[dict[str, Any]]:
        if self.messages is not None:
            return self.messages

        return [{"role": "user", "content": self.prompt}]

    def prompt_preview(self) -> str:
        if self.prompt:
            return self.prompt

        parts: list[str] = []
        for message in self.resolved_messages():
            role = message.get("role", "user")
            content = message.get("content", "")
            if isinstance(content, str):
                parts.append(f"{role}: {content}")
                continue

            if isinstance(content, list):
                text_chunks = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_chunks.append(str(item.get("text", "")))

                parts.append(f"{role}: {' '.join(text_chunks)}")

        return "\n".join(parts)


@dataclass
class PromptSuite:
    name: str
    description: str
    prompts: list[PromptCase]
    source_path: Path


@dataclass
class Condition:
    name: str
    params: dict[str, Any]
    notes: str = ""
    runner: str = "api"
    custom_sampler: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagnosticsConfig:
    first_token_xtc: bool = False
    top_logits: int = 50
    trace_tokens: int = 0
    trace_samples_per_prompt: int = 1
    trace_start_token: int = 0


@dataclass
class SemanticConfig:
    enabled: bool = False
    batch_size: int = 32
    cluster_similarity_threshold: float = 0.85


@dataclass
class FrontierSpec:
    name: str
    x_metric: str
    y_metric: str
    x_goal: str = "higher"
    y_goal: str = "higher"


@dataclass
class AnalysisConfig:
    baseline_condition: str = "baseline"
    significance_metrics: list[str] = field(default_factory=list)
    bootstrap_trials: int = 2000
    permutation_trials: int = 5000
    frontiers: list[FrontierSpec] = field(default_factory=list)


@dataclass
class HumanEvalPair:
    left: str
    right: str
    label: str = ""


@dataclass
class ExperimentConfig:
    name: str
    description: str
    api_base: str
    model_name: str
    prompt_suite_path: Path
    conditions: list[Condition]
    client_timeout_seconds: float = 300.0
    load_args: dict[str, Any] = field(default_factory=dict)
    load_settings: dict[str, Any] = field(default_factory=dict)
    generation_defaults: dict[str, Any] = field(default_factory=dict)
    samples_per_prompt: int = 4
    seed_start: int = 1
    prompt_seed_stride: int = 1000
    output_root: Path | None = None
    prompt_limit: int | None = None
    pause_between_requests_s: float = 0.0
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    human_eval_pairs: list[HumanEvalPair] = field(default_factory=list)
    api_mode: str = "webui"
    source_path: Path | None = None

    def serializable(self) -> dict[str, Any]:
        data = asdict(self)
        data["prompt_suite_path"] = str(self.prompt_suite_path)
        data["output_root"] = str(self.output_root) if self.output_root else None
        data["source_path"] = str(self.source_path) if self.source_path else None
        data["api_mode"] = self.api_mode
        return data


def load_prompt_suite(path: Path, prompt_limit: int | None = None) -> PromptSuite:
    data = _load_yaml(path)
    prompt_entries = data.get("prompts", [])
    if not isinstance(prompt_entries, list) or not prompt_entries:
        raise ValueError(f"{path} must define a non-empty prompts list")

    prompts = [PromptCase(**entry) for entry in prompt_entries]
    if prompt_limit is not None:
        prompts = prompts[:prompt_limit]

    return PromptSuite(
        name=str(data.get("name", path.stem)),
        description=str(data.get("description", "")),
        prompts=prompts,
        source_path=path,
    )


def _load_human_eval_pairs(raw: Any) -> list[HumanEvalPair]:
    if not raw:
        return []

    if (
        isinstance(raw, list)
        and len(raw) == 2
        and all(isinstance(item, str) for item in raw)
    ):
        return [HumanEvalPair(left=str(raw[0]), right=str(raw[1]))]

    pairs: list[HumanEvalPair] = []
    if not isinstance(raw, list):
        raise ValueError("human_eval_pairs must be a list")

    for entry in raw:
        if isinstance(entry, dict):
            left = str(entry["left"])
            right = str(entry["right"])
            label = str(entry.get("label", ""))
            pairs.append(HumanEvalPair(left=left, right=right, label=label))
            continue

        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            pairs.append(HumanEvalPair(left=str(entry[0]), right=str(entry[1])))
            continue

        raise ValueError(f"Unsupported human_eval_pairs entry: {entry!r}")

    return pairs


def _load_conditions(raw: Any) -> list[Condition]:
    if not isinstance(raw, list):
        raise ValueError("conditions must be a list")

    conditions: list[Condition] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"Condition entries must be mappings, got: {entry!r}")

        item = dict(entry)
        conditions.append(
            Condition(
                name=str(item["name"]),
                params=dict(item.get("params", {})),
                notes=str(item.get("notes", "")),
                runner=str(item.get("runner", "api")),
                custom_sampler=dict(item.get("custom_sampler", {})),
            )
        )

    return conditions


def load_experiment_config(path: Path) -> ExperimentConfig:
    data = _load_yaml(path)
    base_dir = path.parent
    diagnostics_data = data.get("diagnostics", {})
    semantic_data = data.get("semantic", {})
    analysis_data = data.get("analysis", {})
    human_eval_pairs = data.get("human_eval_pairs", [])

    config = ExperimentConfig(
        name=str(data["name"]),
        description=str(data.get("description", "")),
        api_base=str(
            os.environ.get("XTC_API_BASE")
            or data.get("api_base", "http://127.0.0.1:5005")
        ),
        model_name=str(data["model_name"]),
        client_timeout_seconds=float(data.get("client_timeout_seconds", 300.0)),
        prompt_suite_path=_resolve_path(base_dir, str(data["prompt_suite"])),
        conditions=_load_conditions(data.get("conditions", [])),
        load_args=dict(data.get("load_args", {})),
        load_settings=dict(data.get("load_settings", {})),
        generation_defaults=dict(data.get("generation_defaults", {})),
        samples_per_prompt=int(data.get("samples_per_prompt", 4)),
        seed_start=int(data.get("seed_start", 1)),
        prompt_seed_stride=int(data.get("prompt_seed_stride", 1000)),
        output_root=(
            _resolve_path(base_dir, str(data["output_root"]))
            if "output_root" in data
            else None
        ),
        prompt_limit=int(data["prompt_limit"]) if "prompt_limit" in data else None,
        pause_between_requests_s=float(data.get("pause_between_requests_s", 0.0)),
        diagnostics=DiagnosticsConfig(
            first_token_xtc=bool(diagnostics_data.get("first_token_xtc", False)),
            top_logits=int(diagnostics_data.get("top_logits", 50)),
            trace_tokens=int(diagnostics_data.get("trace_tokens", 0)),
            trace_samples_per_prompt=int(diagnostics_data.get("trace_samples_per_prompt", 1)),
            trace_start_token=int(diagnostics_data.get("trace_start_token", 0)),
        ),
        semantic=SemanticConfig(
            enabled=bool(semantic_data.get("enabled", False)),
            batch_size=int(semantic_data.get("batch_size", 32)),
            cluster_similarity_threshold=float(
                semantic_data.get("cluster_similarity_threshold", 0.85)
            ),
        ),
        analysis=AnalysisConfig(
            baseline_condition=str(analysis_data.get("baseline_condition", "baseline")),
            significance_metrics=[
                str(item) for item in analysis_data.get("significance_metrics", [])
            ],
            bootstrap_trials=int(analysis_data.get("bootstrap_trials", 2000)),
            permutation_trials=int(analysis_data.get("permutation_trials", 5000)),
            frontiers=[
                FrontierSpec(
                    name=str(item["name"]),
                    x_metric=str(item["x_metric"]),
                    y_metric=str(item["y_metric"]),
                    x_goal=str(item.get("x_goal", "higher")),
                    y_goal=str(item.get("y_goal", "higher")),
                )
                for item in analysis_data.get("frontiers", [])
            ],
        ),
        human_eval_pairs=_load_human_eval_pairs(human_eval_pairs),
        api_mode=str(data.get("api_mode", "webui")),
        source_path=path.resolve(),
    )

    if not config.conditions:
        raise ValueError(f"{path} must define at least one condition")

    return config
