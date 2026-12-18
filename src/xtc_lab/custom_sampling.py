from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from xtc_lab.api import WebUIClient, WebUIError


SPECIAL_STOP_TOKENS = {"<eos>", "</s>"}
PROTECTED_XTC_TOKENS = {"\n", "\n\n", "<eos>", "</s>"}


@dataclass
class CustomGenerationResult:
    output: str
    finish_reason: str
    usage: dict[str, int]
    request_backend: str


def _normalize_prob_items(items: list[tuple[str, float]]) -> list[tuple[str, float]]:
    total = sum(probability for _, probability in items)
    if total <= 0.0:
        return items

    return [(token, probability / total) for token, probability in items]


def _sample_token(
    items: list[tuple[str, float]],
    rng: random.Random,
) -> str:
    threshold = rng.random()
    cumulative = 0.0
    for token, probability in items:
        cumulative += probability
        if threshold <= cumulative:
            return token

    return items[-1][0]


def _apply_xtc_variant(
    items: list[tuple[str, float]],
    threshold: float,
    probability: float,
    variant: str,
    rng: random.Random,
) -> list[tuple[str, float]]:
    if probability <= 0.0 or rng.random() >= probability:
        return items

    eligible_indices = [
        index
        for index, (_, token_probability) in enumerate(items)
        if token_probability >= threshold
    ]
    if len(eligible_indices) < 2:
        return items

    if variant == "keep_least":
        keep_index = eligible_indices[-1]
        removed_indices = {index for index in eligible_indices if index != keep_index}
    elif variant == "keep_second":
        keep_index = eligible_indices[1]
        removed_indices = {index for index in eligible_indices if index != keep_index}
    elif variant == "keep_random":
        keep_index = rng.choice(eligible_indices)
        removed_indices = {index for index in eligible_indices if index != keep_index}
    elif variant == "drop_top1_only":
        removed_indices = {eligible_indices[0]}
    else:
        raise ValueError(f"Unsupported xtc_variant: {variant}")

    if any(items[index][0] in PROTECTED_XTC_TOKENS for index in removed_indices):
        return items

    survivors = [
        (token, token_probability)
        for index, (token, token_probability) in enumerate(items)
        if index not in removed_indices
    ]
    return _normalize_prob_items(survivors)


def _trim_stop_sequences(text: str, stop: str | list[str] | None) -> tuple[str, bool]:
    if not stop:
        return text, False

    stop_strings = [stop] if isinstance(stop, str) else list(stop)
    for stop_string in stop_strings:
        if not stop_string:
            continue

        index = text.find(stop_string)
        if index != -1:
            return text[:index], True

    return text, False


def generate_with_custom_xtc_variant(
    client: WebUIClient,
    payload: dict[str, Any],
    seed: int,
    custom_sampler: dict[str, Any],
) -> CustomGenerationResult:
    variant = str(custom_sampler.get("xtc_variant", "keep_least"))
    top_logits = int(custom_sampler.get("top_logits", 256))
    max_tokens = int(payload.get("max_tokens", 128))

    prompt_string = client.chat_prompt(payload)
    base_request = {key: value for key, value in payload.items() if key != "messages"}
    base_request["xtc_probability"] = 0.0

    rng = random.Random(seed)
    current_prompt = prompt_string
    output = ""
    finish_reason = "length"
    completion_tokens = 0
    prompt_tokens = len(client.encode(prompt_string))

    for _ in range(max_tokens):
        try:
            logits = client.logits(
                {
                    "prompt": current_prompt,
                    "use_samplers": True,
                    "top_logits": top_logits,
                    **base_request,
                }
            )
        except WebUIError:
            finish_reason = "error"
            break
        items = _normalize_prob_items(list(logits.items()))
        if not items:
            finish_reason = "stop"
            break

        transformed = _apply_xtc_variant(
            items=items,
            threshold=float(payload.get("xtc_threshold", 0.1)),
            probability=float(payload.get("xtc_probability", 0.0)),
            variant=variant,
            rng=rng,
        )
        if not transformed:
            finish_reason = "stop"
            break

        sampled_token = _sample_token(transformed, rng)
        if sampled_token in SPECIAL_STOP_TOKENS:
            finish_reason = "stop"
            break

        output += sampled_token
        current_prompt += sampled_token
        completion_tokens += 1

        output, hit_stop = _trim_stop_sequences(output, payload.get("stop"))
        if hit_stop:
            finish_reason = "stop"
            break

    return CustomGenerationResult(
        output=output,
        finish_reason=finish_reason,
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        request_backend=f"custom_xtc_variant:{variant}",
    )
