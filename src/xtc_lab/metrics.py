from __future__ import annotations

import gzip
import lzma
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return []

    return [tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]


def unique_rate(texts: list[str]) -> float:
    if not texts:
        return 0.0

    normalized = [normalize_text(text) for text in texts]
    return len(set(normalized)) / len(normalized)


def distinct_n(texts: list[str], n: int) -> float:
    grams: list[tuple[str, ...]] = []
    for text in texts:
        grams.extend(ngrams(tokenize(text), n))

    if not grams:
        return 0.0

    return len(set(grams)) / len(grams)


def ngram_diversity_score(texts: list[str], num_n: int = 4) -> float:
    corpus_tokens = tokenize(" ".join(texts))
    if not corpus_tokens:
        return 0.0

    score = 0.0
    for n in range(1, num_n + 1):
        grams = ngrams(corpus_tokens, n)
        if not grams:
            continue
        score += len(set(grams)) / len(grams)

    return score


def _modified_precision(
    hypothesis: list[str],
    references: list[list[str]],
    n: int,
) -> float:
    hyp_ngrams = Counter(ngrams(hypothesis, n))
    if not hyp_ngrams:
        return 0.0

    reference_caps: Counter[tuple[str, ...]] = Counter()
    for reference in references:
        reference_counts = Counter(ngrams(reference, n))
        for gram, count in reference_counts.items():
            reference_caps[gram] = max(reference_caps[gram], count)

    overlap = 0
    for gram, count in hyp_ngrams.items():
        overlap += min(count, reference_caps.get(gram, 0))

    return overlap / sum(hyp_ngrams.values())


def bleu_score(
    hypothesis: list[str],
    references: list[list[str]],
    max_n: int = 4,
) -> float:
    if not hypothesis or not references:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        precision = _modified_precision(hypothesis, references, n)
        precisions.append(max(precision, 1e-9))

    reference_lengths = [len(reference) for reference in references]
    closest_length = min(reference_lengths, key=lambda value: (abs(value - len(hypothesis)), value))

    if len(hypothesis) > closest_length:
        brevity_penalty = 1.0
    elif len(hypothesis) == 0:
        brevity_penalty = 0.0
    else:
        brevity_penalty = math.exp(1 - (closest_length / len(hypothesis)))

    return brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / max_n)


def self_bleu(texts: list[str], max_n: int = 4) -> float:
    if len(texts) < 2:
        return 0.0

    tokenized = [tokenize(text) for text in texts]
    scores = []
    for index, hypothesis in enumerate(tokenized):
        references = [tokens for ref_index, tokens in enumerate(tokenized) if ref_index != index]
        scores.append(bleu_score(hypothesis, references, max_n=max_n))

    return mean(scores)


def mean_pairwise_bleu(texts: list[str], max_n: int = 4) -> float:
    if len(texts) < 2:
        return 0.0

    tokenized = [tokenize(text) for text in texts]
    scores = []
    for left_index, left in enumerate(tokenized):
        for right_index, right in enumerate(tokenized):
            if left_index == right_index:
                continue
            scores.append(bleu_score(left, [right], max_n=max_n))

    return mean(scores) if scores else 0.0


def _lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0

    prev = [0] * (len(right) + 1)
    curr = [0] * (len(right) + 1)
    for left_token in left:
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                curr[index] = prev[index - 1] + 1
            else:
                curr[index] = max(curr[index - 1], prev[index])

        prev, curr = curr, [0] * (len(right) + 1)

    return prev[-1]


def rouge_l_f1(left_text: str, right_text: str) -> float:
    left = tokenize(left_text)
    right = tokenize(right_text)
    if not left or not right:
        return 0.0

    lcs = _lcs_length(left, right)
    precision = lcs / len(left)
    recall = lcs / len(right)
    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def mean_pairwise_rouge_l(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0

    scores = [rouge_l_f1(left, right) for left, right in combinations(texts, 2)]
    return mean(scores)


def compression_ratio(texts: list[str], algorithm: str = "gzip") -> float:
    payload = " ".join(texts).encode("utf-8")
    if not payload:
        return 0.0

    if algorithm == "gzip":
        compressed = gzip.compress(payload)
    elif algorithm == "xz":
        compressed = lzma.compress(payload)
    else:
        raise ValueError(f"Unsupported compression algorithm: {algorithm}")

    if not compressed:
        return 0.0

    return len(payload) / len(compressed)


def jaccard_ngram(left_text: str, right_text: str, n: int = 2) -> float:
    left = set(ngrams(tokenize(left_text), n))
    right = set(ngrams(tokenize(right_text), n))
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0

    return len(left & right) / len(left | right)


def mean_pairwise_jaccard(texts: list[str], n: int = 2) -> float:
    if len(texts) < 2:
        return 0.0

    scores = [jaccard_ngram(left, right, n=n) for left, right in combinations(texts, 2)]
    return mean(scores)


def repeat_ngram_rate(text: str, n: int = 3) -> float:
    grams = ngrams(tokenize(text), n)
    if not grams:
        return 0.0

    counts = Counter(grams)
    repeats = sum(count - 1 for count in counts.values() if count > 1)
    return repeats / len(grams)


def self_repetition_score(texts: list[str], n: int = 4) -> float:
    if not texts:
        return 0.0

    document_ngrams = [set(ngrams(tokenize(text), n)) for text in texts]
    corpus_counts = Counter(gram for grams in document_ngrams for gram in grams)
    if not corpus_counts:
        return 0.0

    total = 0.0
    for grams in document_ngrams:
        repeated_elsewhere = sum(corpus_counts[gram] for gram in grams) - len(grams)
        total += math.log(repeated_elsewhere + 1.0)

    return total / len(texts)


def duplicate_sentence_rate(text: str) -> float:
    raw_sentences = [segment.strip() for segment in SENTENCE_SPLIT_PATTERN.split(text) if segment.strip()]
    if len(raw_sentences) < 2:
        return 0.0

    normalized = [normalize_text(sentence) for sentence in raw_sentences]
    seen: set[str] = set()
    duplicates = 0
    for sentence in normalized:
        if sentence in seen:
            duplicates += 1
        seen.add(sentence)

    return duplicates / len(normalized)


def max_token_run(text: str) -> int:
    tokens = tokenize(text)
    if not tokens:
        return 0

    best = 1
    current = 1
    for index in range(1, len(tokens)):
        if tokens[index] == tokens[index - 1]:
            current += 1
            best = max(best, current)
        else:
            current = 1

    return best


def _is_template_candidate(gram: tuple[str, ...]) -> bool:
    alpha_tokens = sum(1 for token in gram if any(char.isalpha() for char in token))
    return alpha_tokens >= max(2, len(gram) // 2)


def extract_literal_templates(
    texts: list[str],
    min_n: int = 4,
    max_n: int = 5,
    min_doc_count: int = 2,
    max_templates: int = 100,
) -> dict[int, set[tuple[str, ...]]]:
    if not texts:
        return {}

    doc_frequency: Counter[tuple[str, ...]] = Counter()
    corpus_frequency: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        tokens = tokenize(text)
        seen: set[tuple[str, ...]] = set()
        for n in range(min_n, max_n + 1):
            grams = ngrams(tokens, n)
            seen.update(grams)
            corpus_frequency.update(grams)
        for gram in seen:
            doc_frequency[gram] += 1

    ranked = [
        gram
        for gram, count in doc_frequency.items()
        if count >= min_doc_count and _is_template_candidate(gram)
    ]
    ranked.sort(
        key=lambda gram: (
            -len(gram),
            -doc_frequency[gram],
            -corpus_frequency[gram],
            gram,
        )
    )

    templates: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    for gram in ranked[:max_templates]:
        templates[len(gram)].add(gram)

    return dict(templates)


def _template_matches(
    tokens: list[str],
    templates: dict[int, set[tuple[str, ...]]],
) -> tuple[int, bool]:
    occurrences = 0
    has_match = False
    for n, candidates in templates.items():
        if not candidates:
            continue
        for gram in ngrams(tokens, n):
            if gram in candidates:
                occurrences += 1
                has_match = True

    return occurrences, has_match


def template_rate(
    texts: list[str],
    templates: dict[int, set[tuple[str, ...]]] | None = None,
) -> float:
    if not texts:
        return 0.0

    templates = templates or extract_literal_templates(texts)
    if not templates:
        return 0.0

    matched = 0
    for text in texts:
        _, has_match = _template_matches(tokenize(text), templates)
        if has_match:
            matched += 1

    return matched / len(texts)


def templates_per_token_scores(
    texts: list[str],
    templates: dict[int, set[tuple[str, ...]]] | None = None,
) -> list[float]:
    if not texts:
        return []

    templates = templates or extract_literal_templates(texts)
    if not templates:
        return [0.0 for _ in texts]

    scores: list[float] = []
    for text in texts:
        tokens = tokenize(text)
        if not tokens:
            scores.append(0.0)
            continue
        occurrences, _ = _template_matches(tokens, templates)
        scores.append(occurrences / len(tokens))

    return scores


def summarize_texts(texts: list[str]) -> dict[str, float]:
    token_lengths = [len(tokenize(text)) for text in texts]
    templates = extract_literal_templates(texts)
    template_scores = templates_per_token_scores(texts, templates=templates)

    return {
        "unique_rate": unique_rate(texts),
        "distinct_1": distinct_n(texts, 1),
        "distinct_2": distinct_n(texts, 2),
        "distinct_3": distinct_n(texts, 3),
        "ngram_diversity_3": ngram_diversity_score(texts, num_n=3),
        "ngram_diversity_4": ngram_diversity_score(texts, num_n=4),
        "compression_gzip": compression_ratio(texts, algorithm="gzip"),
        "compression_xz": compression_ratio(texts, algorithm="xz"),
        "self_bleu_4": self_bleu(texts, max_n=4),
        "homogenization_bleu": mean_pairwise_bleu(texts, max_n=4),
        "homogenization_rougel": mean_pairwise_rouge_l(texts),
        "pairwise_rouge_l": mean_pairwise_rouge_l(texts),
        "pairwise_jaccard_2": mean_pairwise_jaccard(texts, n=2),
        "mean_length_tokens": mean(token_lengths) if token_lengths else 0.0,
        "self_repetition": self_repetition_score(texts, n=4),
        "repeat_bigram_rate": mean(repeat_ngram_rate(text, 2) for text in texts) if texts else 0.0,
        "repeat_trigram_rate": mean(repeat_ngram_rate(text, 3) for text in texts) if texts else 0.0,
        "duplicate_sentence_rate": mean(duplicate_sentence_rate(text) for text in texts) if texts else 0.0,
        "template_rate": template_rate(texts, templates=templates),
        "templates_per_token": mean(template_scores) if template_scores else 0.0,
        "max_token_run": mean(max_token_run(text) for text in texts) if texts else 0.0,
    }


def _dot(left: list[float], right: list[float]) -> float:
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    left_norm = _norm(left)
    right_norm = _norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    return _dot(left, right) / (left_norm * right_norm)


def mean_pairwise_cosine_distance(embeddings: list[list[float]]) -> float:
    if len(embeddings) < 2:
        return 0.0

    distances = [1.0 - cosine_similarity(left, right) for left, right in combinations(embeddings, 2)]
    return mean(distances)


def remote_clique_score(embeddings: list[list[float]]) -> float:
    if len(embeddings) < 2:
        return 0.0

    row_means = []
    size = len(embeddings)
    for left in embeddings:
        row_total = 0.0
        for right in embeddings:
            row_total += 1.0 - cosine_similarity(left, right)
        row_means.append(row_total / size)

    return mean(row_means)


def chamfer_distance(embeddings: list[list[float]]) -> float:
    if len(embeddings) < 2:
        return 0.0

    nearest_distances = []
    for index, left in enumerate(embeddings):
        neighbors = [
            1.0 - cosine_similarity(left, right)
            for other_index, right in enumerate(embeddings)
            if other_index != index
        ]
        if neighbors:
            nearest_distances.append(min(neighbors))

    return mean(nearest_distances) if nearest_distances else 0.0


def semantic_cluster_counts(
    embeddings: list[list[float]],
    similarity_threshold: float = 0.85,
) -> list[int]:
    if not embeddings:
        return []

    clusters: list[list[list[float]]] = []
    for embedding in embeddings:
        assigned = False
        for cluster in clusters:
            if any(cosine_similarity(embedding, member) >= similarity_threshold for member in cluster):
                cluster.append(embedding)
                assigned = True
                break

        if not assigned:
            clusters.append([embedding])

    return [len(cluster) for cluster in clusters]


def entropy_from_counts(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0

    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue

        probability = count / total
        entropy -= probability * math.log(probability + 1e-12, 2)

    return max(0.0, entropy)


def summarize_embeddings(
    embeddings: list[list[float]],
    similarity_threshold: float = 0.85,
) -> dict[str, float]:
    cluster_counts = semantic_cluster_counts(
        embeddings,
        similarity_threshold=similarity_threshold,
    )

    return {
        "embedding_pairwise_cosine_distance": mean_pairwise_cosine_distance(embeddings),
        "remote_clique": remote_clique_score(embeddings),
        "chamfer_dist": chamfer_distance(embeddings),
        "semantic_cluster_count": float(len(cluster_counts)),
        "semantic_cluster_entropy": entropy_from_counts(cluster_counts),
    }
