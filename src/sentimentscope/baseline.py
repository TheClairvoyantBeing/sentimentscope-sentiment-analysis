"""Classical TF-IDF + LogisticRegression baseline and error-bucket evaluation.

Provides a lightweight pure-stdlib implementation for deterministic offline CI
runs alongside an optional ``scikit-learn`` helper when the ``[baseline]`` extra
is installed.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")
NEGATION_TOKENS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "nothing",
        "nowhere",
        "neither",
        "nor",
        "without",
        "hardly",
        "barely",
        "scarcely",
        "don't",
        "doesn't",
        "didn't",
        "wasn't",
        "weren't",
        "isn't",
        "aren't",
        "won't",
        "wouldn't",
        "couldn't",
        "shouldn't",
        "can't",
    }
)


def tokenize_words(text: str) -> list[str]:
    """Lowercase and extract simple word/contraction tokens."""
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}")
    return TOKEN_PATTERN.findall(text.lower())


def build_ngrams(
    tokens: Sequence[str],
    ngram_range: tuple[int, int] = (1, 2),
) -> list[str]:
    """Generate contiguous token n-grams across ``ngram_range``."""
    min_n, max_n = ngram_range
    if min_n < 1 or max_n < min_n:
        raise ValueError(f"Invalid ngram_range: {ngram_range!r}")
    grams: list[str] = []
    n_tokens = len(tokens)
    for size in range(min_n, max_n + 1):
        for idx in range(0, n_tokens - size + 1):
            grams.append(" ".join(tokens[idx : idx + size]))
    return grams


def has_negation(text: str) -> bool:
    """Return True if ``text`` contains a common negation token or contraction."""
    return any(tok in NEGATION_TOKENS for tok in tokenize_words(text))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


class TfidfLogisticBaseline:
    """Pure-stdlib bigram TF-IDF + L2-regularized binary Logistic Regression."""

    def __init__(
        self,
        *,
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        learning_rate: float = 1.5,
        l2_reg: float = 0.01,
        epochs: int = 200,
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.vocab_: dict[str, int] = {}
        self.idf_: list[float] = []
        self.weights_: list[float] = []
        self.bias_: float = 0.0

    def _vectorize(self, text: str) -> dict[int, float]:
        grams = build_ngrams(tokenize_words(text), self.ngram_range)
        counts: dict[int, int] = {}
        for gram in grams:
            feat_idx = self.vocab_.get(gram)
            if feat_idx is not None:
                counts[feat_idx] = counts.get(feat_idx, 0) + 1
        if not counts:
            return {}
        vec = {idx: count * self.idf_[idx] for idx, count in counts.items()}
        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm > 0.0:
            vec = {idx: val / norm for idx, val in vec.items()}
        return vec

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> TfidfLogisticBaseline:
        """Fit TF-IDF vocabulary/IDF weights and logistic regression parameters."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("texts must not be empty")

        doc_freq: Counter[str] = Counter()
        for text in texts:
            grams = set(build_ngrams(tokenize_words(text), self.ngram_range))
            doc_freq.update(grams)

        top_terms = sorted(doc_freq.items(), key=lambda item: (-item[1], item[0]))
        top_terms = top_terms[: self.max_features]
        n_docs = len(texts)
        self.vocab_ = {term: idx for idx, (term, _) in enumerate(top_terms)}
        self.idf_ = [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in top_terms]

        vectors = [self._vectorize(text) for text in texts]
        self.weights_ = [0.0] * len(self.vocab_)
        self.bias_ = 0.0

        for _ in range(self.epochs):
            grad_w = [0.0] * len(self.vocab_)
            grad_b = 0.0
            for vec, label in zip(vectors, labels, strict=True):
                score = self.bias_ + sum(self.weights_[i] * v for i, v in vec.items())
                err = _sigmoid(score) - float(label)
                grad_b += err
                for i, v in vec.items():
                    grad_w[i] += err * v
            scale = self.learning_rate / n_docs
            self.bias_ -= scale * grad_b
            for i in range(len(self.weights_)):
                reg_term = self.l2_reg * self.weights_[i]
                self.weights_[i] -= self.learning_rate * (grad_w[i] / n_docs + reg_term)
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[tuple[float, float]]:
        """Return ``(neg_prob, pos_prob)`` tuples for each review."""
        probs: list[tuple[float, float]] = []
        for text in texts:
            vec = self._vectorize(text)
            score = self.bias_ + sum(self.weights_[i] * v for i, v in vec.items())
            pos = _sigmoid(score)
            probs.append((1.0 - pos, pos))
        return probs

    def predict(self, texts: Sequence[str]) -> list[int]:
        """Predict binary class labels (``0`` negative, ``1`` positive)."""
        return [1 if pos >= neg else 0 for neg, pos in self.predict_proba(texts)]


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    elapsed_ms: float | None = None,
) -> dict[str, float | int]:
    """Compute Accuracy, Precision, Recall, F1, confusion counts, and latency."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    total = len(y_true)
    if total == 0:
        raise ValueError("y_true must not be empty")

    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 0 and pred == 0:
            tn += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            raise ValueError(f"Expected binary labels 0/1, got truth={truth!r}, pred={pred!r}")

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    metrics: dict[str, float | int] = {
        "support": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "error_count": fp + fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if elapsed_ms is not None:
        metrics["elapsed_ms"] = elapsed_ms
        metrics["latency_ms_per_sample"] = elapsed_ms / total
    return metrics


def assign_error_buckets(
    text: str,
    *,
    max_length: int = 256,
    token_count: int | None = None,
) -> list[str]:
    """Assign length/truncation (``<= 256`` vs ``> 256``) and negation buckets."""
    count = len(tokenize_words(text)) if token_count is None else token_count
    length_bucket = f"gt_{max_length}" if count > max_length else f"le_{max_length}"
    negation_bucket = "negation" if has_negation(text) else "no_negation"
    return [length_bucket, negation_bucket]


def evaluate_error_buckets(
    texts: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    max_length: int = 256,
) -> dict[str, dict[str, float | int]]:
    """Break down Accuracy, Precision, Recall, and F1 across error buckets."""
    if not (len(texts) == len(y_true) == len(y_pred)):
        raise ValueError("texts, y_true, and y_pred must have equal length")

    bucket_names = (f"le_{max_length}", f"gt_{max_length}", "negation", "no_negation")
    grouped: dict[str, tuple[list[int], list[int]]] = {name: ([], []) for name in bucket_names}
    for text, truth, pred in zip(texts, y_true, y_pred, strict=True):
        for bucket in assign_error_buckets(text, max_length=max_length):
            grouped[bucket][0].append(truth)
            grouped[bucket][1].append(pred)

    breakdown: dict[str, dict[str, float | int]] = {}
    for name in bucket_names:
        truths, preds = grouped[name]
        if truths:
            breakdown[name] = compute_classification_metrics(truths, preds)
        else:
            breakdown[name] = {
                "support": 0,
                "error_count": 0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
    return breakdown


def make_deterministic_benchmark_split() -> dict[str, Any]:
    """Return a deterministic synthetic IMDB-style train/test split for offline checks."""
    train_texts = [
        "An absolute masterpiece with breathtaking cinematography and moving performances.",
        "Wonderful direction, heartfelt writing, and unforgettable lead actors throughout.",
        "Brilliant pacing and clever humor kept me smiling from start to finish.",
        "A triumph of storytelling with rich characters and stunning visuals.",
        "Loved every minute of this inspiring, joyful, and deeply entertaining film.",
        "Terrific soundtrack, sharp dialogue, and a genuinely satisfying final act.",
        "Complete waste of time with a lifeless plot and painfully robotic dialogue.",
        "Terrible pacing, flat acting, and boring scenes ruined the entire movie.",
        "Awful script, lazy editing, and predictable twists made it unwatchable.",
        "Dreadful performances and confusing direction left me regretting watching it.",
        "I did not enjoy this movie at all and would never recommend it to anyone.",
        "Not good, not funny, and completely devoid of charm or tension.",
    ]
    train_labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

    long_filler = " ".join(["scene"] * 265)
    test_texts = [
        "Heartfelt performances and brilliant storytelling made this movie wonderful.",
        "Painfully boring plot with terrible acting and a lazy awful script.",
        "It was not boring at all; in fact, the performances were wonderful and moving.",
        "I never expected the movie to feel so flat, lifeless, and dreadful.",
        f"Wonderful cinematography opening with {long_filler} and a brilliant triumphant ending.",
        f"Confusing direction opening with {long_filler} and a terrible boring waste ending.",
    ]
    test_labels = [1, 0, 1, 0, 1, 0]
    return {
        "train_texts": train_texts,
        "train_labels": train_labels,
        "test_texts": test_texts,
        "test_labels": test_labels,
    }


def run_baseline_benchmark(*, max_length: int = 256) -> dict[str, Any]:
    """Train and evaluate the pure-stdlib TF-IDF + LogisticRegression baseline."""
    split = make_deterministic_benchmark_split()
    model = TfidfLogisticBaseline()
    model.fit(split["train_texts"], split["train_labels"])
    start = time.perf_counter()
    preds = model.predict(split["test_texts"])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    metrics = compute_classification_metrics(
        split["test_labels"],
        preds,
        elapsed_ms=elapsed_ms,
    )
    buckets = evaluate_error_buckets(
        split["test_texts"],
        split["test_labels"],
        preds,
        max_length=max_length,
    )
    return {
        "model": "tfidf-logreg-stdlib",
        "metrics": metrics,
        "buckets": buckets,
        "predictions": preds,
    }


def run_sklearn_baseline(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    *,
    max_features: int = 20000,
    max_length: int = 256,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run ``scikit-learn`` TF-IDF + LogisticRegression when ``[baseline]`` is installed."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for run_sklearn_baseline(). "
            'Install the optional extra with `pip install -e ".[baseline]"`.'
        ) from exc

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features)
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(x_train, train_labels)

    start = time.perf_counter()
    preds = [int(p) for p in clf.predict(x_test)]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    metrics = compute_classification_metrics(test_labels, preds, elapsed_ms=elapsed_ms)
    buckets = evaluate_error_buckets(test_texts, test_labels, preds, max_length=max_length)
    return {
        "model": "tfidf-logreg-sklearn",
        "metrics": metrics,
        "buckets": buckets,
        "predictions": preds,
    }
