"""SentimentScope reusable BERT sentiment classifier package."""

from sentimentscope.baseline import (
    TfidfLogisticBaseline,
    assign_error_buckets,
    compute_classification_metrics,
    evaluate_error_buckets,
    make_deterministic_benchmark_split,
    run_baseline_benchmark,
    run_sklearn_baseline,
)
from sentimentscope.classifier import (
    DEFAULT_MODEL_CONFIG,
    BertSentimentClassifier,
    SentimentPredictor,
    build_prediction_record,
    validate_classifier_config,
)

__all__ = [
    "DEFAULT_MODEL_CONFIG",
    "BertSentimentClassifier",
    "SentimentPredictor",
    "TfidfLogisticBaseline",
    "assign_error_buckets",
    "build_prediction_record",
    "compute_classification_metrics",
    "evaluate_error_buckets",
    "make_deterministic_benchmark_split",
    "run_baseline_benchmark",
    "run_sklearn_baseline",
    "validate_classifier_config",
]
