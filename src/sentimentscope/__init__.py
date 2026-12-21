"""SentimentScope reusable BERT sentiment classifier package."""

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
    "build_prediction_record",
    "validate_classifier_config",
]
