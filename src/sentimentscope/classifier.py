"""BERT sentiment classification model and checkpoint inference utilities.

Replaces the starter ``DemoGPT`` naming used in ``SentimentScope_starter.ipynb``
with the accurate bidirectional encoder name ``BertSentimentClassifier``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "vocabulary_size": 30522,
    "num_classes": 2,
    "d_embed": 768,
    "context_size": 256,
    "layers_num": 12,
    "heads_num": 12,
    "head_size": 64,
    "dropout_rate": 0.2,
    "use_bias": True,
    "backbone": "bert-base-uncased",
}

ID_TO_LABEL: dict[int, str] = {0: "Negative", 1: "Positive"}


def validate_classifier_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize classifier hyperparameters."""
    required = ("num_classes", "dropout_rate", "context_size")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    num_classes = int(config["num_classes"])
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    dropout_rate = float(config["dropout_rate"])
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}")

    context_size = int(config["context_size"])
    if context_size < 1:
        raise ValueError(f"context_size must be >= 1, got {context_size}")

    normalized = dict(config)
    normalized["num_classes"] = num_classes
    normalized["dropout_rate"] = dropout_rate
    normalized["context_size"] = context_size
    normalized.setdefault("backbone", "bert-base-uncased")
    return normalized


def build_prediction_record(text: str, probs: Sequence[float]) -> dict[str, Any]:
    """Format class probabilities for a single review string."""
    if not isinstance(text, str):
        raise TypeError(f"Expected review text to be str, got {type(text).__name__}")
    if len(probs) != 2:
        raise ValueError(f"Expected 2 class probabilities, got {len(probs)}")

    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
    if not (math.isfinite(neg_prob) and math.isfinite(pos_prob)):
        raise ValueError(f"Class probabilities must be finite, got {probs!r}")
    if not (0.0 <= neg_prob <= 1.0 and 0.0 <= pos_prob <= 1.0):
        raise ValueError(f"Class probabilities must be in [0.0, 1.0], got {probs!r}")

    pred = 1 if pos_prob >= neg_prob else 0
    return {
        "text": text,
        "label": ID_TO_LABEL[pred],
        "class_id": pred,
        "confidence": pos_prob if pred == 1 else neg_prob,
        "probabilities": {"negative": neg_prob, "positive": pos_prob},
    }


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for BertSentimentClassifier runtime execution. "
            "Install dependencies with `uv sync` or `pip install -r requirements.txt`."
        ) from exc
    return torch


def _normalize_texts(texts: str | Sequence[str]) -> list[str]:
    """Validate and normalize predictor input into a list of strings."""
    if isinstance(texts, str):
        return [texts]
    if isinstance(texts, (bytes, bytearray)) or not isinstance(texts, Sequence):
        raise TypeError(f"Expected str or sequence of str, got {type(texts).__name__}")
    normalized: list[str] = []
    for idx, item in enumerate(texts):
        if not isinstance(item, str):
            raise TypeError(
                f"Expected all items in texts to be str, got {type(item).__name__} at index {idx}"
            )
        normalized.append(item)
    return normalized


class BertSentimentClassifier:
    """Pad-masked mean-pooling classifier wrapping ``bert-base-uncased``.

    Uses explicit composition over a lazily imported ``torch.nn.Module``
    container so importing ``sentimentscope`` stays fast and testable without
    GPU/network access or mandatory PyTorch installation.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        encoder: Any | None = None,
    ) -> None:
        torch = _require_torch()
        self.config = validate_classifier_config(config)
        if encoder is None:
            from transformers import AutoModel

            self.encoder: Any = AutoModel.from_pretrained(self.config["backbone"])
        else:
            self.encoder = encoder

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout: Any = torch.nn.Dropout(self.config["dropout_rate"])
        self.classification_head: Any = torch.nn.Linear(
            hidden_size,
            self.config["num_classes"],
        )
        # Explicit module container preserves state_dict/to/eval compatibility.
        self.module: Any = torch.nn.Module()
        self.module.add_module("encoder", self.encoder)
        self.module.add_module("dropout", self.dropout)
        self.module.add_module("classification_head", self.classification_head)

    def forward(self, token_ids: Any) -> Any:
        """Compute class logits for rank-2 token ID tensors ``[batch, seq_len]``."""
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected rank-2 token_ids [batch, seq_len], got rank {token_ids.ndim}"
            )
        attention_mask = (token_ids != 0).long()
        encoder_out = self.encoder(
            input_ids=token_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (encoder_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classification_head(self.dropout(pooled))

    def __call__(self, token_ids: Any) -> Any:
        return self.forward(token_ids)

    def to(self, *args: Any, **kwargs: Any) -> BertSentimentClassifier:
        """Move composed submodules to the requested device or dtype."""
        self.module.to(*args, **kwargs)
        return self

    def eval(self) -> BertSentimentClassifier:
        """Set composed submodules to evaluation mode."""
        self.module.eval()
        return self

    def train(self, mode: bool = True) -> BertSentimentClassifier:
        """Set composed submodules to training or evaluation mode."""
        self.module.train(mode)
        return self

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any:
        """Load state dictionary into composed submodules."""
        return self.module.load_state_dict(state_dict, strict=strict)

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        """Return state dictionary for composed submodules."""
        return self.module.state_dict(*args, **kwargs)

    def parameters(self, recurse: bool = True) -> Any:
        """Iterate over trainable parameters of composed submodules."""
        return self.module.parameters(recurse=recurse)


def create_bert_sentiment_classifier(
    config: Mapping[str, Any],
    encoder: Any | None = None,
) -> BertSentimentClassifier:
    """Build a ``BertSentimentClassifier`` wrapping a pretrained BERT encoder."""
    return BertSentimentClassifier(config, encoder=encoder)


class SentimentPredictor:
    """Loads a saved SentimentScope checkpoint safely and runs batch inference."""

    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_name: str = "bert-base-uncased",
        device: Any | None = None,
        *,
        model_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        torch = _require_torch()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.config = validate_classifier_config(ckpt["config"])
        self.max_length = int(ckpt.get("max_length", self.config["context_size"]))
        if tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        else:
            self.tokenizer = tokenizer
        factory = model_factory or BertSentimentClassifier
        self.model = factory(self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.id_to_label = dict(ID_TO_LABEL)

    def predict(self, texts: str | Sequence[str]) -> list[dict[str, Any]]:
        """Predict sentiment labels and softmax confidences for review strings."""
        text_list = _normalize_texts(texts)
        if not text_list:
            return []

        torch = _require_torch()
        encoded = self.tokenizer(
            text_list,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.ndim != 2 or input_ids.shape[0] != len(text_list):
            raise ValueError(
                f"Expected rank-2 input_ids with batch size {len(text_list)}, "
                f"got shape {tuple(input_ids.shape)}"
            )

        with torch.no_grad():
            logits = self.model(input_ids)
            if logits.ndim != 2 or logits.shape != (len(text_list), self.config["num_classes"]):
                raise ValueError(
                    "Expected logits shape "
                    f"{(len(text_list), self.config['num_classes'])}, "
                    f"got {tuple(logits.shape)}"
                )
            probs = torch.softmax(logits, dim=-1)
            if not bool(torch.isfinite(probs).all().item()):
                raise ValueError("Predicted probabilities contain non-finite values")

        return [
            build_prediction_record(text, prob)
            for text, prob in zip(text_list, probs.cpu().tolist(), strict=True)
        ]
