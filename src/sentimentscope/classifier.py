"""BERT sentiment classification model and checkpoint inference utilities.

Replaces the starter ``DemoGPT`` naming used in ``SentimentScope_starter.ipynb``
with the accurate bidirectional encoder name ``BertSentimentClassifier``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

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
    if len(probs) != 2:
        raise ValueError(f"Expected 2 class probabilities, got {len(probs)}")
    neg_prob = float(probs[0])
    pos_prob = float(probs[1])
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


def create_bert_sentiment_classifier(
    config: Mapping[str, Any],
    encoder: Any | None = None,
) -> Any:
    """Build a ``torch.nn.Module`` wrapping a pretrained BERT encoder.

    When ``encoder`` is provided (e.g., a tiny mock or custom module in unit
    tests), no Hugging Face download occurs.
    """
    torch = _require_torch()
    nn = torch.nn
    cfg = validate_classifier_config(config)

    class _Module(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if encoder is None:
                from transformers import AutoModel

                self.encoder = AutoModel.from_pretrained(cfg["backbone"])
            else:
                self.encoder = encoder
            hidden_size = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(cfg["dropout_rate"])
            self.classification_head = nn.Linear(hidden_size, cfg["num_classes"])

        def forward(self, token_ids: Any) -> Any:
            attention_mask = (token_ids != 0).long()
            encoder_out = self.encoder(
                input_ids=token_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (encoder_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.classification_head(self.dropout(pooled))

    return _Module()


class BertSentimentClassifier:
    """Thin public facade around ``bert-base-uncased`` with pad-masked mean pooling.

    Direct instantiation delegates to PyTorch's ``nn.Module`` builder so module
    imports stay fast and testable without GPU/network access.
    """

    def __new__(cls, config: Mapping[str, Any], encoder: Any | None = None) -> Any:
        return create_bert_sentiment_classifier(config, encoder=encoder)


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
        torch = _require_torch()
        if isinstance(texts, str):
            texts = [texts]
        encoded = self.tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        with torch.no_grad():
            logits = self.model(input_ids)
            probs = torch.softmax(logits, dim=-1)
        return [
            build_prediction_record(text, prob)
            for text, prob in zip(texts, probs.cpu().tolist())
        ]
