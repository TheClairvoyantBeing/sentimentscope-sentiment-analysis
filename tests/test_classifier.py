"""Offline unit tests for sentimentscope.classifier (no GPU or downloads)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentimentscope.classifier import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    BertSentimentClassifier,
    SentimentPredictor,
    _normalize_texts,
    build_prediction_record,
    validate_classifier_config,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestClassifierConfigAndFormatting(unittest.TestCase):
    def test_default_config_matches_bert_base_uncased(self) -> None:
        cfg = validate_classifier_config(DEFAULT_MODEL_CONFIG)
        self.assertEqual(cfg["backbone"], "bert-base-uncased")
        self.assertEqual(cfg["d_embed"], 768)
        self.assertEqual(cfg["layers_num"], 12)
        self.assertEqual(cfg["heads_num"], 12)
        self.assertEqual(cfg["context_size"], 256)
        self.assertAlmostEqual(cfg["dropout_rate"], 0.2)

    def test_missing_required_keys_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required config keys"):
            validate_classifier_config({"num_classes": 2})

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_classes"):
            validate_classifier_config({**DEFAULT_MODEL_CONFIG, "num_classes": 1})
        with self.assertRaisesRegex(ValueError, "dropout_rate"):
            validate_classifier_config({**DEFAULT_MODEL_CONFIG, "dropout_rate": 1.0})
        with self.assertRaisesRegex(ValueError, "context_size"):
            validate_classifier_config({**DEFAULT_MODEL_CONFIG, "context_size": 0})

    def test_build_prediction_record_positive_and_negative(self) -> None:
        pos = build_prediction_record("Great film", [0.0024, 0.9976])
        self.assertEqual(pos["label"], "Positive")
        self.assertEqual(pos["class_id"], 1)
        self.assertAlmostEqual(pos["confidence"], 0.9976)

        neg = build_prediction_record("Terrible plot", [0.9987, 0.0013])
        self.assertEqual(neg["label"], "Negative")
        self.assertEqual(neg["class_id"], 0)
        self.assertAlmostEqual(neg["confidence"], 0.9987)

    def test_build_prediction_record_rejects_wrong_length_or_non_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 2 class probabilities"):
            build_prediction_record("Bad", [0.5])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            build_prediction_record("Bad", [float("nan"), 0.5])
        with self.assertRaisesRegex(ValueError, r"\[0\.0, 1\.0\]"):
            build_prediction_record("Bad", [1.5, -0.5])
        with self.assertRaisesRegex(TypeError, "Expected review text to be str"):
            build_prediction_record(123, [0.5, 0.5])  # type: ignore[arg-type]

    def test_normalize_texts_guards_empty_and_non_string(self) -> None:
        self.assertEqual(_normalize_texts([]), [])
        self.assertEqual(_normalize_texts("hello"), ["hello"])
        self.assertEqual(_normalize_texts(["a", "b"]), ["a", "b"])
        with self.assertRaisesRegex(TypeError, "index 1"):
            _normalize_texts(["valid", 42])  # type: ignore[list-item]
        with self.assertRaisesRegex(TypeError, "Expected str or sequence of str"):
            _normalize_texts(b"bytes-not-allowed")  # type: ignore[arg-type]

    def test_predictor_predict_returns_empty_without_calling_tokenizer(self) -> None:
        predictor = object.__new__(SentimentPredictor)
        predictor.tokenizer = None  # would fail if called
        self.assertEqual(predictor.predict([]), [])
        with self.assertRaisesRegex(TypeError, "Expected all items in texts to be str"):
            predictor.predict(["ok", None])  # type: ignore[list-item]


class TestBertSentimentClassifierSourceContract(unittest.TestCase):
    def test_safe_weights_only_loading_contract(self) -> None:
        src = (SRC_DIR / "sentimentscope" / "classifier.py").read_text(encoding="utf-8")
        self.assertIn("weights_only=True", src)
        self.assertNotIn("class DemoGPT", src)
        self.assertNotIn("def __new__", src)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this lightweight test environment")
class TestBertSentimentClassifierForward(unittest.TestCase):
    def test_forward_with_tiny_mock_encoder_and_padding(self) -> None:
        import torch

        class _TinyEncoder(torch.nn.Module):
            def __init__(self, hidden_size: int = 8) -> None:
                super().__init__()
                self.config = SimpleNamespace(hidden_size=hidden_size)
                self.emb = torch.nn.Embedding(32, hidden_size)

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
            ) -> SimpleNamespace:
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))

        cfg = {**DEFAULT_MODEL_CONFIG, "dropout_rate": 0.0, "context_size": 6}
        model = BertSentimentClassifier(cfg, encoder=_TinyEncoder(hidden_size=8))
        model.eval()
        tokens = torch.tensor([[5, 9, 3, 0, 0, 0], [4, 2, 1, 8, 7, 0]], dtype=torch.long)
        logits = model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 2))
        with self.assertRaisesRegex(ValueError, "rank-2 token_ids"):
            model(torch.tensor([1, 2, 3], dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
