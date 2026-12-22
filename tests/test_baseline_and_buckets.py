"""Offline unit tests for TF-IDF + LogisticRegression baseline and error buckets."""

from __future__ import annotations

import builtins
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentimentscope.baseline import (  # noqa: E402
    assign_error_buckets,
    compute_classification_metrics,
    evaluate_error_buckets,
    run_baseline_benchmark,
    run_sklearn_baseline,
)


class TestBaselineAndBuckets(unittest.TestCase):
    def test_deterministic_baseline_metrics_and_latency(self) -> None:
        first = run_baseline_benchmark(max_length=256)
        second = run_baseline_benchmark(max_length=256)

        self.assertEqual(first["predictions"], second["predictions"])
        metrics = first["metrics"]
        self.assertEqual(metrics["support"], 6)
        self.assertGreaterEqual(metrics["accuracy"], 0.66)
        for key in ("precision", "recall", "f1", "latency_ms_per_sample"):
            self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics[key], 0.0)

        buckets = first["buckets"]
        self.assertEqual(buckets["le_256"]["support"], 4)
        self.assertEqual(buckets["gt_256"]["support"], 2)
        self.assertEqual(buckets["negation"]["support"], 2)
        self.assertEqual(buckets["no_negation"]["support"], 4)

    def test_assign_error_buckets_length_and_negation(self) -> None:
        short_neg = "The ending was not convincing at all."
        self.assertEqual(assign_error_buckets(short_neg, max_length=256), ["le_256", "negation"])

        long_pos = " ".join(["great"] * 260)
        self.assertEqual(assign_error_buckets(long_pos, max_length=256), ["gt_256", "no_negation"])

    def test_compute_metrics_exact_values(self) -> None:
        metrics = compute_classification_metrics([1, 1, 0, 0], [1, 0, 1, 0], elapsed_ms=8.0)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["latency_ms_per_sample"], 2.0)

    def test_evaluate_error_buckets_rejects_mismatched_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal length"):
            evaluate_error_buckets(["a"], [1, 0], [1])

    def test_sklearn_baseline_raises_helpful_error_when_missing(self) -> None:
        real_import = builtins.__import__

        def _block_sklearn(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("sklearn"):
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=_block_sklearn),
            self.assertRaisesRegex(ImportError, r"\[baseline\]"),
        ):
            run_sklearn_baseline(["good"], [1], ["bad"], [0])


if __name__ == "__main__":
    unittest.main()
