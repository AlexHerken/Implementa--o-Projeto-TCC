"""Testes das métricas com fake representada pelo rótulo positivo 1."""

import unittest

import torch

from src.metrics import BinaryMetricsAccumulator


class BinaryMetricsTests(unittest.TestCase):
    def test_metrics_use_fake_as_positive_class(self) -> None:
        accumulator = BinaryMetricsAccumulator()
        predictions = torch.tensor([1, 1, 0, 0])
        targets = torch.tensor([1, 0, 1, 0])

        accumulator.update(predictions, targets)
        result = accumulator.compute()

        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["true_negative"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)
        self.assertAlmostEqual(float(result["accuracy"]), 0.5)
        self.assertAlmostEqual(float(result["precision"]), 0.5)
        self.assertAlmostEqual(float(result["recall"]), 0.5)
        self.assertAlmostEqual(float(result["f1_score"]), 0.5)


if __name__ == "__main__":
    unittest.main()

