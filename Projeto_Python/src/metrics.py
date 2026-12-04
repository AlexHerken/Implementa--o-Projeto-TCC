"""Métricas binárias considerando fake como classe positiva."""

from dataclasses import dataclass

from torch import Tensor


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@dataclass
class BinaryMetricsAccumulator:
    """Acumula a matriz de confusão sem guardar todas as predições."""

    true_positive: int = 0
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def update(self, predictions: Tensor, targets: Tensor) -> None:
        """Acrescenta um lote de predições binárias e rótulos."""
        predicted = predictions.detach().to("cpu").long().flatten()
        expected = targets.detach().to("cpu").long().flatten()

        if predicted.numel() != expected.numel():
            raise ValueError("Predições e rótulos precisam ter o mesmo tamanho")

        self.true_positive += int(((predicted == 1) & (expected == 1)).sum())
        self.true_negative += int(((predicted == 0) & (expected == 0)).sum())
        self.false_positive += int(((predicted == 1) & (expected == 0)).sum())
        self.false_negative += int(((predicted == 0) & (expected == 1)).sum())

    def compute(self) -> dict[str, float | int]:
        """Calcula Accuracy, Precision, Recall e F1-score."""
        total = (
            self.true_positive
            + self.true_negative
            + self.false_positive
            + self.false_negative
        )
        accuracy = _safe_divide(self.true_positive + self.true_negative, total)
        precision = _safe_divide(
            self.true_positive,
            self.true_positive + self.false_positive,
        )
        recall = _safe_divide(
            self.true_positive,
            self.true_positive + self.false_negative,
        )
        f1_score = _safe_divide(2 * precision * recall, precision + recall)

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "true_positive": self.true_positive,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "sample_count": total,
        }

