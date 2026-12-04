"""Testes das configurações de treinamento."""

import unittest

from src.config import TrainingConfig


class TrainingConfigTests(unittest.TestCase):
    def test_valid_configuration_is_accepted(self) -> None:
        config = TrainingConfig(
            model_name="efficientnet_b0",
            epochs=1,
            batch_size=8,
            learning_rate=0.0001,
        )
        config.validate()

    def test_non_positive_batch_size_is_rejected(self) -> None:
        config = TrainingConfig(
            model_name="efficientnet_b0",
            epochs=1,
            batch_size=0,
            learning_rate=0.0001,
        )
        with self.assertRaises(ValueError):
            config.validate()


if __name__ == "__main__":
    unittest.main()

