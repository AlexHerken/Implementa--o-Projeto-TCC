"""Testes dos artefatos produzidos pelo treinamento."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrainingConfig
from src.training import train_model


class TrainingArtifactTests(unittest.TestCase):
    def test_training_records_history_checkpoint_and_metadata(self) -> None:
        images = torch.rand(4, 3, 4, 4)
        targets = torch.tensor([0.0, 1.0, 0.0, 1.0])
        dataset = TensorDataset(images, targets)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 1))
        config = TrainingConfig(
            model_name="test_model",
            epochs=1,
            batch_size=2,
            learning_rate=0.001,
            num_workers=0,
            patience=0,
            mixed_precision=False,
        )

        with tempfile.TemporaryDirectory() as directory:
            result = train_model(
                model,
                loader,
                loader,
                config=config,
                output_root=Path(directory),
            )

            history_path = Path(result["history_path"])
            metadata_path = Path(result["metadata_path"])
            checkpoint_path = Path(result["checkpoint_path"])

            self.assertTrue(history_path.is_file())
            self.assertTrue(metadata_path.is_file())
            self.assertTrue(checkpoint_path.is_file())

            with history_path.open("r", newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertIn("epoch_time_seconds", row)
            self.assertIn("train_samples_per_second", row)
            self.assertGreater(float(row["epoch_time_seconds"]), 0.0)

            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["epochs_completed"], 1)
            self.assertEqual(metadata["best_epoch"], 1)
            self.assertEqual(metadata["stop_reason"], "max_epochs")
            self.assertGreater(metadata["total_training_time_seconds"], 0.0)
            self.assertIsNotNone(metadata["checkpoint_sha256"])


if __name__ == "__main__":
    unittest.main()
