"""Testes das garantias de reprodutibilidade."""

import unittest

import torch

from src.reproducibility import set_global_seed


class ReproducibilityTests(unittest.TestCase):
    def test_deterministic_mode_is_strict(self) -> None:
        set_global_seed(42, deterministic=True)

        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())


if __name__ == "__main__":
    unittest.main()
