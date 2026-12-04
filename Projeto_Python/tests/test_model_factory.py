"""Testes do carregamento e da adaptação dos modelos."""

import unittest

from src.model_factory import create_model


class ModelFactoryTests(unittest.TestCase):
    def test_efficientnet_b0_has_one_output(self) -> None:
        model = create_model("efficientnet_b0", pretrained=False)
        self.assertEqual(model.classifier[1].out_features, 1)

    def test_vit_b16_has_one_output(self) -> None:
        model = create_model("vit_b_16", pretrained=False)
        self.assertEqual(model.heads.head.out_features, 1)

    def test_only_efficientnet_head_is_trainable_when_frozen(self) -> None:
        model = create_model(
            "efficientnet_b0",
            pretrained=False,
            freeze_backbone=True,
        )
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self.assertEqual(
            trainable_names,
            ["classifier.1.weight", "classifier.1.bias"],
        )

    def test_unknown_model_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            create_model("modelo_inexistente", pretrained=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

