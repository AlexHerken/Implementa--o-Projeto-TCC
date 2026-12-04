"""Carregamento e adaptação dos modelos usados nos experimentos."""

from typing import Literal

from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ViT_B_16_Weights,
    efficientnet_b0,
    vit_b_16,
)


SUPPORTED_MODELS = ("efficientnet_b0", "vit_b_16")
ModelName = Literal["efficientnet_b0", "vit_b_16"]


def _freeze_parameters(model: nn.Module) -> None:
    """Impede temporariamente a atualização dos parâmetros existentes."""
    for parameter in model.parameters():
        parameter.requires_grad = False


def create_efficientnet_b0(*, pretrained: bool = True,freeze_backbone: bool = False,) -> nn.Module:
    """Carrega a EfficientNetB0 e adapta sua saída para um único logit."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    if freeze_backbone:
        _freeze_parameters(model)

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, 1)
    return model


def create_vit_b16(*, pretrained: bool = True,freeze_backbone: bool = False,) -> nn.Module:
    """Carrega a ViT-B/16 e adapta sua saída para um único logit."""
    weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = vit_b_16(weights=weights)

    if freeze_backbone:
        _freeze_parameters(model)

    input_features = model.heads.head.in_features
    model.heads.head = nn.Linear(input_features, 1)
    return model


def create_model(
    model_name: ModelName,
    *,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Cria um dos modelos aceitos pelo protocolo experimental."""
    if model_name == "efficientnet_b0":
        return create_efficientnet_b0(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    if model_name == "vit_b_16":
        return create_vit_b16(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    raise ValueError(f"Modelo não suportado: {model_name}")

