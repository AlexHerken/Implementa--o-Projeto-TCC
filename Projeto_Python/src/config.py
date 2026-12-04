"""Configurações compartilhadas pelo protocolo experimental."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT.parent / "DATASET"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
CLEAN_MANIFEST_ROOT = OUTPUT_ROOT / "dataset_audit" / "manifests"

SPLIT_DIRECTORIES = {
    "train": "Train",
    "validation": "Validation",
    "test": "Test",
}

# A classe fake é positiva em todas as métricas do experimento.
CLASS_TO_LABEL = {
    "Real": 0,
    "Fake": 1,
}

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
MODEL_INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TEST_RESOLUTIONS = (256, 128, 64)
JPEG_QUALITIES = (100, 75, 50)

# Mantém a subamostragem de cor fixa para que somente a qualidade JPEG varie.
# O valor 2 representa 4:2:0 no Pillow e deve ser documentado na metodologia.
JPEG_SUBSAMPLING = 2
CLASSIFICATION_THRESHOLD = 0.5

DEFAULT_SEED = 42


@dataclass(frozen=True)
class TrainingConfig:
    """Parâmetros necessários para uma execução de treinamento."""

    model_name: str
    epochs: int
    batch_size: int
    learning_rate: float
    num_workers: int = 4
    patience: int = 5
    seed: int = DEFAULT_SEED
    mixed_precision: bool = True
    freeze_backbone: bool = False
    gradient_accumulation_steps: int = 1

    def validate(self) -> None:
        """Rejeita configurações inválidas antes de ocupar a GPU."""
        if self.epochs <= 0:
            raise ValueError("epochs deve ser maior que zero")
        if self.batch_size <= 0:
            raise ValueError("batch_size deve ser maior que zero")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate deve ser maior que zero")
        if self.num_workers < 0:
            raise ValueError("num_workers não pode ser negativo")
        if self.patience < 0:
            raise ValueError("patience não pode ser negativa")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps deve ser maior que zero")

