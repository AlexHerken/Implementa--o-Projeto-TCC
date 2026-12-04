"""Carregamento determinístico das imagens reais e falsas."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    CLASS_TO_LABEL,
    IMAGE_EXTENSIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_INPUT_SIZE,
    SPLIT_DIRECTORIES,
)
from src.degradations import DegradationScenario, apply_degradation
from src.reproducibility import seed_worker


@dataclass(frozen=True)
class ImageSample:
    """Caminho de uma imagem e seu rótulo binário."""

    path: Path
    label: int


class FaceImageDataset(Dataset):
    """Dataset com mapeamento explícito: real=0 e fake=1."""

    def __init__(
        self,
        split_directory: Path,
        *,
        transform: Callable[[Image.Image], Tensor],
        degradation: DegradationScenario | None = None,
        max_samples_per_class: int | None = None,
        return_path: bool = False,
        manifest_path: Path | None = None,
    ) -> None:
        self.split_directory = Path(split_directory)
        self.transform = transform
        self.degradation = degradation
        self.return_path = return_path
        self.manifest_path = (
            Path(manifest_path) if manifest_path is not None else None
        )
        if self.manifest_path is None:
            self.samples = self._collect_samples(max_samples_per_class)
        else:
            self.samples = self._collect_manifest_samples(max_samples_per_class)

    @staticmethod
    def _validate_limit(max_samples_per_class: int | None) -> None:
        if max_samples_per_class is not None and max_samples_per_class <= 0:
            raise ValueError("max_samples_per_class deve ser maior que zero")

    def _collect_samples(
        self,
        max_samples_per_class: int | None,
    ) -> list[ImageSample]:
        self._validate_limit(max_samples_per_class)

        samples: list[ImageSample] = []
        for class_name, label in CLASS_TO_LABEL.items():
            class_directory = self.split_directory / class_name
            if not class_directory.is_dir():
                raise FileNotFoundError(f"Pasta de classe não encontrada: {class_directory}")

            class_paths = sorted(
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if max_samples_per_class is not None:
                class_paths = class_paths[:max_samples_per_class]

            samples.extend(ImageSample(path=path, label=label) for path in class_paths)

        if not samples:
            raise RuntimeError(f"Nenhuma imagem encontrada em {self.split_directory}")
        return samples

    def _collect_manifest_samples(
        self,
        max_samples_per_class: int | None,
    ) -> list[ImageSample]:
        """Carrega somente os caminhos aprovados pelo manifest limpo."""
        self._validate_limit(max_samples_per_class)
        if self.manifest_path is None or not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest não encontrado: {self.manifest_path}")

        expected_split = next(
            (
                split
                for split, directory_name in SPLIT_DIRECTORIES.items()
                if directory_name == self.split_directory.name
            ),
            None,
        )
        if expected_split is None:
            raise ValueError(
                f"Diretório de divisão desconhecido: {self.split_directory}"
            )

        dataset_root = self.split_directory.parent.resolve()
        class_samples: dict[str, list[ImageSample]] = {
            class_name: [] for class_name in CLASS_TO_LABEL
        }
        seen_paths: set[Path] = set()

        with self.manifest_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"split", "class", "label", "relative_path"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("O manifest não contém as colunas esperadas")

            for row in reader:
                if row["split"] != expected_split:
                    raise ValueError(
                        f"Manifest de {row['split']} usado para {expected_split}"
                    )

                class_name = row["class"]
                if class_name not in CLASS_TO_LABEL:
                    raise ValueError(f"Classe desconhecida no manifest: {class_name}")
                label = int(row["label"])
                if label != CLASS_TO_LABEL[class_name]:
                    raise ValueError(
                        f"Rótulo incompatível para a classe {class_name}: {label}"
                    )

                relative_path = Path(row["relative_path"])
                if relative_path.is_absolute():
                    raise ValueError("O manifest deve conter somente caminhos relativos")
                path = (dataset_root / relative_path).resolve()
                if not path.is_relative_to(dataset_root):
                    raise ValueError(f"Caminho fora do dataset: {relative_path}")
                if not path.is_file():
                    raise FileNotFoundError(f"Imagem do manifest não encontrada: {path}")
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError(f"Extensão não permitida no manifest: {path}")
                if path in seen_paths:
                    raise ValueError(f"Caminho repetido no manifest: {path}")

                seen_paths.add(path)
                class_samples[class_name].append(ImageSample(path=path, label=label))

        samples: list[ImageSample] = []
        for class_name in CLASS_TO_LABEL:
            selected = sorted(
                class_samples[class_name],
                key=lambda sample: str(sample.path).casefold(),
            )
            if max_samples_per_class is not None:
                selected = selected[:max_samples_per_class]
            samples.extend(selected)

        if not samples:
            raise RuntimeError(f"Nenhuma imagem encontrada em {self.manifest_path}")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.path) as source:
            image = source.convert("RGB")

        if self.degradation is not None:
            image = apply_degradation(image, self.degradation)

        image_tensor = self.transform(image)
        label_tensor = torch.tensor(sample.label, dtype=torch.float32)

        if self.return_path:
            return image_tensor, label_tensor, str(sample.path)
        return image_tensor, label_tensor


def build_preprocess_transform(
    image_size: int = MODEL_INPUT_SIZE,
) -> transforms.Compose:
    """Redimensiona e normaliza todas as imagens de forma idêntica."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_data_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    """Cria um DataLoader com ordem e sementes controladas."""
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )

