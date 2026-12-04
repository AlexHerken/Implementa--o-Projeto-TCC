"""Degradações controladas aplicadas somente ao conjunto de teste."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image

from src.config import JPEG_QUALITIES, JPEG_SUBSAMPLING, TEST_RESOLUTIONS


@dataclass(frozen=True)
class DegradationScenario:
    """Identifica uma condição de avaliação do conjunto de teste."""

    name: str
    resolution: int | None
    jpeg_quality: int | None

    @property
    def is_original(self) -> bool:
        """Indica a referência sem redução e sem recompressão JPEG."""
        return self.resolution is None and self.jpeg_quality is None


ORIGINAL_SCENARIO = DegradationScenario(
    name="original",
    resolution=None,
    jpeg_quality=None,
)


def build_evaluation_scenarios() -> tuple[DegradationScenario, ...]:
    """Retorna a referência original e as nove combinações degradadas."""
    degraded = tuple(
        DegradationScenario(
            name=f"r{resolution}_q{quality}",
            resolution=resolution,
            jpeg_quality=quality,
        )
        for resolution in TEST_RESOLUTIONS
        for quality in JPEG_QUALITIES
    )
    return (ORIGINAL_SCENARIO, *degraded)


def apply_degradation(
    image: Image.Image,
    scenario: DegradationScenario,
    *,
    jpeg_subsampling: int = JPEG_SUBSAMPLING,
) -> Image.Image:
    """Aplica redução e JPEG em memória, sempre a partir da imagem recebida."""
    rgb_image = image.convert("RGB")

    if scenario.is_original:
        return rgb_image.copy()

    if scenario.resolution is None or scenario.jpeg_quality is None:
        raise ValueError("Cenário degradado precisa de resolução e qualidade JPEG")
    if scenario.resolution <= 0:
        raise ValueError("A resolução deve ser maior que zero")
    if not 1 <= scenario.jpeg_quality <= 100:
        raise ValueError("A qualidade JPEG deve estar entre 1 e 100")

    reduced = rgb_image.resize(
        (scenario.resolution, scenario.resolution),
        resample=Image.Resampling.BICUBIC,
    )

    buffer = BytesIO()
    reduced.save(
        buffer,
        format="JPEG",
        quality=scenario.jpeg_quality,
        subsampling=jpeg_subsampling,
        optimize=False,
    )
    buffer.seek(0)

    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()

