"""Gera uma matriz comparativa exclusivamente com o F1 médio das seis sementes."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.build_confusion_matrices import color_for, decimal, font
from src.config import OUTPUT_ROOT


ROOT = OUTPUT_ROOT / "repetitions"
MODELS = ("efficientnet_b0", "vit_b_16")
SCENARIOS = ("original", "r256_q100", "r256_q75", "r256_q50",
             "r128_q100", "r128_q75", "r128_q50", "r64_q100", "r64_q75", "r64_q50")


def scenario_label(scenario: str) -> str:
    if scenario == "original":
        return "Original"
    resolution, quality = scenario.split("_")
    pixels = resolution[1:]
    return f"{pixels} × {pixels}  |  JPEG {quality.upper()}"


def load_values() -> list[dict[str, object]]:
    with (ROOT / "comparison_by_scenario_6_seeds.csv").open(
        "r", newline="", encoding="utf-8"
    ) as file:
        source = list(csv.DictReader(file))
    result = []
    for scenario in SCENARIOS:
        row: dict[str, object] = {"scenario": scenario, "runs": 6}
        for model in MODELS:
            matches = [item for item in source
                       if item["model"] == model and item["scenario"] == scenario]
            if len(matches) != 1 or int(matches[0]["n"]) != 6:
                raise ValueError(f"Consolidado incompleto: {model}, {scenario}")
            value = float(matches[0]["f1_score_mean"])
            if not 0 <= value <= 1:
                raise ValueError(f"F1 inválido: {model}, {scenario}")
            row[model] = value
        result.append(row)
    return result


def render(rows: list[dict[str, object]], path: Path) -> None:
    image = Image.new("RGB", (1900, 1960), "white")
    draw = ImageDraw.Draw(image)
    dark = (24, 48, 67)
    draw.text((90, 75), "F1-score por cenário e modelo", font=font(62, bold=True), fill=dark)
    draw.text((90, 169), "Média de seis execuções; Fake é a classe positiva.",
              font=font(34), fill=(60, 79, 91))

    label_x, cell_x, cell_width = 90, 740, 500
    top, row_height = 360, 125
    draw.text((label_x, 285), "Condição de teste", font=font(37, bold=True), fill=dark)
    for column, name in enumerate(("EfficientNetB0", "ViT-B/16")):
        draw.text((cell_x + column * cell_width + cell_width // 2, 310), name,
                  anchor="mm", font=font(39, bold=True), fill=dark)
    for index, row in enumerate(rows):
        y = top + index * row_height
        if index % 2 == 0:
            draw.rectangle((70, y, cell_x - 10, y + row_height - 4), fill=(245, 248, 250))
        draw.text((label_x + 10, y + row_height // 2), scenario_label(str(row["scenario"])),
                  anchor="lm", font=font(37), fill=dark)
        for column, model in enumerate(MODELS):
            value = float(row[model])
            x = cell_x + column * cell_width
            draw.rectangle((x, y, x + cell_width - 7, y + row_height - 4),
                           fill=color_for(value * 100))
            draw.text((x + cell_width // 2, y + row_height // 2), decimal(value, 4),
                      anchor="mm", font=font(46, bold=True), fill="white")
        if index in (0, 3, 6):
            draw.line((70, y + row_height - 1, 1740, y + row_height - 1),
                      fill=(174, 192, 204), width=3)

    # Escala fixa de 0 a 1: a cor não amplia as diferenças pequenas entre os modelos.
    bar_x, bar_y, bar_width, bar_height = 740, 1750, 990, 35
    for offset in range(bar_width):
        draw.line((bar_x + offset, bar_y, bar_x + offset, bar_y + bar_height),
                  fill=color_for(100 * offset / (bar_width - 1)))
    draw.text((90, 1750), "Escala de F1-score", font=font(32), fill=dark)
    for value in (0, 0.25, 0.5, 0.75, 1):
        x = bar_x + int(value * (bar_width - 1))
        draw.text((x, bar_y + 62), decimal(value, 2), anchor="mm", font=font(28), fill=dark)
    draw.text((90, 1885), "Fonte: Elaborado pelo autor (2026), a partir das seis execuções registradas.",
              font=font(29), fill=(60, 79, 91))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, dpi=(300, 300))


def main() -> None:
    rows = load_values()
    destination = ROOT / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "matriz_f1_6_execucoes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    png_path = destination / "matriz_f1_6_execucoes.png"
    render(rows, png_path)
    print(png_path)


if __name__ == "__main__":
    main()
