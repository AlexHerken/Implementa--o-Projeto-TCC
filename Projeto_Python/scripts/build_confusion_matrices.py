"""Resume e desenha matrizes de confusão das seis execuções registradas."""

import csv
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.config import OUTPUT_ROOT


SEEDS = (42, 43, 44, 45, 46, 47)
MODELS = ("efficientnet_b0", "vit_b_16")
SCENARIOS = ("original", "r64_q50")
CLASS_COUNTS = {"Real": 5413, "Fake": 5492}
CELL_KEYS = ("true_negative", "false_positive", "false_negative", "true_positive")
ROOT = OUTPUT_ROOT / "repetitions"
FIGURES = ROOT / "figures"


def read_scenario(model: str, seed: int, scenario: str) -> dict[str, str]:
    run_root = OUTPUT_ROOT / "final" if seed == 42 else ROOT / f"seed_{seed}"
    path = run_root / "metrics" / f"{model}_test_scenarios.csv"
    with path.open("r", newline="", encoding="utf-8") as file:
        matching = [row for row in csv.DictReader(file) if row["scenario"] == scenario]
    if len(matching) != 1:
        raise ValueError(f"Cenário ausente ou duplicado: {path}, {scenario}")
    row = matching[0]
    if (
        int(row["true_negative"]) + int(row["false_positive"]) != CLASS_COUNTS["Real"]
        or int(row["false_negative"]) + int(row["true_positive"]) != CLASS_COUNTS["Fake"]
        or int(row["sample_count"]) != sum(CLASS_COUNTS.values())
    ):
        raise ValueError(f"Contagens incompatíveis: {path}, {scenario}")
    return row


def summarize() -> list[dict[str, object]]:
    result = []
    for model in MODELS:
        for scenario in SCENARIOS:
            values = [read_scenario(model, seed, scenario) for seed in SEEDS]
            row: dict[str, object] = {
                "model": model,
                "scenario": scenario,
                "runs": len(SEEDS),
                "real_images_per_run": CLASS_COUNTS["Real"],
                "fake_images_per_run": CLASS_COUNTS["Fake"],
            }
            for key in CELL_KEYS:
                counts = [int(item[key]) for item in values]
                row[f"{key}_mean"] = statistics.mean(counts)
                row[f"{key}_sd"] = statistics.stdev(counts)
                denominator = CLASS_COUNTS["Real"] if key in CELL_KEYS[:2] else CLASS_COUNTS["Fake"]
                row[f"{key}_row_percent_mean"] = 100 * statistics.mean(counts) / denominator
                for seed, count in zip(SEEDS, counts):
                    row[f"{key}_seed_{seed}"] = count
            result.append(row)
    return result


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for name in names:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def decimal(value: float, digits: int = 1) -> str:
    text = f"{value:,.{digits}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def color_for(percent: float) -> tuple[int, int, int]:
    low = (233, 243, 249)
    high = (28, 96, 137)
    fraction = min(max(percent / 100, 0), 1)
    return tuple(round(a + (b - a) * fraction) for a, b in zip(low, high))


def draw_panel(draw: ImageDraw.ImageDraw, row: dict[str, object], x: int, y: int) -> None:
    width, height = 1190, 720
    draw.rounded_rectangle((x, y, x + width, y + height), radius=22,
                           fill="white", outline=(194, 207, 216), width=3)
    model = "EfficientNetB0" if row["model"] == "efficientnet_b0" else "ViT-B/16"
    scenario = "Original" if row["scenario"] == "original" else "64 × 64; JPEG Q50"
    draw.text((x + 32, y + 24), f"{model} — {scenario}",
              font=font(40, bold=True), fill=(24, 48, 67))
    draw.text((x + 585, y + 100), "Classe prevista", anchor="mm",
              font=font(31, bold=True), fill=(43, 63, 77))

    matrix_x, matrix_y = x + 230, y + 195
    cell_w, cell_h = 410, 215
    for col, name in enumerate(("Real", "Fake")):
        draw.text((matrix_x + col * cell_w + cell_w // 2, matrix_y - 38),
                  name, anchor="mm", font=font(31), fill=(43, 63, 77))
    draw.text((x + 105, matrix_y - 48), "Classe real", font=font(30, bold=True),
              fill=(43, 63, 77))

    cells = (
        (0, 0, "true_negative", "VN", "Real"),
        (0, 1, "false_positive", "FP", "Real"),
        (1, 0, "false_negative", "FN", "Fake"),
        (1, 1, "true_positive", "VP", "Fake"),
    )
    for r, c, key, abbr, label in cells:
        left, top = matrix_x + c * cell_w, matrix_y + r * cell_h
        percent = float(row[f"{key}_row_percent_mean"])
        shade = color_for(percent)
        draw.rectangle((left, top, left + cell_w, top + cell_h),
                       fill=shade, outline="white", width=5)
        ink = "white" if percent >= 55 else (23, 43, 57)
        center = left + cell_w // 2
        draw.text((center, top + 40), abbr, anchor="mm", font=font(32, bold=True), fill=ink)
        count = (f"{decimal(float(row[f'{key}_mean']))} ± "
                 f"{decimal(float(row[f'{key}_sd']))}")
        draw.text((center, top + 105), count, anchor="mm", font=font(37, bold=True), fill=ink)
        draw.text((center, top + 162), f"{decimal(percent)}% da classe",
                  anchor="mm", font=font(27), fill=ink)
    for r, name in enumerate(("Real", "Fake")):
        draw.text((x + 157, matrix_y + r * cell_h + cell_h // 2), name,
                  anchor="mm", font=font(31), fill=(43, 63, 77))


def render(rows: list[dict[str, object]], path: Path) -> None:
    canvas = Image.new("RGB", (2700, 1860), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((100, 73), "Matrizes de confusão — média de seis execuções",
              font=font(58, bold=True), fill=(24, 48, 67))
    draw.text((100, 156), "Linhas: rótulo verdadeiro  |  Colunas: classificação prevista",
              font=font(30), fill=(61, 79, 91))
    for index, row in enumerate(rows):
        draw_panel(draw, row, 100 + (index % 2) * 1300, 245 + (index // 2) * 755)
    draw.text((100, 1772),
              "Células: média ± desvio-padrão das contagens por execução (n = 6). "
              "Cada execução usa as mesmas 10.905 imagens.",
              font=font(27), fill=(45, 62, 74))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, dpi=(300, 300))


def render_individual(row: dict[str, object], path: Path) -> None:
    canvas = Image.new("RGB", (1350, 920), "white")
    draw = ImageDraw.Draw(canvas)
    draw_panel(draw, row, 80, 65)
    draw.text((80, 837), "Média ± desvio-padrão de seis execuções; 10.905 imagens por execução.",
              font=font(26), fill=(45, 62, 74))
    canvas.save(path, dpi=(300, 300))


def main() -> None:
    rows = summarize()
    FIGURES.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES / "matrizes_confusao_6_execucoes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    png_path = FIGURES / "matrizes_confusao_6_execucoes.png"
    render(rows, png_path)
    for row in rows:
        individual_path = FIGURES / f"matriz_{row['model']}_{row['scenario']}.png"
        render_individual(row, individual_path)
    print(f"Resumo: {csv_path}")
    print(f"Figura: {png_path}")


if __name__ == "__main__":
    main()
