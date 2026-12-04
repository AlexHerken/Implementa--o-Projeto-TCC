"""Consolida os resultados finais dos dois modelos em tabelas comparáveis."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import OUTPUT_ROOT


MODELS = ("efficientnet_b0", "vit_b_16")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT / "final",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Nenhuma linha para gravar em {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    summaries: list[dict[str, object]] = []
    scenarios_by_model: dict[str, list[dict[str, str]]] = {}
    source_files: list[Path] = []

    for model_name in MODELS:
        training_metadata_path = (
            output_root / "metadata" / f"{model_name}_training_metadata.json"
        )
        evaluation_metadata_path = (
            output_root / "metadata" / f"{model_name}_evaluation_metadata.json"
        )
        scenarios_path = (
            output_root / "metrics" / f"{model_name}_test_scenarios.csv"
        )
        history_path = (
            output_root / "metrics" / f"{model_name}_training_history.csv"
        )
        source_files.extend(
            [
                training_metadata_path,
                evaluation_metadata_path,
                scenarios_path,
                history_path,
            ]
        )

        training = read_json(training_metadata_path)
        evaluation = read_json(evaluation_metadata_path)
        scenarios = read_csv(scenarios_path)
        history = read_csv(history_path)
        if training["status"] != "completed" or evaluation["status"] != "completed":
            raise RuntimeError(f"Execução incompleta para {model_name}")
        if len(scenarios) != 10:
            raise RuntimeError(
                f"{model_name} possui {len(scenarios)} cenários; eram esperados 10"
            )

        original = next(row for row in scenarios if row["scenario"] == "original")
        most_degraded = next(
            row for row in scenarios if row["scenario"] == "r64_q50"
        )
        config = training["training_config"]
        environment = training["environment"]
        total_training_seconds = float(training["total_training_time_seconds"])

        summaries.append(
            {
                "model": model_name,
                "requested_epochs": training["requested_epochs"],
                "epochs_completed": training["epochs_completed"],
                "best_epoch": training["best_epoch"],
                "stop_reason": training["stop_reason"],
                "total_training_time_seconds": total_training_seconds,
                "total_training_time_hours": total_training_seconds / 3600,
                "mean_epoch_time_seconds": sum(
                    float(row["epoch_time_seconds"]) for row in history
                ) / len(history),
                "best_validation_f1": training["best_validation_f1"],
                "physical_batch_size": config["batch_size"],
                "effective_batch_size": training["effective_batch_size"],
                "learning_rate": config["learning_rate"],
                "patience": config["patience"],
                "seed": config["seed"],
                "total_parameter_count": training["total_parameter_count"],
                "trainable_parameter_count": training["trainable_parameter_count"],
                "peak_gpu_memory_allocated_mb": training[
                    "peak_gpu_memory_allocated_mb"
                ],
                "gpu_name": environment["gpu_name"],
                "total_evaluation_time_seconds": evaluation[
                    "total_evaluation_time_seconds"
                ],
                "original_accuracy": original["accuracy"],
                "original_precision": original["precision"],
                "original_recall": original["recall"],
                "original_f1": original["f1_score"],
                "r64_q50_accuracy": most_degraded["accuracy"],
                "r64_q50_precision": most_degraded["precision"],
                "r64_q50_recall": most_degraded["recall"],
                "r64_q50_f1": most_degraded["f1_score"],
                "r64_q50_f1_drop_absolute": most_degraded["f1_drop_absolute"],
                "r64_q50_f1_drop_percent": most_degraded["f1_drop_percent"],
            }
        )
        scenarios_by_model[model_name] = scenarios

    reference_order = [row["scenario"] for row in scenarios_by_model[MODELS[0]]]
    for model_name in MODELS[1:]:
        model_order = [row["scenario"] for row in scenarios_by_model[model_name]]
        if model_order != reference_order:
            raise RuntimeError("A ordem dos cenários difere entre os modelos")

    comparison_rows: list[dict[str, object]] = []
    for scenario_index, scenario_name in enumerate(reference_order):
        first = scenarios_by_model[MODELS[0]][scenario_index]
        row: dict[str, object] = {
            "scenario": scenario_name,
            "resolution": first["resolution"],
            "jpeg_quality": first["jpeg_quality"],
        }
        for model_name in MODELS:
            source = scenarios_by_model[model_name][scenario_index]
            for metric in (
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "f1_drop_absolute",
                "f1_drop_percent",
                "scenario_time_seconds",
                "samples_per_second",
            ):
                row[f"{model_name}_{metric}"] = source[metric]
        row["f1_difference_vit_minus_efficientnet"] = (
            float(scenarios_by_model["vit_b_16"][scenario_index]["f1_score"])
            - float(
                scenarios_by_model["efficientnet_b0"][scenario_index]["f1_score"]
            )
        )
        comparison_rows.append(row)

    model_summary_path = output_root / "metrics" / "model_summary.csv"
    scenario_comparison_path = output_root / "metrics" / "scenario_comparison.csv"
    write_csv(model_summary_path, summaries)
    write_csv(scenario_comparison_path, comparison_rows)

    consolidation_metadata_path = (
        output_root / "metadata" / "consolidation_metadata.json"
    )
    metadata = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(MODELS),
        "source_files": [
            {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for path in source_files
        ],
        "model_summary_path": str(model_summary_path.resolve()),
        "scenario_comparison_path": str(scenario_comparison_path.resolve()),
    }
    with consolidation_metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Resumo dos modelos: {model_summary_path}")
    print(f"Comparação dos cenários: {scenario_comparison_path}")
    print(f"Metadados da consolidação: {consolidation_metadata_path}")


if __name__ == "__main__":
    main()
