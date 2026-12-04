"""Executa três repetições completas, preservando outputs/final (seed 42)."""

import csv
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import OUTPUT_ROOT, PROJECT_ROOT


SEEDS = (43, 44, 45)
MODELS = (
    ("efficientnet_b0", 16, 1),
    ("vit_b_16", 4, 4),
)
REPETITIONS_ROOT = OUTPUT_ROOT / "repetitions"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_training(root: Path, model: str, seed: int) -> bool:
    metadata_path = root / "metadata" / f"{model}_training_metadata.json"
    checkpoint_path = root / "checkpoints" / model / "best.pt"
    history_path = root / "metrics" / f"{model}_training_history.csv"
    if not metadata_path.exists():
        return False
    metadata = read_json(metadata_path)
    if metadata["status"] != "completed":
        raise RuntimeError(f"Treino parcial encontrado: {metadata_path}")
    if metadata["training_config"]["seed"] != seed:
        raise RuntimeError(f"Semente incorreta em {metadata_path}")
    if not checkpoint_path.is_file() or not history_path.is_file():
        raise RuntimeError(f"Artefatos de treinamento incompletos: {model}, seed {seed}")
    return True


def verify_evaluation(root: Path, model: str, seed: int) -> bool:
    metadata_path = root / "metadata" / f"{model}_evaluation_metadata.json"
    results_path = root / "metrics" / f"{model}_test_scenarios.csv"
    if not metadata_path.exists():
        return False
    metadata = read_json(metadata_path)
    if metadata["status"] != "completed" or metadata["seed"] != seed:
        raise RuntimeError(f"Avaliação incompatível: {metadata_path}")
    if metadata["scenario_count"] != 10 or metadata["samples_per_scenario"] != 10905:
        raise RuntimeError(f"Protocolo de teste alterado: {metadata_path}")
    if not results_path.is_file() or len(read_csv(results_path)) != 10:
        raise RuntimeError(f"Métricas de teste incompletas: {results_path}")
    return True


def run_command(args: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, "-m", *args],
            cwd=PROJECT_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(f"Comando terminou com código {process.returncode}; log: {log_path}")


def consolidate() -> None:
    """Compara quatro sementes sem misturar os resultados individuais."""
    baseline = OUTPUT_ROOT / "final"
    run_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    metrics = ("accuracy", "precision", "recall", "f1_score", "f1_drop_percent")

    for model, _, _ in MODELS:
        runs: dict[int, dict[str, dict[str, str]]] = {}
        reference_train = read_json(baseline / "metadata" / f"{model}_training_metadata.json")
        reference_eval = read_json(baseline / "metadata" / f"{model}_evaluation_metadata.json")
        reference_train_manifest = reference_train["train_dataset"]["manifest_sha256"]
        reference_validation_manifest = reference_train["validation_dataset"]["manifest_sha256"]
        reference_test_manifest = reference_eval["test_manifest_sha256"]

        for seed in (42, *SEEDS):
            root = baseline if seed == 42 else REPETITIONS_ROOT / f"seed_{seed}"
            training = read_json(root / "metadata" / f"{model}_training_metadata.json")
            evaluation = read_json(root / "metadata" / f"{model}_evaluation_metadata.json")
            scenarios = read_csv(root / "metrics" / f"{model}_test_scenarios.csv")
            if training["status"] != "completed" or evaluation["status"] != "completed":
                raise RuntimeError(f"Execução incompleta: {model}, seed {seed}")
            if training["training_config"]["seed"] != seed or evaluation["seed"] != seed:
                raise RuntimeError(f"Semente incompatível: {model}, seed {seed}")
            if (
                training["train_dataset"]["manifest_sha256"] != reference_train_manifest
                or training["validation_dataset"]["manifest_sha256"] != reference_validation_manifest
                or evaluation["test_manifest_sha256"] != reference_test_manifest
            ):
                raise RuntimeError(f"Manifests diferentes: {model}, seed {seed}")
            if len(scenarios) != 10 or any(int(row["sample_count"]) != 10905 for row in scenarios):
                raise RuntimeError(f"Teste incompleto: {model}, seed {seed}")
            runs[seed] = {row["scenario"]: row for row in scenarios}
            run_rows.append({
                "model": model,
                "seed": seed,
                "epochs_completed": training["epochs_completed"],
                "best_epoch": training["best_epoch"],
                "best_validation_f1": training["best_validation_f1"],
                "training_time_seconds": training["total_training_time_seconds"],
                "evaluation_time_seconds": evaluation["total_evaluation_time_seconds"],
                "original_accuracy": runs[seed]["original"]["accuracy"],
                "original_precision": runs[seed]["original"]["precision"],
                "original_recall": runs[seed]["original"]["recall"],
                "original_f1": runs[seed]["original"]["f1_score"],
                "r64_q50_accuracy": runs[seed]["r64_q50"]["accuracy"],
                "r64_q50_precision": runs[seed]["r64_q50"]["precision"],
                "r64_q50_recall": runs[seed]["r64_q50"]["recall"],
                "r64_q50_f1": runs[seed]["r64_q50"]["f1_score"],
                "r64_q50_f1_drop_percent": runs[seed]["r64_q50"]["f1_drop_percent"],
                "output_root": str(root.resolve()),
            })

        order = list(runs[42])
        if any(list(runs[seed]) != order for seed in SEEDS):
            raise RuntimeError(f"Ordem dos cenários difere entre execuções: {model}")
        for scenario in order:
            row: dict[str, object] = {"model": model, "scenario": scenario, "n": 4}
            for metric in metrics:
                values = [float(runs[seed][scenario][metric]) for seed in (42, *SEEDS)]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_sd"] = statistics.stdev(values)
                for seed, value in zip((42, *SEEDS), values):
                    row[f"{metric}_seed_{seed}"] = value
            comparison_rows.append(row)

    write_csv(REPETITIONS_ROOT / "run_summary.csv", run_rows)
    write_csv(REPETITIONS_ROOT / "comparison_by_scenario.csv", comparison_rows)
    save_json(REPETITIONS_ROOT / "comparison_metadata.json", {
        "status": "completed",
        "generated_at_utc": now(),
        "seeds": [42, *SEEDS],
        "models": [model for model, _, _ in MODELS],
        "standard_deviation": "sample (n-1)",
        "same_manifests_verified": True,
        "samples_per_scenario": 10905,
    })


def main() -> None:
    REPETITIONS_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = REPETITIONS_ROOT / "runner.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Já existe um runner ou lock pendente: {lock_path}") from error
    with os.fdopen(lock_fd, "w", encoding="utf-8") as lock:
        lock.write(f"pid={os.getpid()} started_at_utc={now()}\n")

    status_path = REPETITIONS_ROOT / "status.json"
    status: dict[str, object] = {
        "status": "running", "started_at_utc": now(), "updated_at_utc": now(),
        "current_stage": None, "completed_stages": [], "seeds": list(SEEDS),
    }
    try:
        save_json(status_path, status)
        for seed in SEEDS:
            root = REPETITIONS_ROOT / f"seed_{seed}"
            for model, batch, accumulation in MODELS:
                stages = (
                    (
                        "training",
                        lambda: verify_training(root, model, seed),
                        ["scripts.train_model", "--model", model, "--epochs", "20",
                         "--batch-size", str(batch), "--gradient-accumulation-steps",
                         str(accumulation), "--learning-rate", "0.0001", "--patience",
                         "5", "--seed", str(seed), "--output-root", str(root)],
                    ),
                    (
                        "evaluation",
                        lambda: verify_evaluation(root, model, seed),
                        ["scripts.evaluate_scenarios", "--checkpoint",
                         str(root / "checkpoints" / model / "best.pt"),
                         "--batch-size", str(batch), "--seed", str(seed),
                         "--output-root", str(root)],
                    ),
                )
                for stage, verify, args in stages:
                    label = f"seed_{seed}/{model}/{stage}"
                    status["current_stage"] = label
                    status["updated_at_utc"] = now()
                    save_json(status_path, status)
                    if not verify():
                        run_command(args, root / "logs" / f"{model}_{stage}.log")
                    if not verify():
                        raise RuntimeError(f"Etapa sem artefatos válidos: {label}")
                    status["completed_stages"].append(label)
                    status["updated_at_utc"] = now()
                    save_json(status_path, status)

        status["current_stage"] = "consolidation"
        status["updated_at_utc"] = now()
        save_json(status_path, status)
        consolidate()
        status["status"] = "completed"
        status["current_stage"] = None
        status["completed_at_utc"] = now()
        status["updated_at_utc"] = now()
        save_json(status_path, status)
    except Exception as error:
        status["status"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        status["updated_at_utc"] = now()
        save_json(status_path, status)
        raise
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
