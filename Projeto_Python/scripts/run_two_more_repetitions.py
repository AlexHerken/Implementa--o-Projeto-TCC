"""Executa as sementes 46 e 47 e consolida as seis execuções do TCC."""

import os
import statistics
from pathlib import Path

from scripts.run_three_repetitions import (
    MODELS,
    REPETITIONS_ROOT,
    now,
    read_csv,
    read_json,
    run_command,
    save_json,
    verify_evaluation,
    verify_training,
    write_csv,
)
from src.config import OUTPUT_ROOT


NEW_SEEDS = (46, 47)
ALL_SEEDS = (42, 43, 44, 45, *NEW_SEEDS)
METRICS = ("accuracy", "precision", "recall", "f1_score", "f1_drop_percent")


def run_root(seed: int) -> Path:
    return OUTPUT_ROOT / "final" if seed == 42 else REPETITIONS_ROOT / f"seed_{seed}"


def consolidate_six() -> None:
    """Preserva o consolidado anterior e cria outro para as seis sementes."""
    summary_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []

    for model, _, _ in MODELS:
        baseline_root = run_root(42)
        baseline_train = read_json(
            baseline_root / "metadata" / f"{model}_training_metadata.json"
        )
        baseline_eval = read_json(
            baseline_root / "metadata" / f"{model}_evaluation_metadata.json"
        )
        expected_config = {
            key: value for key, value in baseline_train["training_config"].items()
            if key != "seed"
        }
        expected_manifests = (
            baseline_train["train_dataset"]["manifest_sha256"],
            baseline_train["validation_dataset"]["manifest_sha256"],
            baseline_eval["test_manifest_sha256"],
        )
        runs: dict[int, dict[str, dict[str, str]]] = {}

        for seed in ALL_SEEDS:
            root = run_root(seed)
            training = read_json(root / "metadata" / f"{model}_training_metadata.json")
            evaluation = read_json(root / "metadata" / f"{model}_evaluation_metadata.json")
            scenarios = read_csv(root / "metrics" / f"{model}_test_scenarios.csv")
            if training["status"] != "completed" or evaluation["status"] != "completed":
                raise RuntimeError(f"Execução incompleta: {model}, seed {seed}")
            if training["training_config"]["seed"] != seed or evaluation["seed"] != seed:
                raise RuntimeError(f"Semente incorreta: {model}, seed {seed}")
            config = {
                key: value for key, value in training["training_config"].items()
                if key != "seed"
            }
            if config != expected_config:
                raise RuntimeError(f"Configuração diferente: {model}, seed {seed}")
            manifests = (
                training["train_dataset"]["manifest_sha256"],
                training["validation_dataset"]["manifest_sha256"],
                evaluation["test_manifest_sha256"],
            )
            if manifests != expected_manifests:
                raise RuntimeError(f"Manifests diferentes: {model}, seed {seed}")
            if (
                len(scenarios) != 10
                or evaluation["scenario_count"] != 10
                or evaluation["samples_per_scenario"] != 10905
                or any(int(row["sample_count"]) != 10905 for row in scenarios)
            ):
                raise RuntimeError(f"Teste incompleto: {model}, seed {seed}")
            runs[seed] = {row["scenario"]: row for row in scenarios}
            if len(runs[seed]) != 10:
                raise RuntimeError(f"Cenário duplicado: {model}, seed {seed}")
            summary_rows.append({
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

        scenario_order = list(runs[42])
        if any(list(runs[seed]) != scenario_order for seed in ALL_SEEDS):
            raise RuntimeError(f"Cenários diferentes entre execuções: {model}")
        for scenario in scenario_order:
            row: dict[str, object] = {
                "model": model, "scenario": scenario, "n": len(ALL_SEEDS)
            }
            for metric in METRICS:
                values = [float(runs[seed][scenario][metric]) for seed in ALL_SEEDS]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_sd"] = statistics.stdev(values)
                for seed, value in zip(ALL_SEEDS, values):
                    row[f"{metric}_seed_{seed}"] = value
            comparison_rows.append(row)

    write_csv(REPETITIONS_ROOT / "run_summary_6_seeds.csv", summary_rows)
    write_csv(REPETITIONS_ROOT / "comparison_by_scenario_6_seeds.csv", comparison_rows)
    save_json(REPETITIONS_ROOT / "comparison_metadata_6_seeds.json", {
        "status": "completed",
        "generated_at_utc": now(),
        "seeds": list(ALL_SEEDS),
        "models": [model for model, _, _ in MODELS],
        "standard_deviation": "sample (n-1)",
        "same_manifests_and_training_config_verified": True,
        "samples_per_scenario": 10905,
    })


def main() -> None:
    REPETITIONS_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = REPETITIONS_ROOT / "runner_46_47.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Runner ativo ou lock pendente: {lock_path}") from error
    with os.fdopen(lock_fd, "w", encoding="utf-8") as lock:
        lock.write(f"pid={os.getpid()} started_at_utc={now()}\n")

    status_path = REPETITIONS_ROOT / "status_46_47.json"
    status: dict[str, object] = {
        "status": "running", "started_at_utc": now(), "updated_at_utc": now(),
        "current_stage": None, "completed_stages": [], "seeds": list(NEW_SEEDS),
    }
    try:
        save_json(status_path, status)
        for seed in NEW_SEEDS:
            root = run_root(seed)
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
                        raise RuntimeError(f"Artefatos inválidos: {label}")
                    status["completed_stages"].append(label)
                    status["updated_at_utc"] = now()
                    save_json(status_path, status)

        status["current_stage"] = "consolidation"
        status["updated_at_utc"] = now()
        save_json(status_path, status)
        consolidate_six()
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
