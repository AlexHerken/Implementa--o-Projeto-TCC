"""Reavalia os checkpoints completos e preserva os escores individuais para a ROC."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.config import CLEAN_MANIFEST_ROOT, DATASET_ROOT, OUTPUT_ROOT
from src.dataset import FaceImageDataset, build_data_loader, build_preprocess_transform
from src.degradations import build_evaluation_scenarios
from src.evaluation import load_trained_model


DESTINATION = OUTPUT_ROOT / "roc_banca"
MANIFEST = CLEAN_MANIFEST_ROOT / "test_unique.csv"
SEEDS = range(42, 48)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_execution(model_name, seed):
    root = OUTPUT_ROOT / "final" if seed == 42 else OUTPUT_ROOT / "repetitions" / f"seed_{seed}"
    meta = json.loads((root / "metadata" / f"{model_name}_evaluation_metadata.json").read_text())
    path = root / "checkpoints" / model_name / "best.pt"
    if sha256(path) != meta["checkpoint_sha256"] or sha256(MANIFEST) != meta["test_manifest_sha256"]:
        raise ValueError(f"Checkpoint ou manifest divergente: {model_name}, semente {seed}")
    if (meta["model_name"], meta["seed"], meta["classification_threshold"]) != (model_name, seed, 0.5):
        raise ValueError(f"Metadados inconsistentes: {model_name}, semente {seed}")
    with (root / "metrics" / f"{model_name}_test_scenarios.csv").open(newline="") as file:
        original = {row["scenario"]: row for row in csv.DictReader(file)}
    return path, meta, original


def save_scores(path, names, targets, logits, predictions, reference):
    counts = {
        "true_positive": int(np.sum((targets == 1) & predictions)),
        "true_negative": int(np.sum((targets == 0) & ~predictions)),
        "false_positive": int(np.sum((targets == 0) & predictions)),
        "false_negative": int(np.sum((targets == 1) & ~predictions)),
    }
    if len(names) != int(reference["sample_count"]) or not np.isfinite(logits).all():
        raise ValueError(f"Amostras ou escores inválidos em {path}")
    differences = {key: n - int(reference[key]) for key, n in counts.items() if n != int(reference[key])}
    # Preserva a evidência inclusive em caso de diferença para diagnóstico.
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("relative_path", "label", "logit_fake", "prediction_at_0_5"))
        writer.writerows(zip(names, targets, logits, predictions.astype(np.uint8), strict=True))
    tmp.replace(path)
    return differences


@torch.no_grad()
def evaluate(model_name, device):
    folder = DESTINATION / model_name
    folder.mkdir(parents=True, exist_ok=True)
    records = {seed: read_execution(model_name, seed) for seed in SEEDS}
    models = {seed: load_trained_model(record[0], device=device)[0] for seed, record in records.items()}
    settings = {(m["batch_size"], m["mixed_precision"], m["num_workers"]) for _, m, _ in records.values()}
    if len(settings) != 1:
        raise ValueError("Parâmetros de inferência diferentes entre sementes")
    batch_size, amp, workers = settings.pop()
    for scenario in build_evaluation_scenarios():
        active = []
        for seed in SEEDS:
            path = folder / f"seed_{seed}_{scenario.name}.csv.gz"
            stamp = folder / f"seed_{seed}_{scenario.name}.json"
            if path.is_file() and stamp.is_file():
                saved = json.loads(stamp.read_text())
                if saved["checkpoint_sha256"] == records[seed][1]["checkpoint_sha256"] and saved["manifest_sha256"] == records[seed][1]["test_manifest_sha256"] and saved["scores_sha256"] == sha256(path):
                    continue
            active.append(seed)
        if not active:
            continue
        dataset = FaceImageDataset(DATASET_ROOT / "Test", transform=build_preprocess_transform(),
                                   degradation=scenario, manifest_path=MANIFEST)
        loader = build_data_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, seed=42)
        # Todas as sementes recebem o mesmo lote. O pré-processamento do teste é determinístico.
        names = [s.path.relative_to(DATASET_ROOT).as_posix() for s in dataset.samples]
        labels = []
        logits = {seed: [] for seed in active}
        decisions = {seed: [] for seed in active}
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            labels.append(targets.to(torch.uint8))
            with torch.autocast(device_type=device.type, enabled=amp):
                batch_scores = {seed: models[seed](images).squeeze(1) for seed in active}
            for seed, scores in batch_scores.items():
                logits[seed].append(scores.detach())
                # Reproduz inclusive o arredondamento da sigmoide no dtype da avaliação histórica.
                decisions[seed].append(torch.sigmoid(scores) >= 0.5)
        targets = torch.cat(labels).numpy()
        if not np.array_equal(targets, [s.label for s in dataset.samples]):
            raise ValueError("Ordem dos rótulos divergente da ordem dos caminhos")
        for seed in active:
            stem = f"seed_{seed}_{scenario.name}"
            path = folder / f"{stem}.csv.gz"
            differences = save_scores(path, names, targets, torch.cat(logits[seed]).float().cpu().numpy(),
                                      torch.cat(decisions[seed]).cpu().numpy(), records[seed][2][scenario.name])
            metadata = dict(model=model_name, seed=seed, scenario=scenario.name, samples=len(names),
                            checkpoint_sha256=records[seed][1]["checkpoint_sha256"],
                            manifest_sha256=records[seed][1]["test_manifest_sha256"],
                            scores_sha256=sha256(path), count_differences= differences,
                            device=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                            batch_size=batch_size, mixed_precision=amp, score="logit_fake")
            stamp = folder / f"{stem}.json"
            temporary = stamp.with_suffix(".part")
            temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            temporary.replace(stamp)
            print(model_name, seed, scenario.name, len(names), "diferenças:", differences, flush=True)
        del loader


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("A reavaliação requer a GPU CUDA.")
    for architecture in ("efficientnet_b0", "vit_b_16"):
        evaluate(architecture, torch.device("cuda"))
