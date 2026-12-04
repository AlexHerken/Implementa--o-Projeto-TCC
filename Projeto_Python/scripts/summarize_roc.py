"""Confere os escores com os CSVs históricos e consolida a análise ROC da banca.

Requer NumPy, scikit-learn e Matplotlib. Não utiliza GPU nem altera checkpoints.
"""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


OUTPUT = Path(__file__).resolve().parents[1] / "outputs"
ROC = OUTPUT / "roc_banca"
NAMES = {"efficientnet_b0": "EfficientNetB0", "vit_b_16": "ViT-B/16"}
SCENARIOS = ["original", *(f"r{r}_q{q}" for r in (256, 128, 64) for q in (100, 75, 50))]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def both_sides(fpr, tpr, grid):
    """Interpola os segmentos inclinados e mantém os saltos verticais da ROC empírica."""
    first = np.searchsorted(fpr, grid, side="left")
    last = np.searchsorted(fpr, grid, side="right") - 1
    exact = fpr[first] == grid
    below = np.interp(grid, fpr, tpr)
    above = below.copy()
    below[exact] = tpr[first[exact]]
    above[exact] = tpr[last[exact]]
    return np.column_stack((below, above)).ravel()


def main():
    manifest_file = OUTPUT / "dataset_audit" / "manifests" / "test_unique.csv"
    with manifest_file.open(encoding="utf-8") as f:
        manifest = {r["relative_path"]: int(r["label"]) for r in csv.DictReader(f)}
    if len(manifest) != 10905 or sum(manifest.values()) != 5492:
        raise ValueError("Manifest de teste inesperado")
    manifest_hash = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    grouped = {}
    curves = {}
    rows = []
    for model in NAMES:
        for seed in range(42,48):
            root = OUTPUT / "final" if seed == 42 else OUTPUT / "repetitions" / f"seed_{seed}"
            with (root / "metrics" / f"{model}_test_scenarios.csv").open() as f:
                historical = {r["scenario"]: r for r in csv.DictReader(f)}
            source = json.loads((root / "metadata" / f"{model}_evaluation_metadata.json").read_text())
            for scenario in SCENARIOS:
                stem = ROC / model / f"seed_{seed}_{scenario}"
                meta = json.loads(stem.with_suffix(".json").read_text())
                datafile = stem.with_suffix(".csv.gz")
                if (meta["model"], meta["scenario"], meta["seed"]) != (model, scenario, seed):
                    raise ValueError(f"Identificação divergente em {stem}")
                if meta["scores_sha256"] != hashlib.sha256(datafile.read_bytes()).hexdigest() or meta["manifest_sha256"] != manifest_hash or meta["checkpoint_sha256"] != source["checkpoint_sha256"]:
                    raise ValueError(f"Hash divergente em {stem}")
                with gzip.open(datafile,"rt",encoding="utf-8") as f:
                    data = list(csv.DictReader(f))
                labels = np.array([int(r["label"]) for r in data])
                scores = np.array([float(r["logit_fake"]) for r in data])
                predictions = np.array([int(r["prediction_at_0_5"]) for r in data])
                images = [r["relative_path"] for r in data]
                if len(images) != len(manifest) or dict(zip(images, labels, strict=True)) != manifest or not np.isfinite(scores).all():
                    raise ValueError(f"Seleção ou escores divergentes em {stem}")
                counts = [int(np.sum((labels==a) & (predictions==b))) for a,b in [(0,0),(0,1),(1,0),(1,1)]]
                expected = [int(historical[scenario][k]) for k in ("true_negative","false_positive","false_negative","true_positive")]
                if counts != expected:
                    raise ValueError(f"Matriz divergente em {stem}: {counts} vs. {expected}")
                area = float(roc_auc_score(labels,scores))
                # Probabilidade de ordenar uma Fake acima de uma Real, com meio crédito nos empates.
                real = np.sort(scores[labels==0])
                fake = scores[labels==1]
                left = np.searchsorted(real, fake, side="left")
                right = np.searchsorted(real, fake, side="right")
                pair_area = np.mean((left + right) / (2*len(real)))
                if not np.isclose(area, pair_area, atol=1e-12, rtol=0):
                    raise ValueError(f"Cálculos de AUC divergentes em {stem}")
                rows.append(dict(model=model,seed=seed,scenario=scenario,auc_roc=area,
                                 true_negative=counts[0],false_positive=counts[1],
                                 false_negative=counts[2],true_positive=counts[3],
                                 median_logit_real=float(np.median(real)),
                                 median_logit_fake=float(np.median(fake))))
                grouped.setdefault((model, scenario),[]).append(area)
                if scenario in ("original","r64_q50"):
                    fpr,tpr,_ = roc_curve(labels,scores,drop_intermediate=False)
                    curves.setdefault((model,scenario),[]).append((fpr,tpr))

    save_csv(ROC / "auc_por_execucao.csv", rows)
    summary = [dict(model=m,scenario=s,n=len(v),auc_mean=np.mean(v),auc_sample_sd=np.std(v,ddof=1))
               for (m,s),v in grouped.items()]
    save_csv(ROC / "auc_media_por_condicao.csv",summary)
    fig, axes = plt.subplots(1,2,figsize=(8.1,4.1),sharex=True,sharey=True,layout="constrained")
    plt.rcParams["pdf.fonttype"] = 42
    points = []
    for ax,(model,title) in zip(axes,NAMES.items(),strict=True):
        ax.plot([0,1],[0,1],color="#999999",ls=":",lw=0.9)
        for scenario,label,color,ls in [("original","Original","#163e63","-"),("r64_q50","64 × 64 / Q50","#a74720","--")]:
            series=curves[model,scenario]
            grid=np.unique(np.concatenate([x for x,_ in series]))
            xmean=np.repeat(grid,2)
            ymean=np.mean([both_sides(x,y,grid) for x,y in series],axis=0)
            auc=np.mean(grouped[model,scenario])
            if abs(np.trapezoid(ymean,xmean)-auc)>1e-10:
                raise ValueError("A área da curva média diverge da média das áreas")
            ax.plot(xmean,ymean,color=color,ls=ls,lw=1.9,
                    label=f"{label}  ({auc:.4f})".replace(".",","))
            points.extend(dict(model=model,scenario=scenario,fpr=x,tpr_mean=y) for x,y in zip(xmean,ymean,strict=True))
        ax.set(xlim=(0,1),ylim=(0,1.015),aspect="equal",title=title,xlabel="Taxa de falsos positivos")
        ticks = np.linspace(0,1,6)
        labels = [f"{x:.1f}".replace(".",",") for x in ticks]
        ax.set_xticks(ticks,labels)
        ax.set_yticks(ticks,labels)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="lower right",frameon=False,fontsize=9)
    axes[0].set_ylabel("Taxa de verdadeiros positivos")
    fig.savefig(ROC / "curvas_roc.pdf",bbox_inches="tight")
    fig.savefig(ROC / "curvas_roc.png",dpi=320,bbox_inches="tight")
    plt.close(fig)
    save_csv(ROC / "curvas_medias.csv", points)
    print(f"{len(rows)} avaliações conferidas. Resultados em {ROC}",flush=True)


if __name__=="__main__":
    main()
