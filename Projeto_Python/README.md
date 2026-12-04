# Experimentos de detecção de deepfakes sob degradação visual

Projeto experimental do TCC para comparar EfficientNetB0 e ViT-B/16 na classificação
binária de imagens faciais reais e falsas. Os modelos são treinados e validados com as
imagens originais e avaliados em uma referência sem recompressão e em nove combinações
de resolução e qualidade JPEG.

## Organização

- `src`: implementação reutilizável do protocolo.
- `scripts`: pontos de entrada para auditoria, treinamento e avaliação.
- `tests`: testes automatizados que não executam treinamento completo.
- `configs`: parâmetros definitivos, preenchidos após os testes piloto.
- `outputs`: auditorias, checkpoints, métricas, logs e figuras.
- `../DATASET`: dataset original, mantido fora do código e sem modificações.

## Ordem prevista de execução

Os comandos abaixo documentam o fluxo, mas não devem ser executados antes da revisão
conjunta do código e da definição dos parâmetros piloto.

```powershell
# 1. Testes automatizados
python -m unittest discover -s tests -v

# 2. Auditoria completa do dataset
python -m scripts.validate_dataset

# 3. Geração não destrutiva dos manifests limpos
python -m scripts.build_clean_manifests

# 4. Piloto da EfficientNetB0: batch físico e efetivo iguais a 16
python -m scripts.train_model `
    --model efficientnet_b0 `
    --epochs 1 `
    --batch-size 16 `
    --gradient-accumulation-steps 1 `
    --learning-rate 0.0001 `
    --max-samples-per-class 500

# 5. Piloto da ViT-B/16: batch físico 4 e batch efetivo 16
python -m scripts.train_model `
    --model vit_b_16 `
    --epochs 1 `
    --batch-size 4 `
    --gradient-accumulation-steps 4 `
    --learning-rate 0.0001 `
    --max-samples-per-class 500

# 6. Avaliação do checkpoint, depois do treinamento definitivo
python -m scripts.evaluate_scenarios `
    --checkpoint outputs/checkpoints/efficientnet_b0/best.pt `
    --batch-size <BATCH_SIZE>
```

## Convenções metodológicas implementadas

- `Real = 0` e `Fake = 1`.
- Fake é a classe positiva para Precision, Recall e F1-score.
- A saída de cada modelo é um logit único.
- A perda prevista é `BCEWithLogitsLoss`.
- O limiar de classificação é 0,5.
- O checkpoint é escolhido pelo maior F1-score de validação.
- O cenário `original` não passa por recompressão JPEG.
- Cada cenário degradado parte novamente da imagem original.
- A qualidade JPEG 100 continua sendo uma recompressão e não é igual ao original.
- A subamostragem JPEG permanece fixa em 4:2:0.
- A interpolação bicúbica é usada nos redimensionamentos.
- O treinamento principal não aplica data augmentation.
- As imagens degradadas são geradas em memória e não substituem o dataset.
- O dataset original não é alterado durante a deduplicação.
- Os manifests preservam a prioridade `teste > validação > treino`.
- Duplicatas exatas são removidas logicamente antes dos experimentos.
- O treino deduplicado é balanceado de forma determinística com a semente 42.

## Registros produzidos

- `outputs/final/checkpoints/<modelo>/best.pt`: melhor checkpoint pelo F1 de validação.
- `outputs/final/metrics/<modelo>_training_history.csv`: métricas, tempo, vazão e pico de memória por época.
- `outputs/final/metadata/<modelo>_training_metadata.json`: configuração, ambiente, duração total, épocas, parada, manifests e hashes.
- `outputs/final/metrics/<modelo>_test_scenarios.csv`: métricas e tempo da referência e dos nove cenários.
- `outputs/final/metadata/<modelo>_evaluation_metadata.json`: ambiente, checkpoint, manifest e duração da avaliação.
- `outputs/final/metrics/model_summary.csv`: resumo de treinamento e dos cenários original e mais severo.
- `outputs/final/metrics/scenario_comparison.csv`: comparação direta dos dois modelos em cada cenário.
- `outputs/final/metadata/consolidation_metadata.json`: arquivos-fonte e hashes usados na consolidação.

