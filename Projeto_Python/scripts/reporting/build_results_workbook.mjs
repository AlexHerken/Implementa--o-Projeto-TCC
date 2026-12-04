import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, "..", "..");
const METRICS_DIR = path.join(PROJECT_ROOT, "outputs", "final", "metrics");
const REPORT_DIR = path.join(PROJECT_ROOT, "outputs", "final", "reporting");
const PREVIEW_DIR = path.join(REPORT_DIR, "previews");
const FIGURE_DIR = path.join(PROJECT_ROOT, "outputs", "final", "figures");
const OUTPUT_XLSX = path.join(REPORT_DIR, "resultados_experimentos.xlsx");

const COLORS = {
  navy: "#1F4E78",
  navyLight: "#D9EAF7",
  blue: "#1F77B4",
  orange: "#D55E00",
  gray: "#666666",
  grid: "#D9D9D9",
  light: "#F3F6F8",
  white: "#FFFFFF",
};

const FONT = "Arial";

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') {
        quoted = false;
      } else {
        field += char;
      }
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n") {
      row.push(field.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += char;
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field.replace(/\r$/, ""));
    rows.push(row);
  }

  const [headers, ...data] = rows.filter((item) => item.some((value) => value !== ""));
  return data.map((values) => Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""])));
}

function number(value) {
  if (value === "" || value === null || value === undefined) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function shortScenarioLabel(id) {
  if (id === "original") return "Original";
  const match = /^r(\d+)_q(\d+)$/.exec(id);
  return match ? `${match[1]}-Q${match[2]}` : id;
}

function fullScenarioLabel(id) {
  if (id === "original") return "Original (sem recompressão)";
  const match = /^r(\d+)_q(\d+)$/.exec(id);
  return match ? `${match[1]} × ${match[1]} — JPEG Q${match[2]}` : id;
}

function styleTitle(sheet, address, text, subtitle = null) {
  sheet.getRange(address).values = [[text]];
  sheet.getRange(address).format = {
    font: { name: FONT, size: 15, bold: true, color: COLORS.navy },
    verticalAlignment: "center",
  };
  sheet.getRange(address).format.rowHeight = 28;
  if (subtitle) {
    const row = Number(address.match(/\d+/)[0]) + 1;
    sheet.getRange(`A${row}`).values = [[subtitle]];
    sheet.getRange(`A${row}`).format = {
      font: { name: FONT, size: 10, italic: true, color: COLORS.gray },
    };
  }
}

function styleHeader(range) {
  range.format = {
    fill: COLORS.navy,
    font: { name: FONT, size: 10, bold: true, color: COLORS.white },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "all", style: "thin", color: COLORS.grid },
  };
  range.format.rowHeight = 34;
}

function styleBody(range) {
  range.format = {
    font: { name: FONT, size: 10, color: "#222222" },
    verticalAlignment: "center",
    borders: { preset: "all", style: "thin", color: COLORS.grid },
  };
}

function styleSource(sheet, address, text) {
  sheet.getRange(address).values = [[text]];
  sheet.getRange(address).format = {
    font: { name: FONT, size: 9, italic: true, color: COLORS.gray },
    wrapText: true,
  };
}

function styleLineChart(chart, { title, xTitle, yTitle, yFormat }) {
  chart.title = title;
  chart.titleTextStyle.fontSize = 12;
  chart.titleTextStyle.typeface = FONT;
  chart.legend = { position: "top", textStyle: { typeface: FONT, fontSize: 10 } };
  chart.xAxis = { axisType: "textAxis", textStyle: { typeface: FONT, fontSize: 9 } };
  chart.yAxis = {
    numberFormatCode: yFormat,
    numberFormatSourceLinked: false,
    textStyle: { typeface: FONT, fontSize: 9 },
  };
  chart.xAxis.title.text = xTitle;
  chart.yAxis.title.text = yTitle;

  const series = chart.series.items;
  if (series[0]) series[0].line = { fill: COLORS.blue, style: "solid", width: 2 };
  if (series[1]) series[1].line = { fill: COLORS.orange, style: "solid", width: 2 };
}

async function saveRender(workbook, sheetName, outputPath, scale = 1.5) {
  const image = await workbook.render({
    sheetName,
    autoCrop: "all",
    headers: false,
    scale,
    format: "png",
  });
  await fs.writeFile(outputPath, new Uint8Array(await image.arrayBuffer()));
}

await fs.mkdir(PREVIEW_DIR, { recursive: true });
await fs.mkdir(FIGURE_DIR, { recursive: true });

const [modelText, scenarioText, efficientText, vitText] = await Promise.all([
  fs.readFile(path.join(METRICS_DIR, "model_summary.csv"), "utf8"),
  fs.readFile(path.join(METRICS_DIR, "scenario_comparison.csv"), "utf8"),
  fs.readFile(path.join(METRICS_DIR, "efficientnet_b0_training_history.csv"), "utf8"),
  fs.readFile(path.join(METRICS_DIR, "vit_b_16_training_history.csv"), "utf8"),
]);

const models = parseCsv(modelText);
const scenarios = parseCsv(scenarioText);
const efficientHistory = parseCsv(efficientText);
const vitHistory = parseCsv(vitText);
const modelByName = Object.fromEntries(models.map((model) => [model.model, model]));
const efficient = modelByName.efficientnet_b0;
const vit = modelByName.vit_b_16;

if (!efficient || !vit || scenarios.length !== 10) {
  throw new Error("Os CSVs consolidados não apresentam os dois modelos e os dez cenários esperados.");
}

const workbook = Workbook.create();
const summary = workbook.worksheets.add("Resumo");
const scenarioSheet = workbook.worksheets.add("Cenários");
const training = workbook.worksheets.add("Treinamento");
const figureF1 = workbook.worksheets.add("Figura_F1");
const figureDrop = workbook.worksheets.add("Figura_Queda");
const figureValidation = workbook.worksheets.add("Figura_Validação");

for (const sheet of [summary, scenarioSheet, training, figureF1, figureDrop, figureValidation]) {
  sheet.showGridLines = false;
}
summary.tabColor = COLORS.navy;
scenarioSheet.tabColor = COLORS.blue;
training.tabColor = COLORS.orange;

// Resumo executivo dos experimentos.
styleTitle(
  summary,
  "A1",
  "Resultados dos experimentos de detecção de deepfakes",
  "Classe positiva: fake. Modelos treinados/validados com imagens originais e avaliados em dez cenários de teste."
);

summary.getRange("A4:C4").values = [["Indicador", "EfficientNetB0", "ViT-B/16"]];
styleHeader(summary.getRange("A4:C4"));
summary.getRange("A5:C13").values = [
  ["Melhor F1-score de validação", number(efficient.best_validation_f1), number(vit.best_validation_f1)],
  ["Épocas concluídas", number(efficient.epochs_completed), number(vit.epochs_completed)],
  ["Melhor época", number(efficient.best_epoch), number(vit.best_epoch)],
  ["Tempo total de treinamento (h)", number(efficient.total_training_time_hours), number(vit.total_training_time_hours)],
  ["Parâmetros treináveis", number(efficient.trainable_parameter_count), number(vit.trainable_parameter_count)],
  ["Pico de VRAM alocada (MB)", number(efficient.peak_gpu_memory_allocated_mb), number(vit.peak_gpu_memory_allocated_mb)],
  ["F1-score — imagens originais", number(efficient.original_f1), number(vit.original_f1)],
  ["F1-score — 64 × 64 / Q50", number(efficient.r64_q50_f1), number(vit.r64_q50_f1)],
  ["Queda relativa do F1 — 64 × 64 / Q50", number(efficient.r64_q50_f1_drop_percent) / 100, number(vit.r64_q50_f1_drop_percent) / 100],
];
styleBody(summary.getRange("A5:C13"));
summary.getRange("B5:C5").format.numberFormat = "0.0000";
summary.getRange("B6:C7").format.numberFormat = "0";
summary.getRange("B8:C8").format.numberFormat = "0.00";
summary.getRange("B9:C9").format.numberFormat = "#,##0";
summary.getRange("B10:C10").format.numberFormat = "0.00";
summary.getRange("B11:C12").format.numberFormat = "0.0000";
summary.getRange("B13:C13").format.numberFormat = "0.00%";
summary.getRange("A5:A13").format.fill = COLORS.light;

summary.getRange("A16:B16").values = [["Comparação derivada", "Resultado"]];
styleHeader(summary.getRange("A16:B16"));
summary.getRange("A17:A20").values = [
  ["Vantagem do ViT no F1 original (p.p.)"],
  ["Vantagem do ViT no F1 em 64 × 64 / Q50 (p.p.)"],
  ["Relação do tempo de treinamento — ViT/EfficientNet"],
  ["Relação de parâmetros treináveis — ViT/EfficientNet"],
];
summary.getRange("B17:B20").formulas = [
  ["=(C11-B11)*100"],
  ["=(C12-B12)*100"],
  ["=C8/B8"],
  ["=C9/B9"],
];
styleBody(summary.getRange("A17:B20"));
summary.getRange("A17:A20").format.fill = COLORS.light;
summary.getRange("B17:B18").format.numberFormat = "0.00";
summary.getRange("B19:B20").format.numberFormat = "0.00\"×\"";

summary.getRange("A23:C25").values = [
  ["Leitura principal", "O ViT-B/16 apresentou maior F1-score nos dez cenários avaliados, com maior resistência à degradação no cenário mais severo.", null],
  ["Custo computacional", "O ganho de robustez veio acompanhado de tempo de treinamento e número de parâmetros substancialmente maiores.", null],
  ["Cautela interpretativa", "A diferença entre o melhor resultado de validação e o teste original deve ser discutida como evidência de generalização, sem atribuir causa não testada.", null],
];
summary.mergeCells("B23:C23");
summary.mergeCells("B24:C24");
summary.mergeCells("B25:C25");
styleBody(summary.getRange("A23:C25"));
summary.getRange("A23:A25").format = {
  fill: COLORS.navyLight,
  font: { name: FONT, size: 10, bold: true, color: COLORS.navy },
  verticalAlignment: "center",
  borders: { preset: "all", style: "thin", color: COLORS.grid },
};
summary.getRange("B23:C25").format.wrapText = true;
summary.getRange("A23:C25").format.rowHeight = 58;
styleSource(summary, "A28", "Fonte: Elaborado pelo autor (2026), com base nos resultados dos experimentos.");
summary.mergeCells("A28:N28");
summary.getRange("A28:N28").format.rowHeight = 20;

summary.getRange("A:A").format.columnWidth = 43;
summary.getRange("B:C").format.columnWidth = 18;
summary.getRange("D:D").format.columnWidth = 3;
summary.getRange("E:N").format.columnWidth = 11;

// Tabela por cenário.
styleTitle(
  scenarioSheet,
  "A1",
  "Desempenho por cenário de teste",
  "Cada cenário utiliza os mesmos exemplos e rótulos; a degradação foi aplicada a imagens reais e falsas."
);
const scenarioHeaders = [
  "ID",
  "Cenário",
  "Resolução (px)",
  "Qualidade JPEG",
  "Accuracy — EfficientNet",
  "Precision — EfficientNet",
  "Recall — EfficientNet",
  "F1 — EfficientNet",
  "Queda F1 — EfficientNet (%)",
  "Tempo — EfficientNet (s)",
  "Accuracy — ViT",
  "Precision — ViT",
  "Recall — ViT",
  "F1 — ViT",
  "Queda F1 — ViT (%)",
  "Tempo — ViT (s)",
  "Diferença F1 — ViT − EfficientNet",
];
scenarioSheet.getRange("A4:Q4").values = [scenarioHeaders];
styleHeader(scenarioSheet.getRange("A4:Q4"));
const scenarioRows = scenarios.map((row) => [
  row.scenario,
  fullScenarioLabel(row.scenario),
  number(row.resolution),
  number(row.jpeg_quality),
  number(row.efficientnet_b0_accuracy),
  number(row.efficientnet_b0_precision),
  number(row.efficientnet_b0_recall),
  number(row.efficientnet_b0_f1_score),
  number(row.efficientnet_b0_f1_drop_percent) / 100,
  number(row.efficientnet_b0_scenario_time_seconds),
  number(row.vit_b_16_accuracy),
  number(row.vit_b_16_precision),
  number(row.vit_b_16_recall),
  number(row.vit_b_16_f1_score),
  number(row.vit_b_16_f1_drop_percent) / 100,
  number(row.vit_b_16_scenario_time_seconds),
  number(row.f1_difference_vit_minus_efficientnet),
]);
scenarioSheet.getRange("A5:Q14").values = scenarioRows;
styleBody(scenarioSheet.getRange("A5:Q14"));
scenarioSheet.getRange("A5:B14").format.fill = COLORS.light;
scenarioSheet.getRange("C5:D14").format.numberFormat = "0";
scenarioSheet.getRange("E5:H14").format.numberFormat = "0.0000";
scenarioSheet.getRange("I5:I14").format.numberFormat = "0.00%";
scenarioSheet.getRange("J5:J14").format.numberFormat = "0.00";
scenarioSheet.getRange("K5:N14").format.numberFormat = "0.0000";
scenarioSheet.getRange("O5:O14").format.numberFormat = "0.00%";
scenarioSheet.getRange("P5:P14").format.numberFormat = "0.00";
scenarioSheet.getRange("Q5:Q14").format.numberFormat = "0.0000";
styleSource(scenarioSheet, "A17", "Fonte: Elaborado pelo autor (2026), com base em outputs/final/metrics/scenario_comparison.csv.");
scenarioSheet.mergeCells("A17:Q17");
scenarioSheet.getRange("A17:Q17").format.rowHeight = 20;
scenarioSheet.freezePanes.freezeRows(4);
scenarioSheet.getRange("A:A").format.columnWidth = 14;
scenarioSheet.getRange("B:B").format.columnWidth = 31;
scenarioSheet.getRange("C:D").format.columnWidth = 14;
scenarioSheet.getRange("E:Q").format.columnWidth = 16;

// Resumo do treinamento e histórico por época.
styleTitle(
  training,
  "A1",
  "Treinamento e validação",
  "Fine-tuning com pesos pré-treinados; parada antecipada aplicada com base no conjunto de validação."
);
training.getRange("A4:L4").values = [[
  "Modelo",
  "Épocas solicitadas",
  "Épocas concluídas",
  "Melhor época",
  "Motivo de parada",
  "Melhor F1 de validação",
  "Tempo total (h)",
  "Tempo médio/época (s)",
  "Batch físico",
  "Batch efetivo",
  "Learning rate",
  "Pico de VRAM (MB)",
]];
styleHeader(training.getRange("A4:L4"));
training.getRange("A5:L6").values = models.map((row) => [
  row.model === "efficientnet_b0" ? "EfficientNetB0" : "ViT-B/16",
  number(row.requested_epochs),
  number(row.epochs_completed),
  number(row.best_epoch),
  row.stop_reason === "early_stopping" ? "Parada antecipada" : row.stop_reason,
  number(row.best_validation_f1),
  number(row.total_training_time_hours),
  number(row.mean_epoch_time_seconds),
  number(row.physical_batch_size),
  number(row.effective_batch_size),
  number(row.learning_rate),
  number(row.peak_gpu_memory_allocated_mb),
]);
styleBody(training.getRange("A5:L6"));
training.getRange("A5:A6").format.fill = COLORS.light;
training.getRange("B5:D6").format.numberFormat = "0";
training.getRange("F5:F6").format.numberFormat = "0.0000";
training.getRange("G5:H6").format.numberFormat = "0.00";
training.getRange("I5:J6").format.numberFormat = "0";
training.getRange("K5:K6").format.numberFormat = "0.0000";
training.getRange("L5:L6").format.numberFormat = "0.00";

training.getRange("A9:K9").values = [[
  "Época",
  "Loss treino — EfficientNet",
  "Loss validação — EfficientNet",
  "F1 treino — EfficientNet",
  "F1 validação — EfficientNet",
  "Tempo/época — EfficientNet (s)",
  "Loss treino — ViT",
  "Loss validação — ViT",
  "F1 treino — ViT",
  "F1 validação — ViT",
  "Tempo/época — ViT (s)",
]];
styleHeader(training.getRange("A9:K9"));
const maxEpochs = Math.max(efficientHistory.length, vitHistory.length);
const trainingRows = Array.from({ length: maxEpochs }, (_, index) => {
  const e = efficientHistory[index];
  const v = vitHistory[index];
  return [
    index + 1,
    e ? number(e.train_loss) : null,
    e ? number(e.validation_loss) : null,
    e ? number(e.train_f1_score) : null,
    e ? number(e.validation_f1_score) : null,
    e ? number(e.epoch_time_seconds) : null,
    v ? number(v.train_loss) : null,
    v ? number(v.validation_loss) : null,
    v ? number(v.train_f1_score) : null,
    v ? number(v.validation_f1_score) : null,
    v ? number(v.epoch_time_seconds) : null,
  ];
});
training.getRange(`A10:K${9 + maxEpochs}`).values = trainingRows;
styleBody(training.getRange(`A10:K${9 + maxEpochs}`));
training.getRange(`A10:A${9 + maxEpochs}`).format.fill = COLORS.light;
training.getRange(`A10:A${9 + maxEpochs}`).format.numberFormat = "0";
training.getRange(`B10:E${9 + maxEpochs}`).format.numberFormat = "0.0000";
training.getRange(`F10:F${9 + maxEpochs}`).format.numberFormat = "0.00";
training.getRange(`G10:J${9 + maxEpochs}`).format.numberFormat = "0.0000";
training.getRange(`K10:K${9 + maxEpochs}`).format.numberFormat = "0.00";

training.getRange("M22:O22").values = [["Época", "EfficientNetB0", "ViT-B/16"]];
training.getRange(`M23:O${22 + maxEpochs}`).values = trainingRows.map((row) => [row[0], row[4], row[9]]);
styleHeader(training.getRange("M22:O22"));
styleBody(training.getRange(`M23:O${22 + maxEpochs}`));
training.getRange(`N23:O${22 + maxEpochs}`).format.numberFormat = "0.0000";

const trainingChart = training.charts.add("line", training.getRange(`M22:O${22 + maxEpochs}`));
trainingChart.setPosition("M4", "V19");
styleLineChart(trainingChart, {
  title: "F1-score de validação por época",
  xTitle: "Época",
  yTitle: "F1-score",
  yFormat: "0.00",
});

const trainingSourceRow = 12 + maxEpochs;
styleSource(training, `A${trainingSourceRow}`, "Fonte: Elaborado pelo autor (2026), com base nos históricos de treinamento registrados automaticamente.");
training.mergeCells(`A${trainingSourceRow}:K${trainingSourceRow}`);
training.getRange(`A${trainingSourceRow}:K${trainingSourceRow}`).format.rowHeight = 20;
training.freezePanes.freezeRows(9);
training.getRange("A:A").format.columnWidth = 16;
training.getRange("B:K").format.columnWidth = 18;
training.getRange("L:L").format.columnWidth = 16;
training.getRange("M:V").format.columnWidth = 11;

// Gráfico comparativo no resumo, ligado diretamente aos dados da primeira figura.
const f1Helper = [["Cenário", "EfficientNetB0", "ViT-B/16"], ...scenarios.map((row) => [
  shortScenarioLabel(row.scenario),
  number(row.efficientnet_b0_f1_score),
  number(row.vit_b_16_f1_score),
])];
figureF1.getRange("A1:C11").values = f1Helper;
figureF1.getRange("B2:C11").format.numberFormat = "0.0000";
const f1Chart = figureF1.charts.add("line", figureF1.getRange("A1:C11"));
f1Chart.setPosition("A1", "L18");
styleLineChart(f1Chart, {
  title: "F1-score por cenário experimental",
  xTitle: "Cenário",
  yTitle: "F1-score",
  yFormat: "0.00",
});
figureF1.getRange("A20").values = [["Fonte: Elaborado pelo autor (2026), com base nos resultados dos experimentos."]];
figureF1.getRange("A20").format.font = { name: FONT, size: 9, italic: true, color: COLORS.gray };
figureF1.getRange("A:L").format.columnWidth = 11;

const summaryChart = summary.charts.add("line", figureF1.getRange("A1:C11"));
summaryChart.setPosition("E4", "N20");
styleLineChart(summaryChart, {
  title: "F1-score por cenário experimental",
  xTitle: "Cenário",
  yTitle: "F1-score",
  yFormat: "0.00",
});

const dropHelper = [["Cenário", "EfficientNetB0", "ViT-B/16"], ...scenarios.map((row) => [
  shortScenarioLabel(row.scenario),
  number(row.efficientnet_b0_f1_drop_percent),
  number(row.vit_b_16_f1_drop_percent),
])];
figureDrop.getRange("A1:C11").values = dropHelper;
figureDrop.getRange("B2:C11").format.numberFormat = "0.00";
const dropChart = figureDrop.charts.add("line", figureDrop.getRange("A1:C11"));
dropChart.setPosition("A1", "L18");
styleLineChart(dropChart, {
  title: "Queda relativa do F1-score em relação às imagens originais",
  xTitle: "Cenário",
  yTitle: "Queda relativa (%)",
  yFormat: "0.0",
});
figureDrop.getRange("A20").values = [["Nota: valores negativos representam pequena melhora em relação ao cenário original. Fonte: Elaborado pelo autor (2026)."]];
figureDrop.getRange("A20").format.font = { name: FONT, size: 9, italic: true, color: COLORS.gray };
figureDrop.getRange("A:L").format.columnWidth = 11;

const validationHelper = [["Época", "EfficientNetB0", "ViT-B/16"], ...trainingRows.map((row) => [row[0], row[4], row[9]])];
figureValidation.getRange(`A1:C${validationHelper.length}`).values = validationHelper;
figureValidation.getRange(`B2:C${validationHelper.length}`).format.numberFormat = "0.0000";
const validationChart = figureValidation.charts.add("line", figureValidation.getRange(`A1:C${validationHelper.length}`));
validationChart.setPosition("A1", "L18");
styleLineChart(validationChart, {
  title: "F1-score de validação por época",
  xTitle: "Época",
  yTitle: "F1-score",
  yFormat: "0.00",
});
figureValidation.getRange("A20").values = [["Fonte: Elaborado pelo autor (2026), com base nos históricos de treinamento."]];
figureValidation.getRange("A20").format.font = { name: FONT, size: 9, italic: true, color: COLORS.gray };
figureValidation.getRange("A:L").format.columnWidth = 11;

workbook.recalculate();

const [summaryInspect, scenarioInspect, drawingInspect, formulaErrors] = await Promise.all([
  workbook.inspect({ kind: "table", sheetId: "Resumo", range: "A1:N28", maxChars: 6500 }),
  workbook.inspect({ kind: "table", sheetId: "Cenários", range: "A4:Q14", maxChars: 6500 }),
  workbook.inspect({ kind: "drawing", sheetId: "Resumo", maxChars: 3000 }),
  workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    maxChars: 3000,
  }),
]);

console.log("INSPECT_RESUMO");
console.log(summaryInspect.ndjson);
console.log("INSPECT_CENARIOS");
console.log(scenarioInspect.ndjson);
console.log("INSPECT_GRAFICOS");
console.log(drawingInspect.ndjson);
console.log("FORMULA_ERRORS");
console.log(formulaErrors.ndjson);

await Promise.all([
  saveRender(workbook, "Resumo", path.join(PREVIEW_DIR, "resumo.png"), 1.25),
  saveRender(workbook, "Cenários", path.join(PREVIEW_DIR, "cenarios.png"), 1.0),
  saveRender(workbook, "Treinamento", path.join(PREVIEW_DIR, "treinamento.png"), 1.0),
  saveRender(workbook, "Figura_F1", path.join(FIGURE_DIR, "figura_f1_cenarios.png"), 2.0),
  saveRender(workbook, "Figura_Queda", path.join(FIGURE_DIR, "figura_queda_f1.png"), 2.0),
  saveRender(workbook, "Figura_Validação", path.join(FIGURE_DIR, "figura_f1_validacao.png"), 2.0),
]);

const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(OUTPUT_XLSX);

// Reabre o arquivo salvo para confirmar que valores, fórmulas e gráficos
// sobreviveram à serialização em XLSX.
const exportedBytes = new Uint8Array(await fs.readFile(OUTPUT_XLSX));
const reopened = await SpreadsheetFile.importXlsx(exportedBytes);
const [reopenedSummary, reopenedDrawings, reopenedErrors] = await Promise.all([
  reopened.inspect({ kind: "table", sheetId: "Resumo", range: "A4:C20", maxChars: 4000 }),
  reopened.inspect({ kind: "drawing", sheetId: "Figura_F1", maxChars: 3000 }),
  reopened.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    maxChars: 3000,
  }),
]);
console.log("REOPENED_RESUMO");
console.log(reopenedSummary.ndjson);
console.log("REOPENED_GRAFICOS");
console.log(reopenedDrawings.ndjson);
console.log("REOPENED_FORMULA_ERRORS");
console.log(reopenedErrors.ndjson);

console.log(`WORKBOOK=${OUTPUT_XLSX}`);
console.log(`FIGURES=${FIGURE_DIR}`);
