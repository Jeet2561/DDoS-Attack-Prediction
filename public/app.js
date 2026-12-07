const $ = (id) => document.getElementById(id);

const PLOT_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#c8d6e9", family: "Inter, system-ui, sans-serif", size: 12 },
  margin: { l: 56, r: 18, t: 18, b: 48 },
  height: 330,
};

const PLOT_CONFIG = { displayModeBar: false, responsive: true };

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function percent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "n/a";
  return `${(number * 100).toFixed(2)}%`;
}

function setStatus(message, kind = "") {
  const box = $("status");
  box.hidden = !message;
  box.className = `status ${kind}`.trim();
  box.textContent = message;
}

function setBusy(button, busy, label) {
  if (!button) return;
  if (busy) {
    button.dataset.label = button.textContent;
    button.textContent = label || "Working…";
    button.disabled = true;
  } else {
    button.textContent = button.dataset.label || button.textContent;
    button.disabled = false;
  }
}

async function request(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch {
    payload = { detail: text };
  }
  if (!response.ok) {
    const detail = payload.detail || payload.error || `Request failed (${response.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

function metricCard(label, value, className = "") {
  return `<div class="metric ${className}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`;
}

function badge(value, kind) {
  return `<span class="badge ${kind}">${escapeHtml(value)}</span>`;
}

function renderMetrics(data) {
  const metrics = data.metrics || {};
  const evaluation = data.evaluation || {};
  const cards = [
    metricCard("Accuracy", percent(metrics.accuracy), "accent"),
    metricCard("Precision", percent(metrics.precision)),
    metricCard("Recall", percent(metrics.recall)),
    metricCard("F1", percent(metrics.f1)),
    metricCard("ROC-AUC", Number.isFinite(metrics.roc_auc) ? Number(metrics.roc_auc).toFixed(4) : "n/a"),
    metricCard("Balanced accuracy", percent(metrics.balanced_accuracy)),
  ];
  if (evaluation && Number.isFinite(evaluation.accuracy)) {
    cards.push(metricCard("Detection accuracy", percent(evaluation.accuracy), "safe"));
    cards.push(metricCard("Attacks flagged", `${evaluation.confusion_matrix?.[1]?.[1] ?? 0}`, "danger"));
  }
  $("metrics").innerHTML = cards.join("");
}

function renderDataset(data) {
  const profile = data.profile || {};
  const model = data.model || {};
  const counts = profile.class_counts || {};
  const classes = Object.entries(counts)
    .map(([label, count]) => `${escapeHtml(label)}: ${Number(count).toLocaleString()}`)
    .join(" &middot; ");
  const rows = [
    ["Rows cleaned", Number(profile.rows || 0).toLocaleString()],
    ["Features", Number(profile.feature_count || 0).toLocaleString()],
    ["Class breakdown", classes || "n/a"],
    ["Attack rate", percent(profile.attack_rate)],
    ["Quality score", `${profile.quality_score ?? "n/a"} / 100`],
    ["Model", escapeHtml(model.name || "Random Forest")],
    ["Training time", `${model.training_seconds ?? "n/a"} s`],
    ["Held-out rows scored", Number(data.scored_rows || 0).toLocaleString()],
  ];
  $("dataset-summary").innerHTML = rows
    .map(
      ([label, value]) =>
        `<div class="row"><span>${label}</span><b>${escapeHtml(value)}</b></div>`
    )
    .join("");
}

function renderRows(data) {
  const rows = data.results || [];
  $("row-count").textContent = `${Number(data.scored_rows || rows.length).toLocaleString()} held-out rows scored · showing the top ${rows.length}`;
  $("rows").innerHTML = rows
    .map((row, index) => {
      const isAttack = row.is_attack;
      const actual = row.actual
        ? badge(row.actual, row.actual === "BENIGN" ? "benign" : "attack")
        : "—";
      const signal = row.explanation?.[0]?.feature || "—";
      return `<tr>
        <td>${index + 1}</td>
        <td>${badge(row.predicted, isAttack ? "attack" : "benign")}</td>
        <td>${percent(row.attack_probability)}</td>
        <td>${badge(row.risk, "risk")}</td>
        <td>${actual}</td>
        <td>${escapeHtml(signal)}</td>
      </tr>`;
    })
    .join("");
}

function renderCharts(data) {
  const metrics = data.metrics || {};
  const labels = metrics.confusion_labels || ["BENIGN", "ATTACK"];
  const matrix = metrics.confusion_matrix;

  if (window.Plotly && matrix) {
    Plotly.newPlot(
      "confusion-chart",
      [
        {
          type: "heatmap",
          z: matrix,
          x: labels.map((label) => `Predicted ${label}`),
          y: labels.map((label) => `Actual ${label}`),
          colorscale: "Teal",
          showscale: false,
          text: matrix.map((row) => row.map((value) => String(value))),
          texttemplate: "%{text}",
          hovertemplate: "%{y}<br>%{x}: %{z}<extra></extra>",
        },
      ],
      { ...PLOT_LAYOUT, height: 320 },
      PLOT_CONFIG
    );
  }

  const importance = (data.feature_importance || []).slice(0, 10).reverse();
  if (window.Plotly && importance.length) {
    Plotly.newPlot(
      "importance-chart",
      [
        {
          type: "bar",
          orientation: "h",
          x: importance.map((row) => row.importance),
          y: importance.map((row) => row.feature),
          marker: { color: "#22d3ee" },
          hovertemplate: "%{y}: %{x:.4f}<extra></extra>",
        },
      ],
      {
        ...PLOT_LAYOUT,
        height: 320,
        margin: { l: 150, r: 18, t: 18, b: 48 },
        xaxis: { title: "Importance" },
      },
      PLOT_CONFIG
    );
  }

  const series = data.probability_series || [];
  if (window.Plotly && series.length) {
    Plotly.newPlot(
      "probability-chart",
      [
        {
          type: "histogram",
          x: series,
          nbinsx: 25,
          marker: { color: "#22d3ee" },
          hovertemplate: "%{x:.2f}: %{y} flows<extra></extra>",
        },
      ],
      {
        ...PLOT_LAYOUT,
        height: 320,
        xaxis: { title: "Attack probability", range: [0, 1] },
        yaxis: { title: "Flows" },
        shapes: [
          {
            type: "line",
            x0: 0.5,
            x1: 0.5,
            y0: 0,
            y1: 1,
            yref: "paper",
            line: { color: "#f43f5e", dash: "dash", width: 2 },
          },
        ],
        annotations: [
          {
            x: 0.5,
            y: 1,
            yref: "paper",
            text: "threshold",
            showarrow: false,
            yshift: 8,
            font: { color: "#f43f5e", size: 11 },
          },
        ],
      },
      PLOT_CONFIG
    );
  }
}

function render(data) {
  $("results").hidden = false;
  $("run-meta").textContent = `${data.model?.name || "Model"} · ${Number(
    data.profile?.rows || 0
  ).toLocaleString()} rows`;
  renderMetrics(data);
  renderDataset(data);
  renderRows(data);
  renderCharts(data);
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runDemo() {
  const button = $("demo-btn");
  const rows = Number($("demo-rows").value);
  const trees = Number($("demo-trees").value);
  setBusy(button, true, "Training…");
  setStatus(`Generating ${rows.toLocaleString()} flows and training ${trees} trees…`);
  try {
    const data = await request("/api/quickstart", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rows, attack_fraction: 0.2, n_estimators: trees }),
    });
    setStatus("Model trained and held-out flows scored.", "success");
    render(data);
  } catch (error) {
    setStatus(String(error.message || error), "error");
  } finally {
    setBusy(button, false);
  }
}

async function runUpload(event) {
  event.preventDefault();
  const input = $("file-input");
  if (!input.files?.length) {
    setStatus("Choose a CSV file first.", "error");
    return;
  }
  const button = $("upload-btn");
  const form = new FormData();
  form.append("file", input.files[0]);
  form.append("max_rows", "20000");
  form.append("n_estimators", "80");
  setBusy(button, true, "Analysing…");
  setStatus(`Uploading ${input.files[0].name} and training a model…`);
  try {
    const data = await request("/api/analyze", { method: "POST", body: form });
    setStatus("Upload cleaned, model trained and flows scored.", "success");
    render(data);
  } catch (error) {
    setStatus(String(error.message || error), "error");
  } finally {
    setBusy(button, false);
  }
}

$("demo-btn").addEventListener("click", runDemo);
$("upload-form").addEventListener("submit", runUpload);
