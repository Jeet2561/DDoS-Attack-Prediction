"""Markdown report generation."""

from __future__ import annotations

from typing import Any


def _pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "n/a"


def build_model_report(model_meta: dict[str, Any], dataset_meta: dict[str, Any]) -> str:
    metrics = model_meta.get("metrics", {})
    config = model_meta.get("config", {})
    classes = model_meta.get("classes", [])
    labels = metrics.get("confusion_labels", classes)

    lines = [
        f"# Model report — {model_meta.get('name', 'Random Forest')}",
        "",
        f"**Generated:** {model_meta.get('created_at', 'unknown')}",
        "",
        "## Model overview",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Model ID | `{model_meta.get('id', 'n/a')}` |",
        f"| Algorithm | {model_meta.get('algorithm', 'RandomForestClassifier')} |",
        f"| Dataset | {model_meta.get('dataset_name', 'n/a')} |",
        f"| Rows used | {_int(model_meta.get('rows_used'))} |",
        f"| Features | {model_meta.get('feature_count', 'n/a')} |",
        f"| Classes | {', '.join(str(item) for item in classes)} |",
        f"| Training time | {model_meta.get('training_seconds', 'n/a')} s |",
        "",
        "## Dataset",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Name | {dataset_meta.get('name', 'n/a')} |",
        f"| Rows | {_int(dataset_meta.get('rows'))} |",
        f"| Attack types | {', '.join(dataset_meta.get('attack_types', [])) or 'none'} |",
        f"| Attack rate | {_pct(dataset_meta.get('attack_rate', 0))} |",
        f"| Quality score | {dataset_meta.get('quality_score', 'n/a')}/100 |",
        "",
        "## Training configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    for key in (
        "test_size",
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "class_weight",
        "random_state",
        "sample_limit",
        "stratify",
    ):
        value = config.get(key)
        if key == "max_depth" and value is None:
            value = "unlimited"
        if key == "class_weight" and value in (None, "none"):
            value = "none"
        lines.append(f"| `{key}` | {value} |")

    lines += [
        "",
        "## Held-out performance",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| Accuracy | {_pct(metrics.get('accuracy'))} |",
        f"| Precision (attack) | {_pct(metrics.get('precision'))} |",
        f"| Recall (attack) | {_pct(metrics.get('recall'))} |",
        f"| F1 (attack) | {_pct(metrics.get('f1'))} |",
        f"| Balanced accuracy | {_pct(metrics.get('balanced_accuracy'))} |",
        f"| ROC-AUC | {_pct(metrics.get('roc_auc'))} |",
        f"| Matthews correlation | {_num(metrics.get('mcc'))} |",
        f"| Train rows | {_int(metrics.get('train_size'))} |",
        f"| Test rows | {_int(metrics.get('test_size'))} |",
        "",
    ]

    per_class = metrics.get("per_class", [])
    if per_class:
        lines += [
            "## Per-class metrics",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for row in per_class:
            lines.append(
                f"| {row.get('label')} | {_pct(row.get('precision'))} | "
                f"{_pct(row.get('recall'))} | {_pct(row.get('f1'))} | "
                f"{int(row.get('support', 0)):,} |"
            )
        lines.append("")

    matrix = metrics.get("confusion_matrix")
    if matrix:
        lines += [
            "## Confusion matrix",
            "",
            "| Actual \\ Predicted | " + " | ".join(str(label) for label in labels) + " |",
            "| --- | " + " | ".join("---:" for _ in labels) + " |",
        ]
        for index, row in enumerate(matrix):
            label = labels[index] if index < len(labels) else index
            lines.append(
                f"| {label} | " + " | ".join(f"{int(value):,}" for value in row) + " |"
            )
        lines.append("")

    top = metrics.get("feature_importance", [])[:15]
    if top:
        lines += [
            "## Top predictive features",
            "",
            "| Rank | Feature | Importance |",
            "| ---: | --- | ---: |",
        ]
        for rank, row in enumerate(top, start=1):
            lines.append(
                f"| {rank} | {row.get('feature')} | {_num(row.get('importance'), 6)} |"
            )
        lines.append("")

    lines += [
        "## Interpretation",
        "",
        f"- Accuracy {_pct(metrics.get('accuracy'))} with attack recall "
        f"{_pct(metrics.get('recall'))} on the held-out split.",
    ]
    if (metrics.get("recall") or 0) < 0.9:
        lines.append(
            "- Attack recall is below 90%. Prefer `class_weight=balanced` or lower the "
            "decision threshold before relying on it operationally."
        )
    if dataset_meta.get("attack_rate", 0) < 0.1:
        lines.append(
            "- The dataset is imbalanced. Accuracy is misleading; use precision/recall and PR-AUC."
        )
    lines += [
        "- The bundled sample is a compact slice of the CICIDS2017 Friday morning capture "
        "(BENIGN + Bot). Upload a DDoS-labelled day or use the synthetic demo for DDoS.",
        "- Re-train on recent traffic before production use; network behaviour drifts.",
        "",
        "---",
        "",
        "*Generated by DDoS Sentinel. scikit-learn RandomForest with the same preprocessing "
        "steps as the original notebook.*",
    ]
    return "\n".join(lines)
