"""Streamlit dashboard for DDoS Sentinel.

The UI talks to the FastAPI service over HTTP. On Render both processes are
started by ``start.sh`` and the API stays on 127.0.0.1:8000.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("DDOS_API_URL", "http://127.0.0.1:8000/api").rstrip("/")

st.set_page_config(
    page_title="DDoS Sentinel",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#22d3ee"
DANGER = "#f43f5e"
SAFE = "#34d399"
WARN = "#fbbf24"

for key in ("dataset_id", "model_id", "detect_result"):
    st.session_state.setdefault(key, None)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def api_request(method: str, path: str, *, timeout: int = 120, **kwargs: Any) -> Any:
    url = f"{API_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot reach the API at {API_URL}. Is the backend running? ({exc})"
        ) from exc
    if not response.ok:
        detail = response.text
        try:
            payload = response.json()
            detail = payload.get("detail", payload)
        except ValueError:
            pass
        raise RuntimeError(f"API error {response.status_code}: {detail}")
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    return response.text


def load_datasets() -> list[dict]:
    try:
        return api_request("GET", "/datasets").get("datasets", [])
    except RuntimeError as exc:
        st.error(str(exc))
        return []


def load_models() -> list[dict]:
    try:
        return api_request("GET", "/models").get("models", [])
    except RuntimeError as exc:
        st.error(str(exc))
        return []


def dataset_label(item: dict) -> str:
    return f"{item.get('name')} · {item.get('rows'):,} rows · {item.get('id')}"


def model_label(item: dict) -> str:
    summary = item.get("summary", {})
    accuracy = summary.get("accuracy")
    suffix = f" · acc {accuracy * 100:.1f}%" if accuracy is not None else ""
    return f"{item.get('name')}{suffix} · {item.get('id')}"


def style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=44, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def metric_row(metrics: dict) -> None:
    columns = st.columns(6)
    columns[0].metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
    columns[1].metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
    columns[2].metric("Recall", f"{metrics.get('recall', 0) * 100:.2f}%")
    columns[3].metric("F1", f"{metrics.get('f1', 0) * 100:.2f}%")
    auc = metrics.get("roc_auc")
    columns[4].metric("ROC-AUC", f"{auc:.4f}" if auc is not None else "n/a")
    columns[5].metric("Balanced acc.", f"{metrics.get('balanced_accuracy', 0) * 100:.2f}%")


def confusion_chart(metrics: dict) -> go.Figure:
    matrix = metrics.get("confusion_matrix") or [[0, 0], [0, 0]]
    labels = metrics.get("confusion_labels") or ["BENIGN", "ATTACK"]
    fig = px.imshow(
        matrix,
        text_auto=True,
        x=[f"Predicted {label}" for label in labels],
        y=[f"Actual {label}" for label in labels],
        color_continuous_scale="Teal",
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=False)
    return style_figure(fig, height=320)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🛰️ DDoS Sentinel")
st.sidebar.caption("Random Forest detection for CICIDS-style network flows")

try:
    health = api_request("GET", "/health", timeout=8)
    st.sidebar.success(f"API online · v{health.get('version', '?')}")
except RuntimeError:
    st.sidebar.error("API offline. Start the FastAPI service.")

page = st.sidebar.radio(
    "Workspace",
    ["Dashboard", "Data", "Train", "Detect", "History"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown(
    """
**Workflow**

1. Create or upload a dataset.
2. Train a Random Forest model.
3. Score held-out rows, a dataset, or a manual flow.
4. Review the detection history.
"""
)
st.sidebar.caption(f"API: `{API_URL}`")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.title("DDoS detection, end to end")
    st.caption(
        "A production-shaped rebuild of the original notebook: clean the flows, train a "
        "Random Forest, evaluate it, score traffic and explain each decision."
    )

    try:
        overview = api_request("GET", "/overview")
    except RuntimeError as exc:
        st.error(str(exc))
        overview = {}

    cols = st.columns(4)
    cols[0].metric("Datasets", overview.get("datasets", 0))
    cols[1].metric("Models", overview.get("models", 0))
    cols[2].metric("Detections", overview.get("detections", 0))
    cols[3].metric("Attacks flagged", overview.get("attacks", 0))

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Start from the bundled capture")
        sample = overview.get("sample")
        if sample:
            st.info(
                f"**{sample['name']}** · {sample['rows']:,} rows · "
                f"{sample['size_mb']} MB\n\n{sample['description']}"
            )
        st.write(
            "The sample is a stratified slice of the CICIDS2017 Friday morning capture "
            "used by the original notebook (BENIGN + Bot). The synthetic generator can "
            "produce a balanced DDoS-labelled dataset for a stronger demo."
        )
        c1, c2 = st.columns(2)
        if c1.button("Create bundled dataset", type="primary"):
            with st.spinner("Cleaning and profiling the bundled capture..."):
                try:
                    result = api_request(
                        "POST",
                        "/datasets/sample",
                        json={"name": "CICIDS morning sample", "max_rows": 12000},
                    )
                    st.session_state.dataset_id = result["dataset"]["id"]
                    st.success(f"Created dataset `{result['dataset']['id']}`.")
                except RuntimeError as exc:
                    st.error(str(exc))
        if c2.button("Train a demo model"):
            with st.spinner("Generating synthetic flows and training a Random Forest..."):
                try:
                    result = api_request(
                        "POST",
                        "/models/demo",
                        json={
                            "name": "Synthetic DDoS demo",
                            "rows": 8000,
                            "attack_fraction": 0.2,
                            "sample_limit": 8000,
                            "n_estimators": 100,
                        },
                        timeout=600,
                    )
                    st.session_state.dataset_id = result["dataset"]["id"]
                    st.session_state.model_id = result["model"]["id"]
                    st.success(
                        f"Trained `{result['model']['id']}` with "
                        f"{result['model']['summary']['accuracy'] * 100:.2f}% accuracy."
                    )
                except RuntimeError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("How it works")
        st.markdown(
            """
- **Clean** — strip column names, coerce numerics, drop constants, infinities,
  missing rows and duplicates, then stratify-sample large files.
- **Train** — `StandardScaler` + `RandomForestClassifier` with a held-out split.
- **Evaluate** — accuracy, precision, recall, F1, balanced accuracy, MCC, ROC-AUC,
  per-class metrics and a confusion matrix.
- **Detect** — score a batch and rank the features that pushed each flow away from
  normal behaviour.
"""
        )

    with right:
        st.subheader("Recent models")
        models = overview.get("recent_models", [])
        if models:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": item.get("name"),
                            "Rows": item.get("rows_used"),
                            "Accuracy": round(
                                (item.get("summary") or {}).get("accuracy", 0) * 100, 2
                            ),
                            "Created": item.get("created_at", "")[:19],
                        }
                        for item in models
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No models yet. Train the demo model to populate this panel.")

        st.subheader("Recent datasets")
        datasets = overview.get("recent_datasets", [])
        if datasets:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Dataset": item.get("name"),
                            "Rows": item.get("rows"),
                            "Attacks": item.get("classes", {}).get("DDoS", 0)
                            + item.get("classes", {}).get("Bot", 0),
                            "Source": item.get("source"),
                        }
                        for item in datasets
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No datasets yet.")

    st.divider()
    st.caption(
        "Built from the DDoS Attack Prediction notebook. Render free instances sleep "
        "after inactivity, so the first request may take a few seconds."
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
elif page == "Data":
    st.title("Data workspace")
    st.caption("Every dataset is cleaned, profiled and stored with a stable ID.")

    tab_sample, tab_synthetic, tab_upload = st.tabs(
        ["Bundled sample", "Synthetic DDoS", "Upload a CSV"]
    )

    with tab_sample:
        st.write(
            "Load the compact CICIDS2017 morning slice shipped with the repository. "
            "It contains BENIGN and Bot traffic, exactly like the original notebook input."
        )
        sample_name = st.text_input("Dataset name", value="CICIDS morning sample")
        sample_rows = st.slider("Maximum rows", 500, 12000, 12000, step=500)
        if st.button("Create dataset from sample", type="primary"):
            with st.spinner("Cleaning and profiling..."):
                try:
                    result = api_request(
                        "POST",
                        "/datasets/sample",
                        json={"name": sample_name, "max_rows": sample_rows},
                    )
                    st.session_state.dataset_id = result["dataset"]["id"]
                    st.success(f"Created `{result['dataset']['id']}`.")
                except RuntimeError as exc:
                    st.error(str(exc))

    with tab_synthetic:
        st.write(
            "Generate BENIGN and DDoS flows with realistic CICIDS-style feature "
            "distributions. Useful for a balanced demo and for smoke tests."
        )
        col1, col2, col3 = st.columns(3)
        syn_name = col1.text_input("Dataset name", value="Synthetic DDoS demo")
        syn_rows = col2.number_input("Rows", 500, 60000, 8000, step=500)
        syn_fraction = col3.slider("Attack fraction", 0.02, 0.6, 0.2, step=0.02)
        if st.button("Generate synthetic dataset", type="primary"):
            with st.spinner("Generating and profiling..."):
                try:
                    result = api_request(
                        "POST",
                        "/datasets/synthetic",
                        json={
                            "name": syn_name,
                            "rows": int(syn_rows),
                            "attack_fraction": float(syn_fraction),
                            "seed": 42,
                        },
                    )
                    st.session_state.dataset_id = result["dataset"]["id"]
                    st.success(f"Created `{result['dataset']['id']}`.")
                except RuntimeError as exc:
                    st.error(str(exc))

    with tab_upload:
        st.write(
            "Upload a CICIDS/NSL-KDD-style CSV with a label column named `Label`, "
            "`Class`, `Target` or `Attack`. Large files are stratified-sampled."
        )
        uploaded = st.file_uploader("CSV, TSV, Excel, JSON or Parquet", type=["csv", "tsv", "txt", "xlsx", "xls", "json", "parquet"])
        upload_name = st.text_input("Dataset name", value="Uploaded traffic")
        upload_rows = st.number_input("Maximum rows", 500, 120000, 40000, step=1000)
        if st.button("Upload and profile", type="primary", disabled=uploaded is None):
            with st.spinner("Reading, cleaning and profiling..."):
                try:
                    files = {
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type or "application/octet-stream",
                        )
                    }
                    result = api_request(
                        "POST",
                        "/datasets/upload",
                        files=files,
                        data={"name": upload_name, "max_rows": str(int(upload_rows))},
                        timeout=300,
                    )
                    st.session_state.dataset_id = result["dataset"]["id"]
                    st.success(f"Created `{result['dataset']['id']}`.")
                except RuntimeError as exc:
                    st.error(str(exc))

    st.divider()
    datasets = load_datasets()
    if not datasets:
        st.info("No datasets yet. Create one above.")
    else:
        st.subheader(f"Datasets ({len(datasets)})")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": item.get("id"),
                        "Name": item.get("name"),
                        "Rows": item.get("rows"),
                        "Features": item.get("feature_count"),
                        "Classes": ", ".join(
                            f"{key}: {value}" for key, value in (item.get("classes") or {}).items()
                        ),
                        "Quality": item.get("quality_score"),
                        "Source": item.get("source"),
                    }
                    for item in datasets
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

        options = {dataset_label(item): item["id"] for item in datasets}
        selected_label = st.selectbox("Inspect a dataset", list(options))
        selected_id = options[selected_label]
        st.session_state.dataset_id = selected_id

        try:
            meta = api_request("GET", f"/datasets/{selected_id}")
            profile = api_request("GET", f"/datasets/{selected_id}/profile")
            preview = api_request("GET", f"/datasets/{selected_id}/preview?limit=50")
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            cols = st.columns(4)
            cols[0].metric("Rows", f"{meta.get('rows', 0):,}")
            cols[1].metric("Features", meta.get("feature_count", 0))
            cols[2].metric("Attack rate", f"{profile.get('attack_rate', 0) * 100:.2f}%")
            cols[3].metric("Quality score", f"{profile.get('quality_score', 0)}/100")

            left, right = st.columns([1, 1.4])
            with left:
                counts = profile.get("class_counts", {})
                fig = px.bar(
                    pd.DataFrame(
                        {"Class": list(counts), "Flows": [int(v) for v in counts.values()]}
                    ),
                    x="Class",
                    y="Flows",
                    color="Class",
                    color_discrete_sequence=[SAFE, DANGER, WARN, ACCENT],
                    title="Class distribution",
                )
                st.plotly_chart(style_figure(fig, 320), use_container_width=True)
            with right:
                st.write("Column summary")
                st.dataframe(
                    pd.DataFrame(profile.get("columns", []))[
                        ["name", "dtype", "missing", "unique"]
                    ].head(20),
                    hide_index=True,
                    use_container_width=True,
                )

            with st.expander("Cleaning report"):
                cleaning = profile.get("cleaning", {})
                st.json(cleaning)

            with st.expander("Preview (first 50 rows)"):
                st.dataframe(
                    pd.DataFrame(preview.get("records", [])),
                    hide_index=True,
                    use_container_width=True,
                )

            confirm = st.checkbox("I want to delete this dataset")
            if st.button("Delete dataset", disabled=not confirm):
                try:
                    api_request("DELETE", f"/datasets/{selected_id}")
                    if st.session_state.dataset_id == selected_id:
                        st.session_state.dataset_id = None
                    st.success("Dataset deleted.")
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
elif page == "Train":
    st.title("Train a detector")
    st.caption(
        "A Random Forest on scaled flow features. The exact preprocessing steps from "
        "the notebook are preserved: numeric coercion, constant-column removal, "
        "infinity/NaN handling, stratification and an 80/20 split."
    )

    datasets = load_datasets()
    if not datasets:
        st.warning("Create a dataset on the **Data** page first.")
    else:
        options = {dataset_label(item): item["id"] for item in datasets}
        default_index = 0
        if st.session_state.dataset_id in options.values():
            default_index = list(options.values()).index(st.session_state.dataset_id)
        selected_label = st.selectbox("Training dataset", list(options), index=default_index)
        selected_id = options[selected_label]
        st.session_state.dataset_id = selected_id

        with st.form("train_form"):
            name = st.text_input("Model name", value="CICIDS Random Forest")
            col1, col2, col3 = st.columns(3)
            test_size = col1.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
            n_estimators = col2.slider("Trees", 20, 300, 100, step=10)
            max_depth = col3.slider("Max depth", 4, 40, 18)
            col4, col5, col6 = st.columns(3)
            sample_limit = col4.number_input("Training rows cap", 500, 40000, 12000, step=500)
            class_weight = col5.selectbox(
                "Class weight", ["none", "balanced", "balanced_subsample"]
            )
            stratify = col6.checkbox("Stratified split", value=True)
            submitted = st.form_submit_button("Train model", type="primary")

        if submitted:
            with st.spinner("Training Random Forest..."):
                try:
                    result = api_request(
                        "POST",
                        "/models/train",
                        json={
                            "dataset_id": selected_id,
                            "name": name,
                            "test_size": float(test_size),
                            "n_estimators": int(n_estimators),
                            "max_depth": int(max_depth),
                            "sample_limit": int(sample_limit),
                            "class_weight": class_weight,
                            "stratify": stratify,
                        },
                        timeout=900,
                    )
                    st.session_state.model_id = result["model"]["id"]
                    st.success(
                        f"Trained `{result['model']['id']}` in "
                        f"{result['model']['training_seconds']} s."
                    )
                except RuntimeError as exc:
                    st.error(str(exc))

    st.divider()
    models = load_models()
    if not models:
        st.info("No models yet.")
    else:
        model_options = {model_label(item): item["id"] for item in models}
        default_model = 0
        if st.session_state.model_id in model_options.values():
            default_model = list(model_options.values()).index(st.session_state.model_id)
        selected_model_label = st.selectbox(
            "Inspect a model", list(model_options), index=default_model
        )
        model_id = model_options[selected_model_label]
        st.session_state.model_id = model_id

        try:
            model = api_request("GET", f"/models/{model_id}")
        except RuntimeError as exc:
            st.error(str(exc))
            model = None

        if model:
            summary = model.get("summary", {})
            cols = st.columns(4)
            cols[0].metric("Dataset", model.get("dataset_name", "n/a"))
            cols[1].metric("Rows used", f"{model.get('rows_used', 0):,}")
            cols[2].metric("Features", model.get("feature_count", 0))
            cols[3].metric("Training time", f"{model.get('training_seconds', 0)} s")

            metric_row(model.get("metrics", {}))

            left, right = st.columns([1, 1.2])
            with left:
                st.plotly_chart(
                    confusion_chart(model.get("metrics", {})), use_container_width=True
                )
            with right:
                importance = pd.DataFrame(
                    model.get("metrics", {}).get("feature_importance", [])[:15]
                )
                if not importance.empty:
                    fig = px.bar(
                        importance.sort_values("importance"),
                        x="importance",
                        y="feature",
                        orientation="h",
                        title="Top 15 features",
                        color_discrete_sequence=[ACCENT],
                    )
                    st.plotly_chart(style_figure(fig, 380), use_container_width=True)

            roc = model.get("metrics", {}).get("roc_curve")
            if roc and roc.get("fpr"):
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name=f"ROC (AUC {roc.get('auc', 0):.4f})",
                        line=dict(color=ACCENT, width=2),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Chance",
                        line=dict(color="#64748b", dash="dash"),
                    )
                )
                fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
                st.plotly_chart(style_figure(fig, 380), use_container_width=True)

            per_class = pd.DataFrame(model.get("metrics", {}).get("per_class", []))
            if not per_class.empty:
                st.subheader("Per-class metrics")
                st.dataframe(per_class, hide_index=True, use_container_width=True)

            try:
                report = api_request("GET", f"/models/{model_id}/report").get("report", "")
                st.download_button(
                    "Download Markdown report",
                    data=report,
                    file_name=f"ddos_model_{model_id}.md",
                    mime="text/markdown",
                )
            except RuntimeError:
                pass

            confirm = st.checkbox("I want to delete this model")
            if st.button("Delete model", disabled=not confirm):
                try:
                    api_request("DELETE", f"/models/{model_id}")
                    if st.session_state.model_id == model_id:
                        st.session_state.model_id = None
                    st.success("Model deleted.")
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Detect
# ---------------------------------------------------------------------------
elif page == "Detect":
    st.title("Detect DDoS traffic")
    st.caption(
        "Score held-out rows, a whole dataset, or a manual flow. Every prediction "
        "includes an attack probability, a risk level and feature contributions."
    )

    models = load_models()
    if not models:
        st.warning("Train a model on the **Train** page first.")
    else:
        model_options = {model_label(item): item["id"] for item in models}
        default_model = 0
        if st.session_state.model_id in model_options.values():
            default_model = list(model_options.values()).index(st.session_state.model_id)
        selected_model_label = st.selectbox("Model", list(model_options), index=default_model)
        model_id = model_options[selected_model_label]
        st.session_state.model_id = model_id

        source = st.radio(
            "Input source",
            ["Held-out test sample", "Dataset", "Manual flow"],
            horizontal=True,
        )

        payload: dict[str, Any] = {
            "model_id": model_id,
            "explain": True,
            "top_k": 4,
            "save": True,
        }

        if source == "Held-out test sample":
            col1, col2 = st.columns(2)
            limit = col1.slider("Rows to score", 10, 500, 100, step=10)
            label_filter = col2.selectbox("Filter", ["all", "attack", "benign"])
            payload.update(
                {
                    "limit": int(limit),
                    "label_filter": None if label_filter == "all" else label_filter,
                }
            )
        elif source == "Dataset":
            datasets = load_datasets()
            if not datasets:
                st.warning("No datasets available.")
                st.stop()
            options = {dataset_label(item): item["id"] for item in datasets}
            selected = st.selectbox("Dataset", list(options))
            limit = st.slider("Maximum rows to score", 10, 1000, 200, step=10)
            payload.update({"dataset_id": options[selected], "limit": int(limit)})
        else:
            try:
                feature_info = api_request("GET", f"/models/{model_id}/features")
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()

            importance = sorted(
                feature_info.get("feature_importance", []),
                key=lambda row: row.get("importance", 0),
                reverse=True,
            )
            candidates = [
                row["feature"]
                for row in importance
                if row["feature"] in feature_info.get("medians", {})
            ][:8]
            for name in feature_info.get("key_features", []):
                if name not in candidates:
                    candidates.append(name)

            st.write("Enter a network flow (defaults are the training medians).")
            record: dict[str, float] = {}
            columns = st.columns(2)
            for index, feature in enumerate(candidates):
                default = float(feature_info.get("medians", {}).get(feature, 0.0))
                record[feature] = columns[index % 2].number_input(
                    feature,
                    value=default,
                    format="%.4f",
                    key=f"manual_{feature}",
                )
            payload.update({"records": [record], "limit": 1, "dataset_id": None})
            st.session_state["manual_record"] = record

        if st.button("Run detection", type="primary"):
            with st.spinner("Scoring flows and explaining predictions..."):
                try:
                    result = api_request("POST", "/detect", json=payload, timeout=600)
                    st.session_state.detect_result = result
                except RuntimeError as exc:
                    st.error(str(exc))

        result = st.session_state.detect_result
        if result and result.get("model_id") == model_id:
            st.divider()
            cols = st.columns(4)
            cols[0].metric("Rows scored", result["count"])
            cols[1].metric("Attacks", result["attack_count"])
            cols[2].metric("Attack rate", f"{result['attack_rate'] * 100:.2f}%")
            cols[3].metric(
                "Mean attack probability",
                f"{result['average_attack_probability'] * 100:.1f}%",
            )

            evaluation = result.get("evaluation")
            if evaluation:
                st.caption(
                    f"Labelled evaluation: accuracy {evaluation['accuracy'] * 100:.2f}% · "
                    f"precision {evaluation['precision'] * 100:.2f}% · "
                    f"recall {evaluation['recall'] * 100:.2f}% · "
                    f"F1 {evaluation['f1'] * 100:.2f}%"
                )

            rows = result.get("results", [])
            if rows:
                left, right = st.columns([1, 1.3])
                with left:
                    counts = pd.DataFrame(
                        {
                            "Outcome": ["Attack", "Benign"],
                            "Flows": [result["attack_count"], result["benign_count"]],
                        }
                    )
                    fig = px.pie(
                        counts,
                        values="Flows",
                        names="Outcome",
                        color="Outcome",
                        color_discrete_map={"Attack": DANGER, "Benign": SAFE},
                        hole=0.45,
                        title="Detected outcomes",
                    )
                    st.plotly_chart(style_figure(fig, 320), use_container_width=True)

                with right:
                    probabilities = [row.get("attack_probability", 0) for row in rows]
                    fig = px.histogram(
                        pd.DataFrame({"Attack probability": probabilities}),
                        x="Attack probability",
                        nbins=20,
                        title="Attack probability distribution",
                        color_discrete_sequence=[ACCENT],
                    )
                    fig.add_vline(x=0.5, line_dash="dash", line_color=DANGER)
                    st.plotly_chart(style_figure(fig, 320), use_container_width=True)

                st.subheader("Predictions")
                table = pd.DataFrame(
                    [
                        {
                            "Row": index + 1,
                            "Prediction": row.get("predicted"),
                            "Attack probability": round(
                                row.get("attack_probability", 0) * 100, 2
                            ),
                            "Risk": row.get("risk"),
                            "Actual": row.get("actual") or "—",
                        }
                        for index, row in enumerate(rows)
                    ]
                )
                st.dataframe(table, hide_index=True, use_container_width=True)

                st.subheader("Why?")
                row_index = st.selectbox(
                    "Explain a prediction",
                    list(range(len(rows))),
                    format_func=lambda index: (
                        f"Row {index + 1} · {rows[index].get('predicted')} · "
                        f"{rows[index].get('attack_probability', 0) * 100:.1f}%"
                    ),
                )
                explanation = rows[row_index].get("explanation", [])
                if explanation:
                    frame = pd.DataFrame(explanation)
                    fig = px.bar(
                        frame.sort_values("contribution"),
                        x="contribution",
                        y="feature",
                        orientation="h",
                        title="Feature contributions",
                        hover_data=["value", "median", "z_score", "direction"],
                        color="direction",
                        color_discrete_map={
                            "above normal": DANGER,
                            "below normal": ACCENT,
                        },
                    )
                    st.plotly_chart(style_figure(fig, 340), use_container_width=True)
                    st.dataframe(frame, hide_index=True, use_container_width=True)
                else:
                    st.info("No explanation was requested for this batch.")

            with st.expander("Raw response"):
                st.json(result)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
elif page == "History":
    st.title("Detection history")
    st.caption(
        "A rolling log of every scored flow (capped by DDOS_HISTORY_LIMIT). "
        "Stored as JSONL under data/detections.jsonl."
    )

    try:
        summary = api_request("GET", "/detections/summary")
    except RuntimeError as exc:
        st.error(str(exc))
        summary = {}

    cols = st.columns(4)
    cols[0].metric("Detections", summary.get("total", 0))
    cols[1].metric("Attacks", summary.get("attacks", 0))
    cols[2].metric("Benign", summary.get("benign", 0))
    cols[3].metric("Attack rate", f"{summary.get('attack_rate', 0) * 100:.2f}%")

    timeline = summary.get("timeline", [])
    if timeline:
        frame = pd.DataFrame(timeline)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        fig = px.line(
            frame,
            x="timestamp",
            y="attack_probability",
            markers=True,
            title="Recent attack probabilities",
            color_discrete_sequence=[ACCENT],
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color=DANGER)
        st.plotly_chart(style_figure(fig, 360), use_container_width=True)

    risks = summary.get("risks", {})
    if risks:
        fig = px.bar(
            pd.DataFrame({"Risk": list(risks), "Detections": list(risks.values())}),
            x="Risk",
            y="Detections",
            color="Risk",
            title="Risk distribution",
            color_discrete_sequence=[SAFE, ACCENT, WARN, DANGER],
        )
        st.plotly_chart(style_figure(fig, 300), use_container_width=True)

    recent = summary.get("recent", [])
    if recent:
        st.subheader("Latest detections")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": item.get("timestamp", "")[:19],
                        "Model": item.get("model_name"),
                        "Prediction": item.get("predicted"),
                        "Risk": item.get("risk"),
                        "Attack probability": round(
                            (item.get("attack_probability") or 0) * 100, 2
                        ),
                        "Actual": item.get("actual") or "—",
                        "Source": item.get("source"),
                    }
                    for item in recent
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No detections yet. Run a prediction on the **Detect** page.")

    confirm = st.checkbox("I want to clear the detection history")
    if st.button("Clear history", disabled=not confirm):
        try:
            api_request("DELETE", "/detections")
            st.success("History cleared.")
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))
