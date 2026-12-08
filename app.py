"""Interactive, local-only classifier prototype."""

import hashlib
import json

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from src.classifier import train_and_evaluate
from src.csv_input import read_dataset_csv
from src.demo import demo_dataset
from src.locales import STRINGS

st.set_page_config(page_title="AI Smart Text Classifier", page_icon="📚", layout="wide")
language = st.sidebar.selectbox("Language / Idioma", list(STRINGS))
t = STRINGS[language]
st.title(t["title"])
st.caption(t["intro"])
st.info(t["privacy"])
st.sidebar.header(t["data"])
source = st.sidebar.radio(t["source"], [t["demo"], t["upload"]])
seed = st.sidebar.number_input(t["seed"], min_value=0, max_value=2**32 - 1, value=42)
dataset = None
if source == t["demo"]:
    dataset = demo_dataset()
    st.warning(t["warning"])
else:
    uploaded = st.sidebar.file_uploader(t["file"], type="csv", max_upload_size=2)
    if uploaded is not None:
        try:
            dataset = read_dataset_csv(uploaded.getvalue())
        except ValueError:
            st.error(t["error"])
fingerprint = (
    hashlib.sha256(dataset.to_csv(index=False).encode("utf-8")).hexdigest()
    if dataset is not None
    else None
)
if st.session_state.get("dataset_fingerprint") != fingerprint:
    st.session_state.pop("evaluation", None)
    st.session_state.pop("history", None)
    st.session_state.pop("experiments", None)
    st.session_state["dataset_fingerprint"] = fingerprint
if dataset is not None:
    a, b = st.columns(2)
    a.metric(t["rows"], len(dataset))
    b.metric(t["classes"], dataset["label"].nunique())
    if st.sidebar.button(t["train"], type="primary"):
        try:
            with st.spinner(t["train"]):
                result = train_and_evaluate(dataset, int(seed))
            st.session_state["evaluation"] = result
            st.session_state["history"] = []
            st.session_state.setdefault("experiments", []).append(
                {
                    "seed": int(seed),
                    "accuracy": result.accuracy,
                    "test_size": result.test_size,
                }
            )
        except ValueError:
            st.error(t["error"])
result = st.session_state.get("evaluation")
if result:
    st.header(t["results"])
    a, b = st.columns(2)
    a.metric(t["holdout"], f"{result.accuracy:.1%}")
    b.metric(t["size"], result.test_size)
    st.subheader(t["matrix"])
    fig = px.imshow(
        result.matrix,
        x=result.labels,
        y=result.labels,
        text_auto=True,
        labels={"x": t["predicted"], "y": t["actual"]},
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, width="stretch")
    st.subheader(t["report"])
    st.dataframe(pd.DataFrame(result.report).transpose(), width="stretch")
    if len(st.session_state.get("experiments", [])) > 1:
        st.caption(t["compare"])
        st.dataframe(pd.DataFrame(st.session_state["experiments"]), width="stretch")
    if dataset is not None and st.button("PCA · 2D"):
        try:
            # Visualization only: it is not used for training or evaluating the model.
            sample = dataset.head(300)
            features = (
                result.model.named_steps["tfidfvectorizer"]
                .transform(sample["text"])
                .toarray()
            )
            coords = PCA(
                n_components=2, svd_solver="randomized", random_state=int(seed)
            ).fit_transform(features)
            graph_data = pd.DataFrame(
                {
                    "PC1": coords[:, 0],
                    "PC2": coords[:, 1],
                    "label": sample["label"].to_numpy(),
                }
            )
            st.caption(t["pca_note"])
            st.plotly_chart(
                px.scatter(graph_data, x="PC1", y="PC2", color="label"), width="stretch"
            )
        except ValueError:
            st.warning(t["pca_error"])
    st.header(t["predict"])
    text = st.text_area(t["text"], max_chars=4000)
    if st.button(t["button"]):
        if not text.strip():
            st.warning(t["invalid"])
        else:
            probabilities = result.model.predict_proba([text])[0]
            record = {
                "text": text,
                "prediction": str(result.model.classes_[probabilities.argmax()]),
                "probabilities": {
                    str(k): float(v)
                    for k, v in zip(result.model.classes_, probabilities)
                },
            }
            st.session_state.setdefault("history", []).append(record)
    history = st.session_state.get("history", [])
    if history:
        last = history[-1]
        st.success(f"{t['predicted']}: {last['prediction']}")
        st.plotly_chart(
            px.bar(
                x=list(last["probabilities"]),
                y=list(last["probabilities"].values()),
                labels={"x": t["classes"], "y": t["probabilities"]},
            ),
            width="stretch",
        )
        st.subheader(t["history"])
        st.dataframe(pd.DataFrame(history), width="stretch")
        st.download_button(
            t["download"],
            json.dumps(history, ensure_ascii=False, indent=2),
            "predictions.json",
            "application/json",
        )
        if st.button(t["clear"]):
            st.session_state["history"] = []
            st.rerun()
else:
    st.info(t["empty"])
with st.expander(t["about"]):
    st.write(t["credit"])

with st.expander(t["learn"]):
    st.write(t["education"])
    st.write(t["architecture"])
