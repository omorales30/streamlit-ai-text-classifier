"""Bounded, local-only text classification; no serialization or network calls."""

import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

MAX_ROWS = 5_000
MAX_TEXT_LENGTH = 4_000
MAX_LABEL_LENGTH = 100
MAX_CLASSES = 30


@dataclass
class Evaluation:
    model: object
    labels: list[str]
    matrix: list[list[int]]
    report: dict
    accuracy: float
    train_size: int
    test_size: int
    class_counts: dict[str, int]


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate a bounded dataset and reject exact normalized duplicates.

    Near-duplicates and related documents require separate provenance review.
    """
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Provide a table with unique column names.")
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("The dataset must contain text and label columns.")
    if len(data) > MAX_ROWS:
        raise ValueError(f"The dataset exceeds the {MAX_ROWS} row limit.")
    frame = data.loc[:, ["text", "label"]].copy()
    if frame.isna().any().any():
        raise ValueError("Text and label values must not be missing.")
    for column, limit in (("text", MAX_TEXT_LENGTH), ("label", MAX_LABEL_LENGTH)):
        if not frame[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError("Text and label values must be strings.")
        frame[column] = frame[column].str.strip()
        lengths = frame[column].str.len()
        if (lengths == 0).any():
            raise ValueError("Text and label values must not be empty.")
        if (lengths > limit).any():
            raise ValueError(f"A {column} value exceeds the {limit} character limit.")
    normalized = frame["text"].map(
        lambda value: " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    )
    if normalized.duplicated().any():
        raise ValueError(
            "Duplicate texts must be resolved before evaluation to limit leakage."
        )
    counts = frame["label"].value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError("Provide at least two classes and five examples per class.")
    if len(counts) > MAX_CLASSES:
        raise ValueError(f"The dataset exceeds the {MAX_CLASSES} class limit.")
    return frame


def train_and_evaluate(data: pd.DataFrame, seed: int = 42) -> Evaluation:
    """Fit the complete pipeline on training data and evaluate on a holdout only."""
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Seed must be an integer from 0 to 4294967295.")
    frame = validate_dataset(data)
    classes = frame["label"].nunique()
    test_count = max(classes, int(np.ceil(len(frame) * 0.25)))
    if len(frame) - test_count < classes:
        raise ValueError("Not enough examples to create a stratified holdout.")
    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"],
        frame["label"],
        test_size=test_count,
        stratify=frame["label"],
        random_state=seed,
    )
    if y_train.nunique() != classes or y_test.nunique() != classes:
        raise ValueError(
            "Class imbalance prevents a representative holdout. Add minority examples."
        )
    model = make_pipeline(
        TfidfVectorizer(max_features=20_000),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    try:
        model.fit(x_train, y_train)
    except ValueError as exc:
        raise ValueError(
            "Model training failed; check that texts contain usable words."
        ) from exc
    predicted = model.predict(x_test)
    labels = list(model.classes_)
    return Evaluation(
        model=model,
        labels=labels,
        matrix=confusion_matrix(y_test, predicted, labels=labels).tolist(),
        report=classification_report(
            y_test, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        accuracy=float(accuracy_score(y_test, predicted)),
        train_size=len(x_train),
        test_size=len(x_test),
        class_counts=frame["label"].value_counts().to_dict(),
    )
