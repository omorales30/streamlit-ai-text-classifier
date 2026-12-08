import pandas as pd
import pytest

from src.classifier import MAX_ROWS, train_and_evaluate, validate_dataset
from src.csv_input import MAX_CSV_BYTES, read_dataset_csv
from src.demo import demo_dataset
from src.locales import STRINGS


def examples():
    return pd.DataFrame(
        {
            "text": [f"space planet telescope observation number {i}" for i in range(8)]
            + [f"bread recipe baking kitchen number {i}" for i in range(8)],
            "label": ["space"] * 8 + ["food"] * 8,
        }
    )


def test_stratified_holdout_and_reproducibility():
    first = train_and_evaluate(examples(), 17)
    second = train_and_evaluate(examples(), 17)
    assert first.train_size == 12 and first.test_size == 4
    assert first.matrix == second.matrix
    assert sum(map(sum, first.matrix)) == first.test_size
    assert set(first.labels) == {"space", "food"}
    assert 0 <= first.accuracy <= 1


def test_rejects_duplicate_text_even_if_labels_differ():
    data = examples()
    data.loc[0, "text"] = data.loc[9, "text"].upper()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset(data)


def test_rejects_missing_values():
    data = examples()
    data.loc[0, "text"] = None
    with pytest.raises(ValueError, match="missing"):
        validate_dataset(data)


def test_rejects_small_class_and_single_class():
    with pytest.raises(ValueError, match="five examples"):
        validate_dataset(examples().iloc[:10])
    with pytest.raises(ValueError, match="two classes"):
        validate_dataset(examples().iloc[:8])


def test_requires_columns():
    with pytest.raises(ValueError, match="columns"):
        validate_dataset(pd.DataFrame({"text": ["a"]}))


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5, "42"])
def test_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="Seed"):
        train_and_evaluate(examples(), seed)


def test_rejects_empty_nonstrings_and_overlong_values():
    for value in (" ", 12, "x" * 4001):
        data = examples()
        data["text"] = data["text"].astype(object)
        data.loc[0, "text"] = value
        with pytest.raises(ValueError):
            validate_dataset(data)


def test_rejects_too_many_rows_and_duplicate_column_names():
    with pytest.raises(ValueError, match="row limit"):
        validate_dataset(
            pd.concat([examples()] * (MAX_ROWS // 16 + 1), ignore_index=True)
        )
    with pytest.raises(ValueError, match="unique"):
        validate_dataset(
            pd.DataFrame([["x", "y", "z"]], columns=["text", "text", "label"])
        )


def test_holdout_includes_minority_class():
    data = pd.DataFrame(
        {
            "text": [f"major document {i}" for i in range(400)]
            + [f"minor document {i}" for i in range(5)],
            "label": ["major"] * 400 + ["minor"] * 5,
        }
    )
    # Extreme imbalance alone need not make the minority class disappear;
    # the holdout check prevents reporting scores when it does.
    result = train_and_evaluate(data)
    assert len(result.matrix) == 2
    assert all(sum(row) > 0 for row in result.matrix)


def test_training_only_vocabulary(monkeypatch):
    from src import classifier

    data = examples()
    data.loc[0, "text"] = "holdoutonlytoken observation"
    data.loc[8, "text"] = "anothertesttoken recipe"
    test_rows = [0, 8]
    train = data.drop(test_rows)
    test = data.loc[test_rows]
    monkeypatch.setattr(
        classifier,
        "train_test_split",
        lambda *args, **kwargs: (
            train["text"],
            test["text"],
            train["label"],
            test["label"],
        ),
    )
    result = train_and_evaluate(data)
    vocabulary = result.model.named_steps["tfidfvectorizer"].vocabulary_
    assert "holdoutonlytoken" not in vocabulary
    assert "anothertesttoken" not in vocabulary


def test_utf8_csv_roundtrip():
    source = examples()
    parsed = read_dataset_csv(source.to_csv(index=False).encode("utf-8"))
    pd.testing.assert_frame_equal(parsed, source)


def test_synthetic_demo_works_without_external_files_or_services():
    demo = demo_dataset()
    evaluation = train_and_evaluate(demo)
    assert len(demo) == 90
    assert set(evaluation.labels) == {"cooking", "music", "space"}
    assert evaluation.train_size + evaluation.test_size == len(demo)


def test_translation_keys_are_consistent():
    keys = set(STRINGS["English"])
    assert all(set(messages) == keys for messages in STRINGS.values())


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"\xff",
        b"text,text,label\na,b,c\n",
        b"text,label\na,b,c\n",
        b'text,label\n"unterminated,a',
        b"x" * (MAX_CSV_BYTES + 1),
    ],
    ids=[
        "empty",
        "non-utf8",
        "duplicate-header",
        "extra-field",
        "bad-quotes",
        "oversize",
    ],
)
def test_rejects_unsafe_or_malformed_csv(payload):
    with pytest.raises(ValueError):
        read_dataset_csv(payload)
