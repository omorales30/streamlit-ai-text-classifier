"""CSV input handling with explicit size and encoding limits."""

import csv
from io import StringIO

import pandas as pd

from src.classifier import MAX_ROWS, validate_dataset

MAX_CSV_BYTES = 2 * 1024 * 1024


def read_dataset_csv(content: bytes) -> pd.DataFrame:
    if not isinstance(content, bytes) or not content:
        raise ValueError("Provide a nonempty CSV file.")
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the 2 MiB limit.")
    try:
        reader = csv.reader(
            StringIO(content.decode("utf-8-sig"), newline=""), strict=True
        )
        header = next(reader)
        if len(set(header)) != len(header):
            raise ValueError("CSV column names must be unique.")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    "CSV rows must have the same number of fields as the header."
                )
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise ValueError(f"The dataset exceeds the {MAX_ROWS} row limit.")
        frame = pd.DataFrame(rows, columns=header)
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError(
            "CSV must be valid UTF-8 with a header and consistent rows."
        ) from exc
    return validate_dataset(frame)
