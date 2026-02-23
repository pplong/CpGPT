from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_COLUMN_CANDIDATES = (
    "cancer",
    "label",
    "labels",
    "class",
    "target",
    "y",
    "status",
    "diagnosis",
)

SAMPLE_ID_COLUMN_CANDIDATES = (
    "sample_id",
    "sample",
    "sampleid",
    "id",
)


def _index_by_lower(columns: Iterable[str]) -> dict[str, str]:
    return {col.lower(): col for col in columns}


def detect_label_column(columns: Iterable[str]) -> str:
    column_lookup = _index_by_lower(columns)
    for candidate in LABEL_COLUMN_CANDIDATES:
        if candidate in column_lookup:
            return column_lookup[candidate]
    msg = f"Could not detect label column from candidates={LABEL_COLUMN_CANDIDATES}."
    raise ValueError(msg)


def detect_sample_id_column(columns: Iterable[str]) -> str | None:
    column_lookup = _index_by_lower(columns)
    for candidate in SAMPLE_ID_COLUMN_CANDIDATES:
        if candidate in column_lookup:
            return column_lookup[candidate]
    return None


def normalize_label_column(labels: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    numeric_labels = pd.to_numeric(labels, errors="coerce")
    if numeric_labels.notna().all():
        return numeric_labels.astype(int), {}

    mapping = {label: idx for idx, label in enumerate(sorted(labels.dropna().astype(str).unique()))}
    normalized = labels.astype(str).map(mapping)
    normalized[labels.isna()] = pd.NA

    if normalized.isna().any():
        msg = "Found missing labels after normalization. Please clean the label column first."
        raise ValueError(msg)

    return normalized.astype(int), mapping


def sanitize_beta_values(df: pd.DataFrame, non_beta_columns: list[str]) -> pd.DataFrame:
    cleaned_df = df.copy()
    beta_columns = [column for column in cleaned_df.columns if column not in non_beta_columns]

    cleaned_df[beta_columns] = cleaned_df[beta_columns].apply(pd.to_numeric, errors="coerce")
    cleaned_df[beta_columns] = cleaned_df[beta_columns].mask(
        (cleaned_df[beta_columns] < 0) | (cleaned_df[beta_columns] > 1),
    )
    return cleaned_df


def split_dataframe(
    df: pd.DataFrame,
    random_state: int = 42,
    train_size: float = 0.8,
    val_size: float = 0.1,
    stratify_column: str = "cancer",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if train_size <= 0 or val_size <= 0 or train_size + val_size >= 1:
        msg = "train_size and val_size must be > 0 and train_size + val_size < 1."
        raise ValueError(msg)

    def build_stratify_data(input_df: pd.DataFrame) -> pd.Series | None:
        if stratify_column not in input_df.columns:
            return None
        stratify_series = input_df[stratify_column]
        counts = stratify_series.value_counts(dropna=False)
        if len(counts) < 2 or counts.min() < 2:
            return None
        return stratify_series

    stratify_data = build_stratify_data(df)

    train_df, temp_df = train_test_split(
        df,
        test_size=1 - train_size,
        random_state=random_state,
        stratify=stratify_data,
    )

    val_relative_size = val_size / (1 - train_size)
    stratify_temp = build_stratify_data(temp_df)

    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_relative_size,
        random_state=random_state,
        stratify=stratify_temp,
    )

    return train_df, val_df, test_df
