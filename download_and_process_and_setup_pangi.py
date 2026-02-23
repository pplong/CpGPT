from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
from loguru import logger

from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder
from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber
from cpgpt.utils.logging_utils import setup_logger
from pangi_preprocessing import (
    detect_label_column,
    detect_sample_id_column,
    normalize_label_column,
    sanitize_beta_values,
    split_dataframe,
)

ROOT_DIR = "data/pangi"
LOG_LEVEL = "INFO"
DEPENDENCIES_DIR = "dependencies/human"
RAW_CSV_PATH = Path(ROOT_DIR) / "raw.csv"
FALLBACK_INPUT_PATH = Path("panGI_896cpgs_methylation_matrix_with_labels.csv")

setup_logger(Path(__file__).stem, LOG_LEVEL)


def _ensure_raw_csv_exists() -> Path:
    Path(ROOT_DIR).mkdir(parents=True, exist_ok=True)
    Path(ROOT_DIR, "raw", "betas").mkdir(parents=True, exist_ok=True)
    Path(ROOT_DIR, "raw", "metadata").mkdir(parents=True, exist_ok=True)
    Path(ROOT_DIR, "processed").mkdir(parents=True, exist_ok=True)

    if RAW_CSV_PATH.exists():
        return RAW_CSV_PATH

    if FALLBACK_INPUT_PATH.exists():
        shutil.move(str(FALLBACK_INPUT_PATH), str(RAW_CSV_PATH))
        logger.info(f"Moved fallback CSV to {RAW_CSV_PATH}")
        return RAW_CSV_PATH

    msg = (
        f"Could not find input CSV at {RAW_CSV_PATH} or {FALLBACK_INPUT_PATH}. "
        "Please place panGI_896cpgs_methylation_matrix_with_labels.csv in the project root "
        "or directly at data/pangi/raw.csv."
    )
    raise FileNotFoundError(msg)


def _build_metadata_columns(df: pd.DataFrame, sample_id_col: str | None, label_col: str) -> list[str]:
    metadata_cols: list[str] = []

    if sample_id_col and sample_id_col in df.columns:
        metadata_cols.append(sample_id_col)

    metadata_cols.append(label_col)

    object_columns = [col for col in df.columns if df[col].dtype == "object"]
    for col in object_columns:
        if col not in metadata_cols:
            metadata_cols.append(col)

    if "species" not in df.columns:
        df["species"] = "homo_sapiens"
    metadata_cols.append("species")

    # Preserve order and drop duplicates.
    return list(dict.fromkeys(metadata_cols))


def main() -> None:
    logger.info("Starting panGI data processing")
    raw_csv_path = _ensure_raw_csv_exists()

    pangi_df = pd.read_csv(raw_csv_path)
    logger.info(f"Loaded raw CSV {raw_csv_path} with shape {pangi_df.shape}")

    label_col = detect_label_column(pangi_df.columns)
    sample_id_col = detect_sample_id_column(pangi_df.columns)

    normalized_labels, label_mapping = normalize_label_column(pangi_df[label_col])
    pangi_df[label_col] = normalized_labels

    if label_col != "cancer":
        pangi_df = pangi_df.rename(columns={label_col: "cancer"})
        label_col = "cancer"

    metadata_columns = _build_metadata_columns(pangi_df, sample_id_col, label_col)
    metadata_df = pangi_df[metadata_columns].copy()

    if sample_id_col and sample_id_col != "sample_id":
        pangi_df = pangi_df.rename(columns={sample_id_col: "sample_id"})
        metadata_df = metadata_df.rename(columns={sample_id_col: "sample_id"})
        metadata_columns = ["sample_id" if col == sample_id_col else col for col in metadata_columns]

    metadata_file_path = Path(ROOT_DIR) / "raw" / "metadata" / "metadata.arrow"
    metadata_df.to_feather(metadata_file_path)
    logger.info(
        f"Saved metadata to {metadata_file_path} with shape {metadata_df.shape}. "
        f"Label mapping: {label_mapping if label_mapping else 'numeric labels already normalized'}",
    )

    model_metadata_columns = ["cancer", "species"]
    if "sample_id" in pangi_df.columns:
        model_metadata_columns.insert(0, "sample_id")

    feature_columns = [
        column for column in pangi_df.columns if column not in set(metadata_columns)
    ]
    pangi_df = pangi_df[model_metadata_columns + feature_columns]
    pangi_df = sanitize_beta_values(df=pangi_df, non_beta_columns=model_metadata_columns)

    train_df, val_df, test_df = split_dataframe(
        pangi_df,
        random_state=42,
        train_size=0.8,
        val_size=0.1,
        stratify_column="cancer",
    )

    betas_dir = Path(ROOT_DIR) / "raw" / "betas"
    full_path = betas_dir / "betas.arrow"
    train_path = betas_dir / "train.arrow"
    val_path = betas_dir / "val.arrow"
    test_path = betas_dir / "test.arrow"

    pangi_df.to_feather(full_path)
    train_df.to_feather(train_path)
    val_df.to_feather(val_path)
    test_df.to_feather(test_path)
    logger.info(
        "Saved full and split datasets to raw/betas with shapes "
        f"{pangi_df.shape}, {train_df.shape}, {val_df.shape}, {test_df.shape}",
    )

    embedder = DNALLMEmbedder(dependencies_dir=DEPENDENCIES_DIR)
    prober = IlluminaMethylationProber(dependencies_dir=DEPENDENCIES_DIR, embedder=embedder)

    datasets_to_process = {
        "full": full_path,
        "train": train_path,
        "val": val_path,
        "test": test_path,
    }

    for split_name, split_path in datasets_to_process.items():
        processed_dir = Path(ROOT_DIR) / "processed" / split_name
        datasaver = CpGPTDataSaver(
            data_paths=split_path,
            processed_dir=processed_dir,
            metadata_cols=["cancer"],
        )
        datasaver.process_files(prober, embedder)
        logger.info(f"Processed split={split_name} into {processed_dir}")

    logger.info("panGI preprocessing and memory mapping completed successfully")


if __name__ == "__main__":
    main()
