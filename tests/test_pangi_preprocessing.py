from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pangi_preprocessing import (
    detect_label_column,
    detect_sample_id_column,
    normalize_label_column,
    sanitize_beta_values,
    split_dataframe,
)


def test_detect_label_column_prefers_known_names_case_insensitive() -> None:
    columns = ["Sample_ID", "Cancer", "cg00000001"]
    assert detect_label_column(columns) == "Cancer"


def test_detect_label_column_raises_when_missing() -> None:
    with pytest.raises(ValueError):
        detect_label_column(["sample_id", "cg00000001", "cg00000002"])


def test_detect_sample_id_column_finds_common_variants() -> None:
    columns = ["Sample", "cancer", "cg00000001"]
    assert detect_sample_id_column(columns) == "Sample"


def test_normalize_label_column_maps_text_labels_to_ints() -> None:
    labels = pd.Series(["tumor", "normal", "tumor"], name="status")

    normalized, mapping = normalize_label_column(labels)

    assert normalized.tolist() == [1, 0, 1]
    assert mapping == {"normal": 0, "tumor": 1}


def test_sanitize_beta_values_coerces_numeric_and_clips_range() -> None:
    df = pd.DataFrame(
        {
            "sample_id": ["S1", "S2"],
            "cancer": [1, 0],
            "tissue_of_origin": ["HCC", "PDAC"],
            "cg00000001": ["0.5", "1.2"],
            "cg00000002": ["-0.1", "not_a_number"],
        },
    )

    cleaned = sanitize_beta_values(
        df=df,
        non_beta_columns=["sample_id", "cancer", "tissue_of_origin"],
    )

    assert cleaned.loc[0, "cg00000001"] == pytest.approx(0.5)
    assert np.isnan(cleaned.loc[1, "cg00000001"])
    assert np.isnan(cleaned.loc[0, "cg00000002"])
    assert np.isnan(cleaned.loc[1, "cg00000002"])


def test_split_dataframe_default_ratio_is_80_10_10() -> None:
    df = pd.DataFrame({"sample_id": [f"S{i}" for i in range(10)], "cancer": [i % 2 for i in range(10)]})

    train_df, val_df, test_df = split_dataframe(df, random_state=42)

    assert len(train_df) == 8
    assert len(val_df) == 1
    assert len(test_df) == 1


def test_pangi_data_config_points_to_processed_dirs() -> None:
    config_path = Path("configs/data/pangi.yaml")
    assert config_path.exists()

    content = config_path.read_text()
    assert "train_dir: ${paths.data_dir}/pangi/processed/train" in content
    assert "val_dir: ${paths.data_dir}/pangi/processed/val" in content
    assert "test_dir: ${paths.data_dir}/pangi/processed/test" in content


def test_pangi_experiment_config_uses_large_model_and_data_override() -> None:
    config_path = Path("configs/experiment/finetune_pangi_large.yaml")
    assert config_path.exists()

    content = config_path.read_text()
    assert "- override /data: pangi" in content
    assert "- override /model/net: large" in content
    assert "condition_decoder_loss: bce" in content
    assert "max_steps: 6000" in content
    assert "val_check_interval: 60" in content
    assert "early_stopping:" in content
