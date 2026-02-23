import os
from pathlib import Path

import gdown
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder
from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber
from cpgpt.utils.logging_utils import setup_logger

# Configurable arguments
ROOT_DIR = "data/gse"  # Root directory for all data
LOG_LEVEL = "INFO"  # Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
DEPENDENCIES_DIR = "dependencies/human"

# Configure logger
setup_logger(Path(__file__).stem, LOG_LEVEL)


def main() -> None:
    """Main function to orchestrate the cancer data processing workflow."""
    logger.info("Starting cancer data processing")

    # Create necessary directories
    Path(os.path.join(ROOT_DIR, "raw")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(ROOT_DIR, "processed")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(ROOT_DIR, "raw", "betas")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(ROOT_DIR, "raw", "metadata")).mkdir(parents=True, exist_ok=True)

    # Define file paths
    raw_csv_path = os.path.join(ROOT_DIR, "raw.csv")
    betas_file_path = os.path.join(ROOT_DIR, "raw", "betas", "betas.arrow")
    metadata_file_path = os.path.join(ROOT_DIR, "raw", "metadata", "metadata.arrow")
    train_file_path = os.path.join(ROOT_DIR, "raw", "betas", "train.arrow")
    val_file_path = os.path.join(ROOT_DIR, "raw", "betas", "val.arrow")
    test_file_path = os.path.join(ROOT_DIR, "raw", "betas", "test.arrow")

    # Read data
    cancer_df = pd.read_csv(raw_csv_path)

    # Create metadata dataframe
    metadata_df = cancer_df[["sample_id", "tissue_origin", "cancer"]]
    metadata_df.to_feather(metadata_file_path)
    print(metadata_df.info())
    logger.info(
        f"Saved processed metadata to {ROOT_DIR}/raw/metadata with shape {metadata_df.shape}",
    )

    # Get beta value columns (all columns except metadata columns)
    beta_cols = [col for col in cancer_df.columns if col not in metadata_df.columns]

    # Replace values outside [0,1] with NaN for beta value columns
    cancer_df[beta_cols] = cancer_df[beta_cols].mask(
        (cancer_df[beta_cols] > 1) | (cancer_df[beta_cols] < 0),
    )

    # Create train/val/test splits
    train_df, temp_df = train_test_split(cancer_df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Save splits
    cancer_df.to_feather(betas_file_path)
    train_df.to_feather(train_file_path)
    val_df.to_feather(val_file_path)
    test_df.to_feather(test_file_path)
    logger.info(
        f"Saved full and train/val/test splits to {ROOT_DIR}/raw/betas with shapes "
        f"{cancer_df.shape}, {train_df.shape}, {val_df.shape}, {test_df.shape}",
    )

    # Memory-map the data
    embedder = DNALLMEmbedder(dependencies_dir=DEPENDENCIES_DIR)
    prober = IlluminaMethylationProber(dependencies_dir=DEPENDENCIES_DIR, embedder=embedder)

    datasaver = CpGPTDataSaver(
        data_paths=os.path.join(ROOT_DIR, "raw", "betas", "betas.arrow"),
        processed_dir=os.path.join(ROOT_DIR, "processed", "full"),
        metadata_cols=["cancer"],
    )
    datasaver.process_files(prober, embedder)
    logger.info("Memory-mapped full dataset")

    # Process each split
    for split in ["train", "val", "test"]:
        datasaver = CpGPTDataSaver(
            data_paths=os.path.join(ROOT_DIR, "raw", "betas", f"{split}.arrow"),
            processed_dir=os.path.join(ROOT_DIR, "processed", split),
            metadata_cols=["cancer"],
        )
        datasaver.process_files(prober, embedder)
        logger.info(f"Processed {split} split")
    logger.info("Memory-mapping completed successfully")


if __name__ == "__main__":
    main()
