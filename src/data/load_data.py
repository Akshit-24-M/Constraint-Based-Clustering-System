"""
data_loader.py
==============
Handles loading, cleaning, encoding, and normalizing the Mall Customers dataset.

Dataset columns:
  - CustomerID       : Unique customer identifier (dropped for clustering)
  - Genre            : Gender of customer (Male/Female)  -> encoded as 0/1
  - Age              : Customer age (integer)
  - Annual Income    : Annual income in k$ (integer)
  - Spending Score   : Score 1-100 assigned by mall (integer)

Features used for clustering:
  - Age, Annual Income (k$), Spending Score (1-100)
  (Genre is available but optional; by default excluded for cleaner segmentation)
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
GENRE_COL = "Genre"
ID_COL    = "CustomerID"


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Mall Customers CSV file into a pandas DataFrame.

    Parameters
    ----------
    filepath : str
        Path to Mall_Customers.csv

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all original columns.

    Raises
    ------
    FileNotFoundError
        If the specified CSV file is not found.
    ValueError
        If required columns are missing.
    """
    logger.info("Loading dataset from: %s", filepath)
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. "
            "Place Mall_Customers.csv in the project directory."
        )

    # ── Validate required columns ──────────────────────────────────────────
    required_cols = {ID_COL, GENRE_COL, "Age",
                     "Annual Income (k$)", "Spending Score (1-100)"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    logger.info("Dataset loaded: %d rows × %d cols", *df.shape)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe:
      1. Drop duplicate rows
      2. Drop rows with null values
      3. Validate numeric ranges

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from load_data().

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe (reset index).
    """
    logger.info("Starting data cleaning …")

    before = len(df)
    df = df.drop_duplicates()
    df = df.dropna()
    after = len(df)

    if before != after:
        logger.warning("Removed %d rows during cleaning.", before - after)

    # ── Sanity-check numeric ranges ───────────────────────────────────────
    _validate_range(df, "Age", 0, 120)
    _validate_range(df, "Annual Income (k$)", 0, 10_000)
    _validate_range(df, "Spending Score (1-100)", 1, 100)

    df = df.reset_index(drop=True)
    logger.info("Cleaning complete: %d rows remain.", len(df))
    return df


def encode_features(df: pd.DataFrame,
                    include_genre: bool = False) -> pd.DataFrame:
    """
    Encode categorical variables and select features for clustering.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.
    include_genre : bool
        If True, encode 'Genre' (Male→0, Female→1) and include it as a feature.

    Returns
    -------
    pd.DataFrame
        DataFrame containing only the selected feature columns (numeric).
    """
    df = df.copy()

    if include_genre:
        # Binary encode: Male → 0, Female → 1
        df[GENRE_COL] = df[GENRE_COL].map({"Male": 0, "Female": 1})
        features = [GENRE_COL] + DEFAULT_FEATURES
        logger.info("Features (with Genre): %s", features)
    else:
        features = DEFAULT_FEATURES
        logger.info("Features (without Genre): %s", features)

    return df[features].astype(float)


def normalize_features(feature_df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """
    Standardize features to zero mean and unit variance using StandardScaler.

    Parameters
    ----------
    feature_df : pd.DataFrame
        Numeric feature DataFrame from encode_features().

    Returns
    -------
    X_scaled : np.ndarray  (n_samples, n_features)
        Normalized feature matrix.
    scaler : StandardScaler
        Fitted scaler (for inverse_transform if needed).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df)
    logger.info(
        "Normalization complete. Mean≈0: %s | Std≈1: %s",
        np.allclose(X_scaled.mean(axis=0), 0, atol=1e-8),
        np.allclose(X_scaled.std(axis=0),  1, atol=1e-1),
    )
    return X_scaled, scaler


def prepare_data(filepath: str,
                 include_genre: bool = False
                 ) -> tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    """
    End-to-end pipeline: load → clean → encode → normalize.

    Parameters
    ----------
    filepath : str
        Path to Mall_Customers.csv
    include_genre : bool
        Whether to include the Genre feature.

    Returns
    -------
    X_scaled : np.ndarray       Normalized feature matrix (n_samples, n_features)
    df_clean : pd.DataFrame     Cleaned original dataframe (aligned index)
    scaler   : StandardScaler   Fitted scaler
    """
    df_raw    = load_data(filepath)
    df_clean  = clean_data(df_raw)
    feat_df   = encode_features(df_clean, include_genre=include_genre)
    X_scaled, scaler = normalize_features(feat_df)
    return X_scaled, df_clean, scaler


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _validate_range(df: pd.DataFrame, col: str, lo: float, hi: float) -> None:
    """Log a warning if any value in `col` falls outside [lo, hi]."""
    out_of_range = df[(df[col] < lo) | (df[col] > hi)]
    if not out_of_range.empty:
        logger.warning(
            "Column '%s' has %d values outside [%s, %s]. Rows: %s",
            col, len(out_of_range), lo, hi,
            out_of_range.index.tolist()[:5],
        )
