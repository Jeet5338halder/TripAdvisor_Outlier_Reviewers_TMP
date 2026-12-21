"""Data loading, validation, EDA summaries, and preprocessing utilities."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATH, FEATURE_COLUMNS, ID_COLUMN, RANDOM_STATE


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Load the TripAdvisor reviews dataset and validate expected schema."""
    df = pd.read_csv(path)
    expected = {ID_COLUMN, *FEATURE_COLUMNS}
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_cols)}")
    return df


def compute_data_quality_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Compute dimensions, missing values, duplicates, and identifier uniqueness."""
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "missing_total": int(df.isnull().sum().sum()),
        "full_duplicates": int(df.duplicated().sum()),
        "unique_user_ids": int(df[ID_COLUMN].nunique()),
        "feature_only_duplicates": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
    }


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return extended descriptive statistics including IQR, skewness, and kurtosis."""
    stats = df[FEATURE_COLUMNS].describe().T
    stats["median"] = df[FEATURE_COLUMNS].median()
    stats["iqr"] = stats["75%"] - stats["25%"]
    stats["skewness"] = df[FEATURE_COLUMNS].skew()
    stats["kurtosis"] = df[FEATURE_COLUMNS].kurtosis()

    # Count univariate IQR outliers per feature
    q1 = stats["25%"]
    q3 = stats["75%"]
    iqr = stats["iqr"]
    iqr_outliers = {}
    for col in FEATURE_COLUMNS:
        lower = q1[col] - 1.5 * iqr[col]
        upper = q3[col] + 1.5 * iqr[col]
        iqr_outliers[col] = int(((df[col] < lower) | (df[col] > upper)).sum())
    stats["iqr_outliers"] = pd.Series(iqr_outliers)
    return stats


def preprocess_features(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    """Exclude identifier column and apply StandardScaler to numeric rating features."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURE_COLUMNS].values)
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLUMNS, index=df.index)
    return X_scaled, X_scaled_df, scaler


def compute_projections(
    X_scaled: np.ndarray, random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, PCA]:
    """Compute 2D/3D PCA and 2D t-SNE projections for visualization."""
    pca_3d = PCA(n_components=3, random_state=random_state)
    coords_pca = pca_3d.fit_transform(X_scaled)

    tsne_2d = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    )
    coords_tsne = tsne_2d.fit_transform(X_scaled)

    proj_df = pd.DataFrame(
        {
            "PC1": coords_pca[:, 0],
            "PC2": coords_pca[:, 1],
            "PC3": coords_pca[:, 2],
            "tSNE1": coords_tsne[:, 0],
            "tSNE2": coords_tsne[:, 1],
        }
    )
    return proj_df, pca_3d
