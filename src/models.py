"""Anomaly detection models, hyperparameter tuning, and comparison utilities."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import cohen_kappa_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.config import (
    DBSCAN_BEST_PARAMS,
    DBSCAN_EPS_GRID,
    DBSCAN_MIN_SAMPLES_GRID,
    FEATURE_COLUMNS,
    IF_BEST_PARAMS,
    IF_CONTAMINATION_GRID,
    IF_N_ESTIMATORS_GRID,
    RANDOM_STATE,
)


def tune_isolation_forest(
    X_scaled: np.ndarray,
    contamination_grid: List[float] = IF_CONTAMINATION_GRID,
    n_estimators_grid: List[int] = IF_N_ESTIMATORS_GRID,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate Isolation Forest across contamination and n_estimators values."""
    rows = []
    for n_est in n_estimators_grid:
        for contam in contamination_grid:
            model = IsolationForest(
                n_estimators=n_est,
                contamination=contam,
                random_state=random_state,
            )
            preds = model.fit_predict(X_scaled)
            scores = model.decision_function(X_scaled)
            is_outlier = preds == -1
            n_out = int(is_outlier.sum())
            rows.append(
                {
                    "n_estimators": n_est,
                    "contamination": contam,
                    "n_outliers": n_out,
                    "outlier_pct": round(100.0 * n_out / len(X_scaled), 2),
                    "score_mean": round(float(scores.mean()), 5),
                    "score_std": round(float(scores.std()), 5),
                    "score_min": round(float(scores.min()), 5),
                    "outlier_score_max": round(float(scores[is_outlier].max()), 5),
                    "normal_score_min": round(float(scores[~is_outlier].min()), 5),
                }
            )
    return pd.DataFrame(rows)


def fit_isolation_forest(
    X_scaled: np.ndarray,
    params: Dict = None,
) -> Tuple[IsolationForest, np.ndarray, np.ndarray]:
    """Fit Isolation Forest and return model, binary outlier flags (1=outlier), and scores."""
    cfg = dict(IF_BEST_PARAMS if params is None else params)
    model = IsolationForest(**cfg)
    raw_preds = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)
    is_outlier = (raw_preds == -1).astype(int)
    return model, is_outlier, scores


def compute_k_distances(
    X_scaled: np.ndarray, k_values: List[int] = None
) -> Dict[int, np.ndarray]:
    """Compute sorted k-nearest-neighbor distances for DBSCAN eps selection."""
    if k_values is None:
        k_values = [4, 5, 8]
    results = {}
    for k in k_values:
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(X_scaled)
        distances, _ = nn.kneighbors(X_scaled)
        results[k] = np.sort(distances[:, -1])
    return results


def tune_dbscan(
    X_scaled: np.ndarray,
    eps_grid: List[float] = DBSCAN_EPS_GRID,
    min_samples_grid: List[int] = DBSCAN_MIN_SAMPLES_GRID,
) -> pd.DataFrame:
    """Grid-search DBSCAN over eps and min_samples and record cluster/noise metrics."""
    rows = []
    for ms in min_samples_grid:
        for eps in eps_grid:
            db = DBSCAN(eps=eps, min_samples=ms, metric="euclidean")
            labels = db.fit_predict(X_scaled)
            n_noise = int((labels == -1).sum())
            unique_clusters = set(labels) - {-1}
            n_clusters = len(unique_clusters)
            non_noise_mask = labels != -1

            if n_clusters >= 2 and int(non_noise_mask.sum()) > n_clusters:
                sil_non_noise = float(
                    silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask])
                )
            else:
                sil_non_noise = np.nan

            rows.append(
                {
                    "min_samples": ms,
                    "eps": eps,
                    "n_clusters": n_clusters,
                    "n_noise": n_noise,
                    "noise_pct": round(100.0 * n_noise / len(X_scaled), 2),
                    "silhouette_non_noise": (
                        round(sil_non_noise, 4) if not np.isnan(sil_non_noise) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def fit_dbscan(
    X_scaled: np.ndarray,
    params: Dict = None,
) -> Tuple[DBSCAN, np.ndarray, np.ndarray]:
    """Fit DBSCAN and return model, cluster labels (-1=noise), and binary outlier flags."""
    cfg = dict(DBSCAN_BEST_PARAMS if params is None else params)
    model = DBSCAN(**cfg)
    labels = model.fit_predict(X_scaled)
    is_outlier = (labels == -1).astype(int)
    return model, labels, is_outlier


def classify_anomaly_pattern(
    row: pd.Series, feature_means: pd.Series, feature_stds: pd.Series
) -> str:
    """Describe why a flagged user deviates from the dataset norm using z-scores."""
    z = (row[FEATURE_COLUMNS] - feature_means) / feature_stds
    high_cats = [c.replace("avg_", "").replace("_rating", "") for c in FEATURE_COLUMNS if z[c] >= 2.0]
    low_cats = [c.replace("avg_", "").replace("_rating", "") for c in FEATURE_COLUMNS if z[c] <= -1.5]

    if len(high_cats) >= 3:
        return "Consistently high ratings across categories"
    if len(low_cats) >= 3:
        return "Consistently low ratings across categories"
    if high_cats and low_cats:
        return f"Mixed extreme profile (high: {', '.join(high_cats)}; low: {', '.join(low_cats)})"
    if high_cats:
        return f"Elevated rating(s) in: {', '.join(high_cats)}"
    if low_cats:
        return f"Depressed rating(s) in: {', '.join(low_cats)}"
    return "Unusual multi-feature combination (low local density)"


def compare_models(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    if_outliers: np.ndarray,
    if_scores: np.ndarray,
    db_labels: np.ndarray,
    db_outliers: np.ndarray,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Compute agreement, overlap, and score-vs-distance correlation between IF and DBSCAN."""
    both_outlier = int(((if_outliers == 1) & (db_outliers == 1)).sum())
    if_only = int(((if_outliers == 1) & (db_outliers == 0)).sum())
    db_only = int(((if_outliers == 0) & (db_outliers == 1)).sum())
    both_normal = int(((if_outliers == 0) & (db_outliers == 0)).sum())
    union_outliers = both_outlier + if_only + db_only

    jaccard = both_outlier / union_outliers if union_outliers > 0 else 0.0
    kappa = float(cohen_kappa_score(if_outliers, db_outliers))
    agreement_pct = 100.0 * (both_outlier + both_normal) / len(df)

    # Compare IF decision score against 5-NN Euclidean distance
    nn = NearestNeighbors(n_neighbors=DBSCAN_BEST_PARAMS["min_samples"])
    nn.fit(X_scaled)
    dists, _ = nn.kneighbors(X_scaled)
    kth_dist = dists[:, -1]
    rho, p_val = spearmanr(if_scores, kth_dist)

    summary = {
        "n_total": len(df),
        "if_outliers": int(if_outliers.sum()),
        "dbscan_outliers": int(db_outliers.sum()),
        "dbscan_clusters": int(len(set(db_labels) - {-1})),
        "consensus_outliers": both_outlier,
        "if_only_outliers": if_only,
        "dbscan_only_outliers": db_only,
        "both_normal": both_normal,
        "jaccard_similarity": round(jaccard, 4),
        "cohens_kappa": round(kappa, 4),
        "overall_agreement_pct": round(agreement_pct, 2),
        "spearman_if_score_vs_knn_dist": round(float(rho), 4),
        "spearman_p_value": float(p_val),
    }

    # Build enriched results dataframe
    results = df.copy()
    results["if_score"] = np.round(if_scores, 5)
    results["if_outlier"] = if_outliers
    results["dbscan_cluster"] = db_labels
    results["dbscan_outlier"] = db_outliers
    results["knn_5_distance"] = np.round(kth_dist, 4)

    status = np.where(
        (if_outliers == 1) & (db_outliers == 1),
        "Consensus Anomaly",
        np.where(
            if_outliers == 1,
            "IF-Only Anomaly",
            np.where(db_outliers == 1, "DBSCAN-Only Anomaly", "Normal"),
        ),
    )
    results["detection_group"] = status

    means = df[FEATURE_COLUMNS].mean()
    stds = df[FEATURE_COLUMNS].std()
    results["anomaly_profile"] = results.apply(
        lambda r: classify_anomaly_pattern(r, means, stds)
        if r["detection_group"] != "Normal"
        else "Normal pattern",
        axis=1,
    )
    return summary, results
