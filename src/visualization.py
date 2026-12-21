"""Visualization functions for EDA, tuning, anomaly detection, and comparison."""

import os
import tempfile
from pathlib import Path
from typing import Dict

# Ensure Matplotlib uses a writable config/cache directory on Windows
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FEATURE_COLUMNS, FEATURE_LABELS, FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str, figures_dir: Path = FIGURES_DIR) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_eda_distributions(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot histograms with KDE and boxplots for all 4 rating features."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    palette = ["#2b5c8f", "#2e8b57", "#d97706", "#8b3a62"]

    for idx, col in enumerate(FEATURE_COLUMNS):
        label = FEATURE_LABELS[col]
        sns.histplot(df[col], kde=True, ax=axes[0, idx], color=palette[idx], bins=25)
        axes[0, idx].set_title(f"{label} Distribution", fontsize=11, fontweight="bold")
        axes[0, idx].set_xlabel("Average Rating")
        axes[0, idx].set_ylabel("User Count")

        sns.boxplot(x=df[col], ax=axes[1, idx], color=palette[idx], width=0.45)
        axes[1, idx].set_title(f"{label} Boxplot", fontsize=11, fontweight="bold")
        axes[1, idx].set_xlabel("Average Rating")

    fig.suptitle(
        "Exploratory Data Analysis: Feature Distributions & Univariate Outliers",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, "01_eda_distributions.png", figures_dir)


def plot_eda_correlations(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Plot Pearson and Spearman correlation heatmaps side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    short_labels = [FEATURE_LABELS[c].replace(" Rating", "") for c in FEATURE_COLUMNS]

    pearson = df[FEATURE_COLUMNS].corr(method="pearson")
    spearman = df[FEATURE_COLUMNS].corr(method="spearman")

    for ax, mat, title in [
        (axes[0], pearson, "Pearson Correlation Matrix"),
        (axes[1], spearman, "Spearman Rank Correlation Matrix"),
    ]:
        sns.heatmap(
            mat,
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            xticklabels=short_labels,
            yticklabels=short_labels,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")

    fig.suptitle(
        "Correlation Analysis Across TripAdvisor Attraction Categories",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return _save_fig(fig, "02_eda_correlations.png", figures_dir)


def plot_if_tuning(
    tuning_df: pd.DataFrame,
    scores: np.ndarray,
    if_outliers: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot Isolation Forest contamination sensitivity and anomaly score distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: contamination sensitivity across n_estimators
    for n_est in sorted(tuning_df["n_estimators"].unique()):
        sub = tuning_df[tuning_df["n_estimators"] == n_est]
        axes[0].plot(
            sub["contamination"],
            sub["outlier_score_max"],
            marker="o",
            label=f"n_estimators={n_est}",
        )
    axes[0].axvline(0.05, color="crimson", linestyle="--", label="Selected (0.05)")
    axes[0].set_title("Isolation Forest: Score Threshold vs. Contamination", fontweight="bold")
    axes[0].set_xlabel("Contamination Parameter")
    axes[0].set_ylabel("Max Anomaly Score Among Flagged Outliers")
    axes[0].legend(fontsize=9)

    # Right: score histogram for selected model
    sns.histplot(scores[if_outliers == 0], bins=30, color="#2b5c8f", alpha=0.75, label="Normal", ax=axes[1])
    sns.histplot(scores[if_outliers == 1], bins=15, color="#dc2626", alpha=0.85, label="Outlier (Anomaly)", ax=axes[1])
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision Boundary (0.0)")
    axes[1].set_title("Isolation Forest Anomaly Score Distribution (contam=0.05)", fontweight="bold")
    axes[1].set_xlabel("Decision Function Score (Lower = More Anomalous)")
    axes[1].set_ylabel("User Count")
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, "03_isolation_forest_tuning.png", figures_dir)


def plot_dbscan_tuning(
    k_distances: Dict[int, np.ndarray],
    tuning_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot DBSCAN k-distance elbow curve and (min_samples, eps) noise percentage heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for k, dists in k_distances.items():
        axes[0].plot(np.arange(len(dists)), dists, label=f"k = {k}")
    axes[0].axhline(1.0, color="crimson", linestyle="--", label="Selected eps = 1.0")
    axes[0].set_title("DBSCAN k-Distance Elbow Plot (Scaled Features)", fontweight="bold")
    axes[0].set_xlabel("Users Sorted by k-NN Distance")
    axes[0].set_ylabel("Euclidean Distance to k-th Nearest Neighbor")
    axes[0].legend()

    pivot_noise = tuning_df.pivot(index="min_samples", columns="eps", values="noise_pct")
    sns.heatmap(pivot_noise, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1])
    axes[1].set_title("DBSCAN Noise / Outlier Percentage (%) Grid", fontweight="bold")
    axes[1].set_xlabel("eps")
    axes[1].set_ylabel("min_samples")

    fig.tight_layout()
    return _save_fig(fig, "04_dbscan_tuning.png", figures_dir)


def plot_pca_comparison(
    results_df: pd.DataFrame,
    proj_df: pd.DataFrame,
    explained_var: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot 2D PCA projections side by side for Isolation Forest and DBSCAN."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Isolation Forest
    normal_if = results_df["if_outlier"] == 0
    axes[0].scatter(
        proj_df.loc[normal_if, "PC1"],
        proj_df.loc[normal_if, "PC2"],
        c="#2b5c8f",
        alpha=0.55,
        s=28,
        label=f"Normal (n={normal_if.sum()})",
    )
    axes[0].scatter(
        proj_df.loc[~normal_if, "PC1"],
        proj_df.loc[~normal_if, "PC2"],
        c="#dc2626",
        marker="X",
        s=70,
        edgecolor="black",
        linewidth=0.5,
        label=f"IF Outlier (n={(~normal_if).sum()})",
    )
    axes[0].set_title("Isolation Forest Anomalies (2D PCA)", fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% var)")
    axes[0].legend()

    # Right: DBSCAN clusters & noise
    clusters = sorted(results_df["dbscan_cluster"].unique())
    cluster_colors = ["#2b5c8f", "#2e8b57", "#d97706", "#6b21a8"]
    for c in clusters:
        mask = results_df["dbscan_cluster"] == c
        if c == -1:
            axes[1].scatter(
                proj_df.loc[mask, "PC1"],
                proj_df.loc[mask, "PC2"],
                c="#dc2626",
                marker="X",
                s=70,
                edgecolor="black",
                linewidth=0.5,
                label=f"DBSCAN Noise / Outlier (n={mask.sum()})",
            )
        else:
            axes[1].scatter(
                proj_df.loc[mask, "PC1"],
                proj_df.loc[mask, "PC2"],
                c=cluster_colors[c % len(cluster_colors)],
                alpha=0.55,
                s=28,
                label=f"Cluster {c} (n={mask.sum()})",
            )
    axes[1].set_title("DBSCAN Clusters & Outliers (2D PCA)", fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% var)")
    axes[1].legend()

    fig.suptitle(
        "Anomaly Detection Comparison in 2D PCA Space",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, "05_pca_model_comparison.png", figures_dir)


def plot_tsne_and_3d_pca(
    results_df: pd.DataFrame,
    proj_df: pd.DataFrame,
    explained_var: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot 2D t-SNE and 3D PCA colored by consensus/model-specific detection group."""
    fig = plt.figure(figsize=(15, 6))
    group_styles = {
        "Normal": ("#94a3b8", "o", 22, 0.45),
        "Consensus Anomaly": ("#dc2626", "X", 85, 0.95),
        "IF-Only Anomaly": ("#f59e0b", "^", 75, 0.90),
        "DBSCAN-Only Anomaly": ("#7c3aed", "s", 65, 0.90),
    }

    ax1 = fig.add_subplot(1, 2, 1)
    for grp, (color, marker, size, alpha) in group_styles.items():
        mask = results_df["detection_group"] == grp
        if mask.any():
            ax1.scatter(
                proj_df.loc[mask, "tSNE1"],
                proj_df.loc[mask, "tSNE2"],
                c=color,
                marker=marker,
                s=size,
                alpha=alpha,
                edgecolor="black" if grp != "Normal" else "none",
                linewidth=0.5,
                label=f"{grp} (n={mask.sum()})",
            )
    ax1.set_title("2D t-SNE Projection by Detection Group", fontweight="bold")
    ax1.set_xlabel("t-SNE Dimension 1")
    ax1.set_ylabel("t-SNE Dimension 2")
    ax1.legend(fontsize=8.5)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for grp, (color, marker, size, alpha) in group_styles.items():
        mask = results_df["detection_group"] == grp
        if mask.any():
            ax2.scatter(
                proj_df.loc[mask, "PC1"],
                proj_df.loc[mask, "PC2"],
                proj_df.loc[mask, "PC3"],
                c=color,
                marker=marker,
                s=size * 0.75,
                alpha=alpha,
                label=f"{grp} (n={mask.sum()})",
            )
    ax2.set_title("3D PCA Projection by Detection Group", fontweight="bold")
    ax2.set_xlabel(f"PC1 ({explained_var[0]*100:.1f}%)")
    ax2.set_ylabel(f"PC2 ({explained_var[1]*100:.1f}%)")
    ax2.set_zlabel(f"PC3 ({explained_var[2]*100:.1f}%)")

    fig.tight_layout()
    return _save_fig(fig, "06_tsne_and_3d_pca_consensus.png", figures_dir)


def plot_agreement_and_profiles(
    results_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Plot confusion/agreement matrix and mean rating profile by detection group."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    ct = pd.crosstab(
        results_df["if_outlier"].map({0: "IF: Normal", 1: "IF: Outlier"}),
        results_df["dbscan_outlier"].map({0: "DBSCAN: Normal", 1: "DBSCAN: Outlier"}),
    )
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0])
    axes[0].set_title("Model Agreement Contingency Matrix", fontweight="bold")
    axes[0].set_xlabel("DBSCAN Prediction")
    axes[0].set_ylabel("Isolation Forest Prediction")

    group_order = ["Normal", "Consensus Anomaly", "IF-Only Anomaly", "DBSCAN-Only Anomaly"]
    present_groups = [g for g in group_order if g in results_df["detection_group"].values]
    means_df = results_df.groupby("detection_group")[FEATURE_COLUMNS].mean().loc[present_groups]
    means_df.columns = [FEATURE_LABELS[c].replace(" Rating", "") for c in FEATURE_COLUMNS]
    means_df.T.plot(
        kind="bar",
        ax=axes[1],
        color=["#64748b", "#dc2626", "#f59e0b", "#7c3aed"][: len(present_groups)],
        width=0.75,
    )
    axes[1].set_title("Mean Attraction Ratings by Detection Group", fontweight="bold")
    axes[1].set_xlabel("Attraction Category")
    axes[1].set_ylabel("Mean User Rating")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Detection Group", fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, "07_agreement_and_feature_profiles.png", figures_dir)
