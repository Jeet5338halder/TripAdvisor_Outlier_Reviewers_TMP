"""End-to-end pipeline script for Identifying Outlier Reviewers on TripAdvisor."""

import json

import pandas as pd

from src.config import FEATURE_COLUMNS, FIGURES_DIR, TABLES_DIR
from src.models import (
    compare_models,
    compute_k_distances,
    fit_dbscan,
    fit_isolation_forest,
    tune_dbscan,
    tune_isolation_forest,
)
from src.preprocessing import (
    compute_data_quality_summary,
    compute_descriptive_stats,
    compute_projections,
    load_dataset,
    preprocess_features,
)
from src.visualization import (
    plot_agreement_and_profiles,
    plot_dbscan_tuning,
    plot_eda_correlations,
    plot_eda_distributions,
    plot_if_tuning,
    plot_pca_comparison,
    plot_tsne_and_3d_pca,
)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & EDA
    df = load_dataset()
    quality = compute_data_quality_summary(df)
    stats_df = compute_descriptive_stats(df)
    stats_df.to_csv(TABLES_DIR / "eda_descriptive_stats.csv")
    df[FEATURE_COLUMNS].corr(method="pearson").to_csv(TABLES_DIR / "eda_pearson_corr.csv")
    df[FEATURE_COLUMNS].corr(method="spearman").to_csv(TABLES_DIR / "eda_spearman_corr.csv")

    # 2. Preprocessing & Dimensionality Reduction
    X_scaled, _, _ = preprocess_features(df)
    proj_df, pca_3d = compute_projections(X_scaled)

    # 3. Isolation Forest Tuning & Fitting
    if_tuning_df = tune_isolation_forest(X_scaled)
    if_tuning_df.to_csv(TABLES_DIR / "isolation_forest_tuning.csv", index=False)
    _, if_outliers, if_scores = fit_isolation_forest(X_scaled)

    # 4. DBSCAN Tuning & Fitting
    k_dists = compute_k_distances(X_scaled, k_values=[4, 5, 8])
    db_tuning_df = tune_dbscan(X_scaled)
    db_tuning_df.to_csv(TABLES_DIR / "dbscan_tuning.csv", index=False)
    _, db_labels, db_outliers = fit_dbscan(X_scaled)

    # 5. Model Comparison & Outlier Profiles
    comp_summary, results_df = compare_models(
        df, X_scaled, if_outliers, if_scores, db_labels, db_outliers
    )
    results_df.to_csv(TABLES_DIR / "all_users_anomaly_results.csv", index=False)
    results_df[results_df["detection_group"] != "Normal"].sort_values(
        by="if_score", ascending=True
    ).to_csv(TABLES_DIR / "flagged_outlier_reviewers.csv", index=False)

    group_profile_summary = results_df.groupby("detection_group")[FEATURE_COLUMNS].agg(
        ["count", "mean", "std", "min", "max"]
    )
    group_profile_summary.to_csv(TABLES_DIR / "detection_group_profiles.csv")

    summary_payload = {
        "data_quality": quality,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca_3d.explained_variance_ratio_],
        "model_comparison": comp_summary,
    }
    (TABLES_DIR / "pipeline_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # 6. Visualizations
    plot_eda_distributions(df, FIGURES_DIR)
    plot_eda_correlations(df, FIGURES_DIR)
    plot_if_tuning(if_tuning_df, if_scores, if_outliers, FIGURES_DIR)
    plot_dbscan_tuning(k_dists, db_tuning_df, FIGURES_DIR)
    plot_pca_comparison(results_df, proj_df, pca_3d.explained_variance_ratio_, FIGURES_DIR)
    plot_tsne_and_3d_pca(results_df, proj_df, pca_3d.explained_variance_ratio_, FIGURES_DIR)
    plot_agreement_and_profiles(results_df, FIGURES_DIR)

    print("Pipeline completed successfully.")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
