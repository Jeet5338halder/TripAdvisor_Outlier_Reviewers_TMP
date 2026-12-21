# Identifying Outlier Reviewers on TripAdvisor

An unsupervised machine learning project that identifies TripAdvisor reviewers with unusual rating patterns across four attraction categories using **Isolation Forest** and **DBSCAN**, compares their behavior, and profiles consensus vs. model-specific anomalies.

---

## 1. Problem Statement & Motivation

Online review platforms rely on trustworthy user ratings to guide travelers and rank venues. However, a small subset of reviewers exhibit rating behaviors that deviate sharply from the majority—such as consistently extreme ratings or highly skewed category preferences. Identifying these statistical outliers supports:

- **Data quality assurance:** Flagging potential data entry errors or aggregation artifacts.
- **Niche preference discovery:** Understanding users whose attraction preferences diverge from mainstream patterns.
- **Review integrity triage:** Surfacing unusual rating profiles for further qualitative investigation (note: statistical anomaly detection alone does **not** establish fraud without corroborating evidence such as review text or timestamps).

---

## 2. Dataset Description

The dataset (`tripadvisor_reviews.csv`) contains **980 rows** and **5 columns**:

| Column | Type | Description |
| --- | --- | --- |
| `user_id` | `str` | Unique reviewer identifier (`User 1` – `User 980`). Excluded from model features. |
| `avg_museum_rating` | `float64` | Average rating given by the user for museums. |
| `avg_park_rating` | `float64` | Average rating given by the user for parks. |
| `avg_restaurant_rating` | `float64` | Average rating given by the user for restaurants. |
| `avg_nightlife_rating` | `float64` | Average rating given by the user for nightlife venues. |

### Data Quality & Preprocessing Decisions
- **Missing values:** `0` missing values across all columns.
- **Duplicates:** `0` full-row duplicates and `980` unique `user_id`s. There are `39` feature-only duplicates (distinct users sharing identical 2-decimal rounded category averages); these are **retained** because each row represents a distinct reviewer and density-based clustering (DBSCAN) requires accurate user density.
- **Identifier exclusion:** `user_id` is excluded from modeling and retained only for reporting flagged reviewers.
- **Feature scaling:** `StandardScaler` (zero mean, unit variance) is applied to the 4 rating columns. Scaling is essential for distance-based DBSCAN because feature standard deviations vary substantially (from `0.28` for nightlife to `0.79` for restaurants), and is applied consistently to Isolation Forest as well.

---

## 3. Methodology & Algorithms

### 3.1 Isolation Forest
- **Principle:** Builds an ensemble of random binary trees (`iTrees`). Anomalies are *few and different*, so they are isolated closer to the root (shorter path lengths), yielding lower `decision_function` scores.
- **Tuning:** Evaluated `contamination` in `[0.01, 0.02, 0.03, 0.05, 0.07, 0.10]` and `n_estimators` in `[50, 100, 200, 300]`.
- **Selected configuration:** `n_estimators=200`, `contamination=0.05`, `random_state=42`, flagging **49 outliers (5.00%)**.

### 3.2 DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
- **Principle:** Groups densely packed users into clusters using neighborhood radius `eps` and core-point threshold `min_samples`. Users in low-density regions that are neither core nor border points are labeled `-1` (noise/outliers).
- **Tuning:** Used k-distance elbow plots (`k = 4, 5, 8`) alongside a grid search over `min_samples` in `[4, 5, 6, 8, 10]` and `eps` in `[0.5, ..., 1.3]`.
- **Selected configuration:** `eps=1.0`, `min_samples=5`, `metric="euclidean"`, yielding **2 dense clusters** (`930` and `4` users) and **46 noise/outlier users (4.69%)**.

---

## 4. Key Results & Model Comparison

### Agreement & Correlation Summary
| Metric | Value |
| --- | --- |
| Total Reviewers | 980 |
| Isolation Forest Outliers | 49 (5.00%) |
| DBSCAN Outliers (Noise) | 46 (4.69%) |
| Consensus Outliers (Both Models) | 34 |
| IF-Only Outliers | 15 |
| DBSCAN-Only Outliers | 12 |
| Both Normal | 919 |
| Overall Agreement | 97.24% |
| Jaccard Similarity (Outlier Sets) | 0.5574 |
| Cohen's Kappa | 0.7013 |
| Spearman Corr. (IF Score vs. 5-NN Distance) | -0.7991 (`p = 2.31e-218`) |

### Detection Group Rating Profiles (Means)
| Detection Group | Count | Museum | Park | Restaurant | Nightlife |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Normal** | 919 | 1.87 | 2.34 | 2.01 | 1.49 |
| **Consensus Anomaly** | 34 | 2.32 | 2.91 | 2.15 | 2.48 |
| **IF-Only Anomaly** | 15 | 2.52 | 1.91 | 2.05 | 1.58 |
| **DBSCAN-Only Anomaly** | 12 | 1.92 | 2.25 | 1.75 | 2.09 |

### Interpretation
- **Consensus Anomalies (34 users):** Stand out most strongly on `avg_nightlife_rating` (mean `2.48` vs. `1.49` for normal users, dataset skewness `5.26`) and `avg_park_rating` (`2.91` vs. `2.34`). Top examples include `User 667` (nightlife `4.44`, museum `2.95`, restaurant `2.94`) and `User 248` (nightlife `3.73`, restaurant `3.08`, park `2.96`).
- **IF-Only Anomalies (15 users):** Tend to exhibit mixed or axis-extreme profiles—elevated museum ratings (`2.52`) paired with lower park ratings (`1.91`)—which random orthogonal tree splits isolate rapidly even when local density is moderate.
- **DBSCAN-Only Anomalies (12 users):** Sit in locally sparse neighborhoods just outside the `eps=1.0` core radius, typically with moderately elevated nightlife ratings (`2.09`) and lower restaurant ratings (`1.75`).

---

## 5. Project Structure

```text
TripAdvisor_Outlier_Reviewers_TMP/
├── tripadvisor_reviews.csv          # Original dataset (unmodified)
├── tripprob.pdf, trip2.pdf,         # Original project requirement PDFs (unmodified)
│   trip3.pdf, trip4.pdf
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── src/
│   ├── __init__.py
│   ├── config.py                    # Paths, feature names, hyperparameters
│   ├── preprocessing.py             # Loading, quality checks, StandardScaler, PCA/t-SNE
│   ├── models.py                    # Isolation Forest & DBSCAN tuning, fitting, comparison
│   ├── visualization.py             # Saved figure generators
│   └── run_pipeline.py              # End-to-end CLI pipeline
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_isolation_forest_anomaly_detection.ipynb
│   ├── 03_dbscan_anomaly_detection.ipynb
│   └── 04_model_comparison_and_interpretation.ipynb
└── outputs/
    ├── figures/                     # 7 saved PNG visualizations
    └── tables/                      # CSV summaries & JSON metrics
```

---

## 6. How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Python Pipeline
```bash
python -m src.run_pipeline
```
This regenerates all tables in `outputs/tables/` and all plots in `outputs/figures/`.

### 3. Run the Jupyter Notebooks
Execute the notebooks in order (`01` through `04`) inside `notebooks/`, or run them headlessly:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

---

## 7. Limitations
- **No ground-truth labels:** Because the dataset is unlabeled, evaluation relies on unsupervised agreement (Jaccard, Cohen's kappa), score-distance correlation, and cluster silhouette metrics rather than supervised precision/recall.
- **Aggregated features only:** Each user is represented solely by 4 category averages without review counts, timestamps, or review text, so flagged anomalies cannot be classified as fraudulent without external metadata.
- **2D/3D projection loss:** 2D PCA captures `57.7%` of total variance (`81.7%` in 3D), so 2D scatter plots are visual aids rather than exact representations of 4D distances.
