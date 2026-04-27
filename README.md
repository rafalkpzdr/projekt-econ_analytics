# EconAnalytics 📊

Macroeconomic data analysis and machine learning pipeline built in Python.

## Features

- Synthetic macroeconomic dataset generation (GDP, inflation, unemployment, interest rates…)
- Descriptive statistics with rolling statistics and quarterly aggregations
- Correlation heatmap across all indicators
- GDP prediction using Ridge Regression and Gradient Boosting (with cross-validation)
- KMeans clustering of economic periods with PCA visualization and elbow/silhouette selection

## Tech Stack

- Python 3.11+
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn (Ridge, GBR, KMeans, PCA)

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Generate data and run all analyses:

```bash
python src/generate_data.py
python src/analysis.py
python src/regression_model.py
python src/clustering.py
```

Or run everything at once:

```bash
python run_all.py
```

Charts are saved in `plots/`.

## Output

| Script             | Output                            |
|--------------------|-----------------------------------|
| analysis.py        | macro_overview.png, correlation_heatmap.png, rolling_stats.png |
| regression_model.py| model_predictions.png             |
| clustering.py      | cluster_selection.png, clusters_pca.png |
