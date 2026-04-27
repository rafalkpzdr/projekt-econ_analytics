import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

DATA_PATH = Path(__file__).parent.parent / 'data' / 'macro_indicators.csv'
PLOTS_DIR = Path(__file__).parent.parent / 'plots'

sns.set_theme(style='whitegrid')


def find_optimal_k(X_sc: np.ndarray, k_range=range(2, 9)):
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_sc)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_sc, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(k_range, inertias, marker='o', color='steelblue')
    ax1.set_title('Elbow Method')
    ax1.set_xlabel('k')
    ax1.set_ylabel('Inertia')

    ax2.plot(k_range, silhouettes, marker='o', color='tomato')
    ax2.set_title('Silhouette Score')
    ax2.set_xlabel('k')
    ax2.set_ylabel('Score')

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / 'cluster_selection.png', dpi=150)
    plt.close()
    print("Saved: plots/cluster_selection.png")

    best_k = list(k_range)[np.argmax(silhouettes)]
    print(f"Optimal k = {best_k} (silhouette = {max(silhouettes):.3f})")
    return best_k


def plot_clusters(X_sc, labels, df):
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(X_sc)

    fig, ax = plt.subplots(figsize=(9, 6))
    palette = sns.color_palette('Set2', n_colors=len(np.unique(labels)))
    for i, label in enumerate(np.unique(labels)):
        mask = labels == label
        ax.scatter(components[mask, 0], components[mask, 1],
                   label=f'Cluster {label}', color=palette[i], alpha=0.7, s=30)

    ax.set_title(f'Economic Periods Clustering (PCA projection)\n'
                 f'Explained variance: {sum(pca.explained_variance_ratio_):.1%}')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / 'clusters_pca.png', dpi=150)
    plt.close()
    print("Saved: plots/clusters_pca.png")


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=['date']).set_index('date')
    features = ['gdp_index', 'inflation_pct', 'unemployment_pct',
                'interest_rate_pct', 'consumer_confidence', 'exports_bln']

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(df[features])

    best_k = find_optimal_k(X_sc)

    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = km.fit_predict(X_sc)
    df['cluster'] = labels

    print("\n=== Cluster Centroids (original scale) ===")
    print(df.groupby('cluster')[features].mean().round(2).to_string())

    plot_clusters(X_sc, labels, df)
    print("\nDone.")


if __name__ == '__main__':
    main()
