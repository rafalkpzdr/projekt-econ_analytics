import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / 'data' / 'macro_indicators.csv'
PLOTS_DIR = Path(__file__).parent.parent / 'plots'
PLOTS_DIR.mkdir(exist_ok=True)

sns.set_theme(style='whitegrid', palette='muted')


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=['date'])
    df.set_index('date', inplace=True)
    return df


def plot_macro_overview(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('Macroeconomic Indicators Overview', fontsize=15, fontweight='bold')

    axes[0, 0].plot(df.index, df['gdp_index'], color='steelblue')
    axes[0, 0].set_title('GDP Index')
    axes[0, 0].set_ylabel('Index')

    axes[0, 1].plot(df.index, df['inflation_pct'], color='tomato')
    axes[0, 1].set_title('Inflation (%)')
    axes[0, 1].set_ylabel('%')
    axes[0, 1].axhline(2, color='gray', linestyle='--', alpha=0.6, label='Target 2%')
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(df.index, df['unemployment_pct'], color='goldenrod')
    axes[1, 0].set_title('Unemployment (%)')
    axes[1, 0].set_ylabel('%')

    axes[1, 1].plot(df.index, df['interest_rate_pct'], color='mediumseagreen')
    axes[1, 1].set_title('Interest Rate (%)')
    axes[1, 1].set_ylabel('%')

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / 'macro_overview.png', dpi=150)
    plt.close()
    print("Saved: plots/macro_overview.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=0.5, ax=ax)
    ax.set_title('Correlation Matrix – Macro Indicators', fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / 'correlation_heatmap.png', dpi=150)
    plt.close()
    print("Saved: plots/correlation_heatmap.png")


def plot_rolling_statistics(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    window = 30
    rolling_mean = df['gdp_index'].rolling(window).mean()
    rolling_std = df['gdp_index'].rolling(window).std()

    ax.plot(df.index, df['gdp_index'], alpha=0.4, label='GDP Index', color='steelblue')
    ax.plot(df.index, rolling_mean, label=f'{window}-day MA', color='navy')
    ax.fill_between(df.index,
                    rolling_mean - rolling_std,
                    rolling_mean + rolling_std,
                    alpha=0.2, color='steelblue', label='±1 std')
    ax.set_title('GDP Index with Rolling Statistics')
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / 'rolling_stats.png', dpi=150)
    plt.close()
    print("Saved: plots/rolling_stats.png")


def descriptive_stats(df: pd.DataFrame):
    print("\n=== Descriptive Statistics ===")
    print(df.describe().round(2).to_string())

    print("\n=== Quarterly Averages ===")
    quarterly = df.resample('Q').mean().round(2)
    print(quarterly.tail(8).to_string())


def main():
    df = load_data()
    print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

    descriptive_stats(df)
    plot_macro_overview(df)
    plot_correlation_heatmap(df)
    plot_rolling_statistics(df)
    print("\nAll analyses complete.")


if __name__ == '__main__':
    main()
