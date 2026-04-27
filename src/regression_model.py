import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = Path(__file__).parent.parent / 'data' / 'macro_indicators.csv'
PLOTS_DIR = Path(__file__).parent.parent / 'plots'


def load_features(df: pd.DataFrame):
    df = df.copy()
    df['inflation_lag1'] = df['inflation_pct'].shift(1)
    df['unemployment_lag1'] = df['unemployment_pct'].shift(1)
    df['gdp_lag1'] = df['gdp_index'].shift(1)
    df.dropna(inplace=True)

    features = ['inflation_pct', 'unemployment_pct', 'interest_rate_pct',
                'consumer_confidence', 'exports_bln', 'inflation_lag1',
                'unemployment_lag1', 'gdp_lag1']
    target = 'gdp_index'

    return df[features], df[target]


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    print(f"\n{name}")
    print(f"  RMSE:     {rmse:.4f}")
    print(f"  R²:       {r2:.4f}")
    print(f"  CV R²:    {cv.mean():.4f} ± {cv.std():.4f}")
    return y_pred


def plot_predictions(y_test, predictions: dict):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y_test.values, label='Actual', color='black', linewidth=1.5)
    colors = ['steelblue', 'tomato']
    for (name, y_pred), color in zip(predictions.items(), colors):
        ax.plot(y_pred, label=name, linestyle='--', alpha=0.8, color=color)
    ax.set_title('GDP Index – Actual vs Predicted')
    ax.set_xlabel('Test Sample')
    ax.set_ylabel('GDP Index')
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / 'model_predictions.png', dpi=150)
    plt.close()
    print("Saved: plots/model_predictions.png")


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=['date']).set_index('date')
    X, y = load_features(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print("=== Model Evaluation ===")

    ridge_pred = evaluate_model(
        'Ridge Regression',
        Ridge(alpha=1.0),
        X_train_sc, X_test_sc, y_train, y_test,
    )

    gbr_pred = evaluate_model(
        'Gradient Boosting Regressor',
        GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
        X_train, X_test, y_train, y_test,
    )

    plot_predictions(y_test, {'Ridge': ridge_pred, 'GBR': gbr_pred})
    print("\nDone.")


if __name__ == '__main__':
    main()
