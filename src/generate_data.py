import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

n = 500
months = pd.date_range('2020-01-01', periods=n, freq='D')

gdp_growth = np.cumsum(np.random.normal(0.02, 0.3, n)) + 100
inflation = np.clip(np.cumsum(np.random.normal(0.005, 0.1, n)) + 2.5, 0, 15)
unemployment = np.clip(5 + np.cumsum(np.random.normal(0, 0.05, n)), 2, 15)
interest_rate = np.clip(1.5 + np.cumsum(np.random.normal(0, 0.02, n)), 0, 10)
consumer_confidence = 50 + np.random.normal(0, 10, n).cumsum() * 0.1
exports = np.abs(200 + gdp_growth * 0.8 + np.random.normal(0, 10, n))

df = pd.DataFrame({
    'date': months,
    'gdp_index': gdp_growth.round(2),
    'inflation_pct': inflation.round(2),
    'unemployment_pct': unemployment.round(2),
    'interest_rate_pct': interest_rate.round(2),
    'consumer_confidence': consumer_confidence.round(2),
    'exports_bln': exports.round(2),
})

df.to_csv(Path(__file__).parent.parent / 'data' / 'macro_indicators.csv', index=False)
print(f"Generated {len(df)} rows → data/macro_indicators.csv")
