"""
META Platforms (META) ARIMA Price Forecasting Model
Phase 1 Project 3 - Principal Model Validation Analyst Portfolio
SR 11-7 Compliant Implementation

Author: Vance (Principal Model Validation Analyst)
Date: 2026-04-03
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm

# ─────────────────────────────────────────────
# 0. Setup
# ─────────────────────────────────────────────
OUTDIR = os.path.dirname(os.path.abspath(__file__))
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 10})

print("=" * 70)
print("META ARIMA PRICE FORECAST MODEL")
print("=" * 70)

# ─────────────────────────────────────────────
# 1. Data Download
# ─────────────────────────────────────────────
print("\n[1] Downloading META data from Yahoo Finance...")
import yfinance as yf

meta = yf.download("META", start="2012-05-18", end="2026-04-02", progress=False)
df = meta[['Close']].copy()
df.columns = ['Close']
df = df.dropna()
df.index = pd.to_datetime(df.index)

# Flatten any MultiIndex
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print(f"  Total observations: {len(df)}")
print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")
print(f"  Price range: ${df['Close'].min():.2f} – ${df['Close'].max():.2f}")
print(f"  Mean: ${df['Close'].mean():.2f}  |  Std: ${df['Close'].std():.2f}")

# ─────────────────────────────────────────────
# 2. Log Transform
# ─────────────────────────────────────────────
df['log_close'] = np.log(df['Close'])
df['log_return'] = df['log_close'].diff()

# Descriptive statistics
desc = df['Close'].describe()
print(f"\n  Descriptive Stats (Close):")
for k, v in desc.items():
    print(f"    {k}: {v:.4f}")

# ─────────────────────────────────────────────
# 3. Train/Test Split (last 60 trading days = test)
# ─────────────────────────────────────────────
TEST_SIZE = 60
train = df.iloc[:-TEST_SIZE].copy()
test = df.iloc[-TEST_SIZE:].copy()

print(f"\n[2] Train/Test Split:")
print(f"  Training: {train.index[0].date()} to {train.index[-1].date()} ({len(train)} obs)")
print(f"  Testing:  {test.index[0].date()} to {test.index[-1].date()} ({len(test)} obs)")

# ─────────────────────────────────────────────
# 4. Stationarity Tests
# ─────────────────────────────────────────────
print("\n[3] Stationarity Testing (ADF)...")

def run_adf(series, name):
    result = adfuller(series.dropna(), autolag='AIC')
    return {
        'series': name,
        'adf_statistic': round(float(result[0]), 6),
        'p_value': round(float(result[1]), 6),
        'used_lag': int(result[2]),
        'n_obs': int(result[3]),
        'critical_values': {k: round(v, 4) for k, v in result[4].items()},
        'is_stationary': bool(result[1] < 0.05)
    }

adf_level = run_adf(df['log_close'], 'log_close (levels)')
adf_diff  = run_adf(df['log_return'].dropna(), 'log_return (1st diff)')

print(f"  Log price level: ADF={adf_level['adf_statistic']:.4f}, p={adf_level['p_value']:.4f} → {'Stationary' if adf_level['is_stationary'] else 'Non-stationary'}")
print(f"  Log returns (d=1): ADF={adf_diff['adf_statistic']:.4f}, p={adf_diff['p_value']:.6f} → {'Stationary' if adf_diff['is_stationary'] else 'Non-stationary'}")

# ─────────────────────────────────────────────
# 5. Plot: Price History
# ─────────────────────────────────────────────
print("\n[4] Generating plots...")

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
ax1, ax2 = axes

ax1.plot(df.index, df['Close'], color='#1f77b4', linewidth=1.2, label='META Close Price')
ax1.axvline(pd.Timestamp('2022-01-01'), color='red', linestyle='--', alpha=0.7, label='2022 Drawdown')
ax1.axvline(pd.Timestamp('2020-03-01'), color='orange', linestyle='--', alpha=0.7, label='COVID Crash')
ax1.axvline(pd.Timestamp('2023-01-01'), color='green', linestyle='--', alpha=0.7, label='AI Surge Begin')
ax1.axvline(pd.Timestamp('2022-06-09'), color='purple', linestyle=':', alpha=0.7, label='FB→META Rename')
ax1.set_title('META Platforms (META/FB) Daily Closing Price — IPO to Present', fontsize=13, fontweight='bold')
ax1.set_ylabel('Price (USD)')
ax1.legend(loc='upper left', fontsize=8)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax1.xaxis.set_major_locator(mdates.YearLocator())
ax1.grid(True, alpha=0.3)

ax2.plot(df.index, df['log_return'], color='#ff7f0e', linewidth=0.8, alpha=0.8, label='Log Returns')
ax2.axhline(0, color='black', linewidth=0.8)
ax2.set_title('META Log Daily Returns (Stationarity Diagnostic)', fontsize=11)
ax2.set_ylabel('Log Return')
ax2.set_xlabel('Date')
ax2.legend(fontsize=8)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax2.xaxis.set_major_locator(mdates.YearLocator())
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'price_history.png'), bbox_inches='tight')
plt.close()
print("  ✓ price_history.png")

# ─────────────────────────────────────────────
# 6. Plot: ACF and PACF
# ─────────────────────────────────────────────
log_returns_train = train['log_return'].dropna()

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Log levels ACF/PACF
plot_acf(train['log_close'], lags=40, ax=axes[0,0], title='ACF — Log Price (Levels)')
plot_pacf(train['log_close'], lags=40, ax=axes[0,1], title='PACF — Log Price (Levels)', method='ywm')

# Log returns ACF/PACF
plot_acf(log_returns_train, lags=40, ax=axes[1,0], title='ACF — Log Returns (1st Difference)')
plot_pacf(log_returns_train, lags=40, ax=axes[1,1], title='PACF — Log Returns (1st Difference)', method='ywm')

for ax in axes.flatten():
    ax.grid(True, alpha=0.3)

plt.suptitle('META Log Price & Return ACF / PACF Diagnostics', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'acf_pacf.png'), bbox_inches='tight')
plt.close()
print("  ✓ acf_pacf.png")

# ─────────────────────────────────────────────
# 7. Plot: Train/Test Split
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(train.index, train['Close'], color='#1f77b4', linewidth=1.2, label=f'Training ({len(train)} obs)')
ax.plot(test.index, test['Close'], color='#d62728', linewidth=1.5, label=f'Test/Holdout ({len(test)} obs)')
ax.axvline(test.index[0], color='black', linestyle='--', linewidth=1.5, label='Split Point')
ax.set_title('META Price: Training vs. Holdout Test Period', fontsize=13, fontweight='bold')
ax.set_ylabel('Price (USD)')
ax.set_xlabel('Date')
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'train_test_split.png'), bbox_inches='tight')
plt.close()
print("  ✓ train_test_split.png")

# ─────────────────────────────────────────────
# 8. Auto ARIMA Model Selection
# ─────────────────────────────────────────────
print("\n[5] Running auto_arima (searching up to p=5, d=2, q=5)...")

auto_model = pm.auto_arima(
    train['log_close'],
    start_p=0, start_q=0,
    max_p=5, max_q=5, max_d=2,
    d=None,
    information_criterion='aic',
    stepwise=True,
    seasonal=False,
    trace=True,
    error_action='ignore',
    suppress_warnings=True
)

best_order = auto_model.order
print(f"\n  Best ARIMA order selected: {best_order}")
print(f"  AIC: {auto_model.aic():.4f}")
print(f"  BIC: {auto_model.bic():.4f}")

# ─────────────────────────────────────────────
# 9. Fit Models
# ─────────────────────────────────────────────
print("\n[6] Fitting models...")

# Best ARIMA
arima_model = ARIMA(train['log_close'], order=best_order)
arima_fit = arima_model.fit()
print(f"  ✓ ARIMA{best_order} fitted")

# Benchmark: ARIMA(1,1,1)
arima111_model = ARIMA(train['log_close'], order=(1,1,1))
arima111_fit = arima111_model.fit()
print(f"  ✓ ARIMA(1,1,1) fitted")

# ─────────────────────────────────────────────
# 10. Rolling 1-Step Forecasts on Test Set
# ─────────────────────────────────────────────
print("\n[7] Generating rolling 1-step forecasts on test set...")

def rolling_forecast(train_series, test_series, order):
    history = list(train_series)
    preds = []
    pred_lower = []
    pred_upper = []
    for i in range(len(test_series)):
        try:
            model = ARIMA(history, order=order)
            fit = model.fit()
            forecast = fit.get_forecast(steps=1)
            yhat = forecast.predicted_mean.iloc[0]
            ci = forecast.conf_int(alpha=0.05)
            lower = ci.iloc[0, 0]
            upper = ci.iloc[0, 1]
        except Exception:
            yhat = history[-1]
            lower = yhat - 0.1
            upper = yhat + 0.1
        preds.append(yhat)
        pred_lower.append(lower)
        pred_upper.append(upper)
        history.append(test_series.iloc[i])
    return np.array(preds), np.array(pred_lower), np.array(pred_upper)

# ARIMA best model rolling forecasts
arima_preds_log, arima_lower_log, arima_upper_log = rolling_forecast(
    train['log_close'], test['log_close'], best_order
)

# Back-transform
arima_preds = np.exp(arima_preds_log)
arima_lower = np.exp(arima_lower_log)
arima_upper = np.exp(arima_upper_log)
actual_test = test['Close'].values

# ARIMA(1,1,1) rolling forecasts
arima111_preds_log, _, _ = rolling_forecast(
    train['log_close'], test['log_close'], (1,1,1)
)
arima111_preds = np.exp(arima111_preds_log)

# Naive forecast (previous day's close)
naive_preds = np.concatenate([[train['Close'].iloc[-1]], actual_test[:-1]])

print(f"  ✓ Rolling forecasts complete for all 3 models")

# ─────────────────────────────────────────────
# 11. Compute Metrics
# ─────────────────────────────────────────────
def compute_metrics(actual, predicted, name="Model"):
    actual = np.array(actual)
    predicted = np.array(predicted)
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    # Directional accuracy
    actual_dir = np.diff(actual)
    pred_dir   = np.diff(predicted)
    dir_acc    = float(np.mean(np.sign(actual_dir) == np.sign(pred_dir)) * 100)
    return {
        'model': name,
        'MAE':  round(mae, 4),
        'RMSE': round(rmse, 4),
        'MAPE': round(mape, 4),
        'Directional_Accuracy_pct': round(dir_acc, 4)
    }

metrics_arima  = compute_metrics(actual_test, arima_preds,   f"ARIMA{best_order}")
metrics_111    = compute_metrics(actual_test, arima111_preds, "ARIMA(1,1,1)")
metrics_naive  = compute_metrics(actual_test, naive_preds,   "Naive (RW)")

print(f"\n  Performance Metrics (60-day holdout):")
print(f"  {'Model':<20} {'MAE':>8} {'RMSE':>8} {'MAPE':>8} {'DirAcc%':>9}")
print(f"  {'-'*57}")
for m in [metrics_arima, metrics_111, metrics_naive]:
    print(f"  {m['model']:<20} {m['MAE']:>8.2f} {m['RMSE']:>8.2f} {m['MAPE']:>8.2f} {m['Directional_Accuracy_pct']:>9.1f}")

# ─────────────────────────────────────────────
# 12. Residual Diagnostics
# ─────────────────────────────────────────────
print("\n[8] Residual diagnostics...")

residuals = arima_fit.resid
lb_result = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
jb_result = stats.jarque_bera(residuals)
jb_stat, jb_pval = float(jb_result[0]), float(jb_result[1])
jb_skew = float(stats.skew(residuals.dropna()))
jb_kurt = float(stats.kurtosis(residuals.dropna()))

print(f"  Ljung-Box test:")
for lag in [10, 20]:
    row = lb_result[lb_result.index == lag]
    if len(row) > 0:
        lb_stat = row['lb_stat'].values[0]
        lb_pval = row['lb_pvalue'].values[0]
        print(f"    Lag {lag}: statistic={lb_stat:.4f}, p={lb_pval:.4f} → {'No autocorrelation' if lb_pval > 0.05 else 'Autocorrelation detected'}")

print(f"  Jarque-Bera: statistic={jb_stat:.4f}, p={jb_pval:.4f} → {'Normal' if jb_pval > 0.05 else 'Non-normal'} residuals")
print(f"  Residual skewness: {jb_skew:.4f}, excess kurtosis: {jb_kurt:.4f}")

# ─────────────────────────────────────────────
# 13. Plot: Forecast vs Actual
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test.index, actual_test, color='black', linewidth=1.5, label='Actual Close', zorder=5)
ax.plot(test.index, arima_preds, color='#1f77b4', linewidth=1.5, linestyle='--', label=f'ARIMA{best_order} Forecast')
ax.fill_between(test.index, arima_lower, arima_upper, alpha=0.2, color='#1f77b4', label='95% CI')
ax.plot(test.index, arima111_preds, color='#ff7f0e', linewidth=1.2, linestyle=':', label='ARIMA(1,1,1) Benchmark')
ax.plot(test.index, naive_preds, color='gray', linewidth=1.0, linestyle='-.', label='Naive (RW) Forecast', alpha=0.7)

ax.set_title(f'META Price Forecast vs. Actual — 60-Day Holdout\nARIMA{best_order}: MAE=${metrics_arima["MAE"]:.2f}, MAPE={metrics_arima["MAPE"]:.2f}%, DirAcc={metrics_arima["Directional_Accuracy_pct"]:.1f}%',
             fontsize=12, fontweight='bold')
ax.set_ylabel('Price (USD)')
ax.set_xlabel('Date')
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
plt.xticks(rotation=45)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'forecast_vs_actual.png'), bbox_inches='tight')
plt.close()
print("  ✓ forecast_vs_actual.png")

# ─────────────────────────────────────────────
# 14. 30-Day Forward Forecast
# ─────────────────────────────────────────────
print("\n[9] Generating 30-day forward forecast...")

# Refit on full data
full_model = ARIMA(df['log_close'], order=best_order)
full_fit = full_model.fit()

forecast_30 = full_fit.get_forecast(steps=30)
forecast_mean_log = forecast_30.predicted_mean
forecast_ci_log   = forecast_30.conf_int(alpha=0.05)

# Back-transform
forecast_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=30, freq='B')
forecast_mean  = np.exp(forecast_mean_log.values)
forecast_lower = np.exp(forecast_ci_log.iloc[:, 0].values)
forecast_upper = np.exp(forecast_ci_log.iloc[:, 1].values)

print(f"  30-day forward forecast (last observed: ${df['Close'].iloc[-1]:.2f}):")
print(f"    Day 1:  ${forecast_mean[0]:.2f} [{forecast_lower[0]:.2f}, {forecast_upper[0]:.2f}]")
print(f"    Day 15: ${forecast_mean[14]:.2f} [{forecast_lower[14]:.2f}, {forecast_upper[14]:.2f}]")
print(f"    Day 30: ${forecast_mean[29]:.2f} [{forecast_lower[29]:.2f}, {forecast_upper[29]:.2f}]")

fig, ax = plt.subplots(figsize=(14, 6))
# Show last 90 days of history
history_window = df.iloc[-90:]
ax.plot(history_window.index, history_window['Close'], color='#1f77b4', linewidth=1.5, label='Historical Close')
ax.plot(forecast_dates, forecast_mean, color='#d62728', linewidth=2, linestyle='--', label='30-Day Forecast')
ax.fill_between(forecast_dates, forecast_lower, forecast_upper, alpha=0.25, color='#d62728', label='95% CI')
ax.axvline(df.index[-1], color='black', linestyle=':', linewidth=1.5, label='Forecast Origin')

ax.set_title(f'META 30-Day Forward Price Forecast\nARIMA{best_order} — Origin: {df.index[-1].date()}', fontsize=12, fontweight='bold')
ax.set_ylabel('Price (USD)')
ax.set_xlabel('Date')
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
plt.xticks(rotation=45)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, '30day_forecast.png'), bbox_inches='tight')
plt.close()
print("  ✓ 30day_forecast.png")

# ─────────────────────────────────────────────
# 15. Residual Diagnostics Plot
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel 1: Residuals over time
axes[0,0].plot(arima_fit.resid.index, arima_fit.resid, color='#1f77b4', linewidth=0.8)
axes[0,0].axhline(0, color='black', linewidth=0.8)
axes[0,0].set_title(f'Residuals Over Time — ARIMA{best_order}')
axes[0,0].set_ylabel('Residual')
axes[0,0].grid(True, alpha=0.3)

# Panel 2: ACF of residuals
plot_acf(arima_fit.resid.dropna(), lags=30, ax=axes[0,1], title='ACF of Residuals')
axes[0,1].grid(True, alpha=0.3)

# Panel 3: Residual distribution
axes[1,0].hist(arima_fit.resid, bins=50, color='#ff7f0e', edgecolor='white', alpha=0.8, density=True)
xr = np.linspace(arima_fit.resid.min(), arima_fit.resid.max(), 100)
axes[1,0].plot(xr, stats.norm.pdf(xr, arima_fit.resid.mean(), arima_fit.resid.std()),
              'b-', linewidth=2, label='Normal PDF')
axes[1,0].set_title('Residual Distribution')
axes[1,0].set_xlabel('Residual Value')
axes[1,0].set_ylabel('Density')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Panel 4: Q-Q plot
stats.probplot(arima_fit.resid.dropna(), dist="norm", plot=axes[1,1])
axes[1,1].set_title('Q-Q Plot (Normality Check)')
axes[1,1].grid(True, alpha=0.3)

plt.suptitle(f'ARIMA{best_order} Residual Diagnostics\nJarque-Bera: stat={jb_stat:.2f}, p={jb_pval:.4f}',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'residuals.png'), bbox_inches='tight')
plt.close()
print("  ✓ residuals.png")

# ─────────────────────────────────────────────
# 16. Stress Testing: Sub-period Analysis
# ─────────────────────────────────────────────
print("\n[10] Stress testing: sub-period analysis...")

def period_stats(label, start, end):
    subset = df.loc[start:end, 'Close']
    if len(subset) < 5:
        return None
    ret = subset.pct_change().dropna()
    return {
        'period': label,
        'start': str(subset.index[0].date()),
        'end': str(subset.index[-1].date()),
        'obs': len(subset),
        'start_price': round(float(subset.iloc[0]), 2),
        'end_price': round(float(subset.iloc[-1]), 2),
        'total_return_pct': round(float((subset.iloc[-1]/subset.iloc[0] - 1) * 100), 2),
        'daily_vol_pct': round(float(ret.std() * 100), 4),
        'max_drawdown_pct': round(float(((subset / subset.cummax()) - 1).min() * 100), 2)
    }

stress_periods = [
    period_stats("COVID Crash", "2020-02-01", "2020-04-30"),
    period_stats("COVID Recovery", "2020-05-01", "2021-09-30"),
    period_stats("2022 Drawdown", "2022-01-01", "2022-12-31"),
    period_stats("AI Surge 2023", "2023-01-01", "2023-12-31"),
    period_stats("2024 Bull Run", "2024-01-01", "2024-12-31"),
]
stress_periods = [p for p in stress_periods if p is not None]

print(f"  Sub-period analysis:")
for p in stress_periods:
    print(f"    {p['period']}: {p['start_price']} → {p['end_price']} ({p['total_return_pct']:+.1f}%), Vol={p['daily_vol_pct']:.2f}%/day, MaxDD={p['max_drawdown_pct']:.1f}%")

# ─────────────────────────────────────────────
# 17. Save Results JSON
# ─────────────────────────────────────────────
print("\n[11] Saving results.json...")

# Ljung-Box details
lb10_row = lb_result[lb_result.index == 10]
lb20_row = lb_result[lb_result.index == 20]

results = {
    'model_info': {
        'ticker': 'META',
        'formerly': 'FB (Facebook)',
        'ipo_date': '2012-05-18',
        'data_end': str(df.index[-1].date()),
        'total_observations': len(df),
        'train_observations': len(train),
        'test_observations': len(test),
        'log_transform': True,
        'arima_order_selected': list(best_order),
        'selection_method': 'auto_arima (AIC criterion)',
        'auto_arima_aic': round(auto_model.aic(), 4),
        'auto_arima_bic': round(auto_model.bic(), 4),
    },
    'descriptive_stats': {
        'mean_price': round(float(df['Close'].mean()), 4),
        'std_price': round(float(df['Close'].std()), 4),
        'min_price': round(float(df['Close'].min()), 4),
        'max_price': round(float(df['Close'].max()), 4),
        'ipo_price': round(float(df['Close'].iloc[0]), 4),
        'last_price': round(float(df['Close'].iloc[-1]), 4),
        'median_price': round(float(df['Close'].median()), 4),
        'skewness': round(float(df['Close'].skew()), 4),
        'kurtosis': round(float(df['Close'].kurtosis()), 4),
    },
    'stationarity_tests': {
        'levels': adf_level,
        'first_difference': adf_diff
    },
    'model_performance': {
        f'ARIMA{best_order}': metrics_arima,
        'ARIMA_1_1_1': metrics_111,
        'Naive_RandomWalk': metrics_naive
    },
    'residual_diagnostics': {
        'ljung_box_lag10': {
            'statistic': round(float(lb10_row['lb_stat'].values[0]), 4) if len(lb10_row) > 0 else None,
            'p_value': round(float(lb10_row['lb_pvalue'].values[0]), 4) if len(lb10_row) > 0 else None,
        },
        'ljung_box_lag20': {
            'statistic': round(float(lb20_row['lb_stat'].values[0]), 4) if len(lb20_row) > 0 else None,
            'p_value': round(float(lb20_row['lb_pvalue'].values[0]), 4) if len(lb20_row) > 0 else None,
        },
        'jarque_bera': {
            'statistic': round(float(jb_stat), 4),
            'p_value': round(float(jb_pval), 6),
            'skewness': round(float(jb_skew), 4),
            'excess_kurtosis': round(float(jb_kurt), 4),
        },
        'residual_mean': round(float(arima_fit.resid.mean()), 8),
        'residual_std': round(float(arima_fit.resid.std()), 6),
    },
    'forecast_30day': {
        'origin_date': str(df.index[-1].date()),
        'origin_price': round(float(df['Close'].iloc[-1]), 2),
        'day1': {
            'date': str(forecast_dates[0].date()),
            'forecast': round(float(forecast_mean[0]), 2),
            'lower_95': round(float(forecast_lower[0]), 2),
            'upper_95': round(float(forecast_upper[0]), 2),
        },
        'day15': {
            'date': str(forecast_dates[14].date()),
            'forecast': round(float(forecast_mean[14]), 2),
            'lower_95': round(float(forecast_lower[14]), 2),
            'upper_95': round(float(forecast_upper[14]), 2),
        },
        'day30': {
            'date': str(forecast_dates[29].date()),
            'forecast': round(float(forecast_mean[29]), 2),
            'lower_95': round(float(forecast_lower[29]), 2),
            'upper_95': round(float(forecast_upper[29]), 2),
        }
    },
    'stress_testing': stress_periods,
    'arima_fit_summary': {
        'aic': round(float(arima_fit.aic), 4),
        'bic': round(float(arima_fit.bic), 4),
        'hqic': round(float(arima_fit.hqic), 4),
        'log_likelihood': round(float(arima_fit.llf), 4),
        'params': {k: round(float(v), 6) for k, v in arima_fit.params.items()},
    }
}

with open(os.path.join(OUTDIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)

print("  ✓ results.json saved")

# ─────────────────────────────────────────────
# 18. Summary
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)
print(f"  ARIMA Order: {best_order}")
print(f"  AIC: {auto_model.aic():.2f}")
print(f"  Test MAE:  ${metrics_arima['MAE']:.2f}")
print(f"  Test RMSE: ${metrics_arima['RMSE']:.2f}")
print(f"  Test MAPE: {metrics_arima['MAPE']:.2f}%")
print(f"  Directional Accuracy: {metrics_arima['Directional_Accuracy_pct']:.1f}%")
print(f"  vs. Naive MAPE: {metrics_naive['MAPE']:.2f}%")
print(f"\n  30-day forecast: ${forecast_mean[0]:.2f} → ${forecast_mean[-1]:.2f}")
print("=" * 70)
print("\nAll outputs saved to:", OUTDIR)
