# =============================================================================
# STOCK MARKET PREDICTION USING MACHINE LEARNING
# =============================================================================

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, silhouette_score
)
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit

# =============================================================================
# COMMAND LINE
# =============================================================================
parser = argparse.ArgumentParser(description="Compare ML models on one S&P 500 stock.")
parser.add_argument('--data', default='all_stocks_5yr.csv', help='path to the dataset (default: %(default)s)')
parser.add_argument('--ticker', help='stock ticker, e.g. AAPL (asked for when left out)')
parser.add_argument('--output', default='stock_ml_dashboard.html', help='dashboard file to write (default: %(default)s)')
args = parser.parse_args()
if not Path(args.data).is_file():
    parser.error(f"dataset not found: {args.data} (see the README for the download link)")

np.random.seed(42)

print("=" * 90)
print(" " * 15 + "STOCK MARKET PREDICTION USING MACHINE LEARNING")
print("=" * 90)
print(f"\n Libraries loaded successfully")
print(f"Execution Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# =============================================================================
# DATA ACQUISITION
# =============================================================================
print(f"\nLoading dataset: {args.data}")
# The Kaggle version of this file calls the ticker column "Name"
df_raw = pd.read_csv(args.data).rename(columns={'Name': 'ticker'})

AVAILABLE_TICKERS = sorted(df_raw['ticker'].unique())
if args.ticker:
    user_ticker = args.ticker.upper().strip()
    if user_ticker not in AVAILABLE_TICKERS:
        parser.error(f"ticker '{user_ticker}' is not in the dataset")
else:
    print("\nAvailable tickers (first 100):")
    print(", ".join(AVAILABLE_TICKERS[:100]))
    print("\n(Example tickers: AAPL, MSFT, AMZN, GOOGL)")
    while True:
        user_ticker = input("\nEnter stock ticker (e.g. AAPL): ").upper().strip()
        if user_ticker in AVAILABLE_TICKERS:
            break
        print(f" '{user_ticker}' not found. Available tickers include: {', '.join(AVAILABLE_TICKERS[:20])}")
print(f"\n Selected ticker: {user_ticker}")

df = df_raw[df_raw['ticker'] == user_ticker].copy()
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
print(f" Dataset loaded: {len(df):,} records from {df['date'].min().date()} to {df['date'].max().date()}")

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================
def create_technical_indicators(df):
    print("\nCreating technical indicators and lag features...")
    df = df.copy()

    # ── Basic returns ──────────────────────────────────────────────────────
    df['daily_return']   = df['close'].pct_change()
    df['log_return']     = np.log(df['close'] / df['close'].shift(1))

    # ── Moving averages ────────────────────────────────────────────────────
    df['SMA_5']          = df['close'].rolling(5).mean()
    df['SMA_20']         = df['close'].rolling(20).mean()
    df['EMA_10']         = df['close'].ewm(span=10, adjust=False).mean()
    df['EMA_20']         = df['close'].ewm(span=20, adjust=False).mean()

    # ── Bollinger Bands (IMPROVEMENT: new feature) ─────────────────────────
    bb_mid               = df['close'].rolling(20).mean()
    bb_std               = df['close'].rolling(20).std()
    df['BB_upper']       = bb_mid + 2 * bb_std
    df['BB_lower']       = bb_mid - 2 * bb_std
    df['BB_width']       = (df['BB_upper'] - df['BB_lower']) / bb_mid
    df['BB_pct']         = (df['close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'] + 1e-10)

    # ── Volatility ─────────────────────────────────────────────────────────
    df['volatility_20']  = df['daily_return'].rolling(20).std()
    df['volatility_5']   = df['daily_return'].rolling(5).std()

    # ── ATR — Average True Range ───────────────
    high_low             = df['high'] - df['low']
    high_close           = (df['high'] - df['close'].shift(1)).abs()
    low_close            = (df['low']  - df['close'].shift(1)).abs()
    true_range           = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR_14']         = true_range.rolling(14).mean()

    # ── RSI ────────────────────────────────────────────────────────────────
    def calc_rsi(prices, period=14):
        delta = prices.diff()
        gain  = delta.where(delta > 0, 0).rolling(period).mean()
        loss  = -delta.where(delta < 0, 0).rolling(period).mean()
        rs    = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    df['RSI_14']         = calc_rsi(df['close'])

    # ── MACD  ───────────────────────────────────
    ema12                = df['close'].ewm(span=12, adjust=False).mean()
    ema26                = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD']           = ema12 - ema26
    df['MACD_signal']    = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist']      = df['MACD'] - df['MACD_signal']

    # ── Momentum ───────────────────────────────────────────────────────────
    df['momentum_5']     = df['close'].pct_change(periods=5)
    df['momentum_10']    = df['close'].pct_change(periods=10)
    df['momentum_20']    = df['close'].pct_change(periods=20)

    # ── Volume features ────────────────────────────────────────────────────
    df['volume_ma_10']   = df['volume'].rolling(10).mean()
    df['volume_ratio']   = df['volume'] / (df['volume_ma_10'] + 1e-10)
    df['OBV']            = (np.sign(df['daily_return']) * df['volume']).cumsum()

    # ── Lag features  ───────────
    for lag in [1, 2, 3, 5]:
        df[f'close_lag{lag}']  = df['close'].shift(lag)
        df[f'return_lag{lag}'] = df['daily_return'].shift(lag)
    df['volume_lag1']    = df['volume'].shift(1)

    # ── Target: predict NEXT-DAY RETURN  ──────────
    df['target_return']    = df['close'].pct_change().shift(-1)
    df['target_direction'] = (df['target_return'] > 0).astype(int)

    print(f" Created {len([c for c in df.columns if c not in ['date','open','high','low','close','volume','ticker']])} features")
    return df


df            = create_technical_indicators(df)
df_clean      = df.dropna().copy().reset_index(drop=True)
print(f" Clean dataset size: {len(df_clean):,} rows")

# =============================================================================
# FEATURE SELECTION
# =============================================================================
FEATURE_COLS = [
    'open', 'high', 'low', 'volume',
    'SMA_5', 'SMA_20', 'EMA_10', 'EMA_20',
    'BB_width', 'BB_pct',
    'volatility_20', 'volatility_5',
    'ATR_14',
    'RSI_14',
    'MACD', 'MACD_signal', 'MACD_hist',
    'momentum_5', 'momentum_10', 'momentum_20',
    'volume_ratio',
    'close_lag1', 'close_lag2', 'close_lag3', 'close_lag5',
    'return_lag1', 'return_lag2', 'return_lag3', 'return_lag5',
    'volume_lag1',
]

print(f"\n Using {len(FEATURE_COLS)} features")

# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================
X     = df_clean[FEATURE_COLS].values
y_reg = df_clean['target_return'].values
y_clf = df_clean['target_direction'].values

split      = int(0.8 * len(X))
X_train    = X[:split];   X_test    = X[split:]
y_train_r  = y_reg[:split]; y_test_r  = y_reg[split:]
y_train_c  = y_clf[:split]; y_test_c  = y_clf[split:]

# Scaling: only for LinearRegression
scaler     = MinMaxScaler()
X_train_s  = scaler.fit_transform(X_train)
X_test_s   = scaler.transform(X_test)

print(f"\n Train: {len(X_train):,} samples | Test: {len(X_test):,} samples")

# =============================================================================
# REGRESSION MODELS
# =============================================================================
print("\nTraining regression models...")

# ── Linear Regression  ────────────────
print("  Training Linear Regression (Ridge)...")
lr_reg       = Ridge(alpha=1.0)
lr_reg.fit(X_train_s, y_train_r)
y_pred_lr    = lr_reg.predict(X_test_s)
print("   Linear Regression done")

# ── Decision Tree Regressor ────────────────────────────────────────────────
print("  Training Decision Tree Regressor...")
dt_reg = DecisionTreeRegressor(
    max_depth=15,
    min_samples_leaf=5,
    min_samples_split=10,
    random_state=42
)
dt_reg.fit(X_train, y_train_r)
y_pred_dt_r  = dt_reg.predict(X_test)
print("   Decision Tree done")

# ── Random Forest Regressor ────────────────────────────────────────────────
print("  Training Random Forest Regressor (this may take ~30–60s)...")
rf_reg = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=3,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_reg.fit(X_train, y_train_r)
y_pred_rf_r  = rf_reg.predict(X_test)
print("   Random Forest done")

# ── Gradient Boosting Regressor  ──────────────────
print("  Training Gradient Boosting Regressor...")
gb_reg = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
gb_reg.fit(X_train, y_train_r)
y_pred_gb_r  = gb_reg.predict(X_test)
print("   Gradient Boosting done")

# =============================================================================
# CONVERT RETURNS -> PRICES
# =============================================================================
current_prices   = df_clean['close'].values[split:]
actual_prices    = current_prices * (1 + y_test_r)
pred_prices_lr   = current_prices * (1 + y_pred_lr)
pred_prices_dt   = current_prices * (1 + y_pred_dt_r)
pred_prices_rf   = current_prices * (1 + y_pred_rf_r)
pred_prices_gb   = current_prices * (1 + y_pred_gb_r)

# =============================================================================
# CLASSIFICATION MODELS
# =============================================================================
print("\nTraining classification models...")

# Decision Tree Classifier
dt_clf = DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=42)
dt_clf.fit(X_train, y_train_c)
y_pred_dt_c  = dt_clf.predict(X_test)

# Random Forest Classifier
rf_clf = RandomForestClassifier(
    n_estimators=100, max_features='sqrt', random_state=42, n_jobs=-1
)
rf_clf.fit(X_train, y_train_c)
y_pred_rf_c  = rf_clf.predict(X_test)
print("   Classification models done")

# =============================================================================
# CLUSTERING
# =============================================================================
print("\nRunning K-Means clustering...")

CLUSTER_CANDIDATES = [
    'AAPL','MSFT','GOOGL','AMZN','META','NVDA',
    'JPM','JNJ','WMT','V',
    'PG','XOM','BA','DIS','TSLA','NFLX'
]
CLUSTER_TICKERS = [t for t in CLUSTER_CANDIDATES if t in df_raw['ticker'].unique()]

# Always include the user's ticker
if user_ticker not in CLUSTER_TICKERS:
    CLUSTER_TICKERS.append(user_ticker)

stock_stats = []
for ticker in CLUSTER_TICKERS:
    t          = df_raw[df_raw['ticker'] == ticker].copy()
    t['dr']    = t['close'].pct_change()
    ann_ret    = t['dr'].mean() * 252
    ann_vol    = t['dr'].std()  * np.sqrt(252)
    if not np.isnan(ann_ret) and not np.isnan(ann_vol):
        stock_stats.append({'Ticker': ticker, 'Return': ann_ret, 'Volatility': ann_vol})

df_cluster   = pd.DataFrame(stock_stats)
X_clust      = StandardScaler().fit_transform(df_cluster[['Return','Volatility']])
n_k          = min(3, len(df_cluster) - 1)   # guard if too few tickers
kmeans       = KMeans(n_clusters=n_k, random_state=42, n_init=10)
kmeans.fit(X_clust)
labels       = kmeans.labels_
sil          = silhouette_score(X_clust, labels) if len(np.unique(labels)) > 1 else 0.0

pca          = PCA(n_components=2)
X_pca        = pca.fit_transform(X_clust)
print(f"   Clustered {len(df_cluster)} stocks into {n_k} groups (silhouette={sil:.3f})")

# =============================================================================
# METRICS
# =============================================================================
# Regression
lr_r2   = r2_score(y_test_r, y_pred_lr);    lr_mae  = mean_absolute_error(y_test_r, y_pred_lr);   lr_rmse  = np.sqrt(mean_squared_error(y_test_r, y_pred_lr))
dt_r2   = r2_score(y_test_r, y_pred_dt_r);  dt_mae  = mean_absolute_error(y_test_r, y_pred_dt_r); dt_rmse  = np.sqrt(mean_squared_error(y_test_r, y_pred_dt_r))
rf_r2   = r2_score(y_test_r, y_pred_rf_r);  rf_mae  = mean_absolute_error(y_test_r, y_pred_rf_r); rf_rmse  = np.sqrt(mean_squared_error(y_test_r, y_pred_rf_r))
gb_r2   = r2_score(y_test_r, y_pred_gb_r);  gb_mae  = mean_absolute_error(y_test_r, y_pred_gb_r); gb_rmse  = np.sqrt(mean_squared_error(y_test_r, y_pred_gb_r))

# Classification
dt_acc  = accuracy_score(y_test_c, y_pred_dt_c);  dt_prec = precision_score(y_test_c, y_pred_dt_c, zero_division=0)
dt_rec  = recall_score(y_test_c, y_pred_dt_c, zero_division=0);   dt_f1   = f1_score(y_test_c, y_pred_dt_c, zero_division=0)
rf_acc  = accuracy_score(y_test_c, y_pred_rf_c);  rf_prec = precision_score(y_test_c, y_pred_rf_c, zero_division=0)
rf_rec  = recall_score(y_test_c, y_pred_rf_c, zero_division=0);   rf_f1   = f1_score(y_test_c, y_pred_rf_c, zero_division=0)
cm_dt   = confusion_matrix(y_test_c, y_pred_dt_c).tolist()
cm_rf   = confusion_matrix(y_test_c, y_pred_rf_c).tolist()

# Baselines that ignore the features. A model is only useful if it beats them.
zero_pred     = np.zeros_like(y_test_r)                              # "the price will not change"
base_r2       = r2_score(y_test_r, zero_pred)
base_mae      = mean_absolute_error(y_test_r, zero_pred)
base_rmse     = np.sqrt(mean_squared_error(y_test_r, zero_pred))
majority      = int(y_train_c.mean() >= 0.5)                         # the more common direction in training
base_acc      = accuracy_score(y_test_c, np.full_like(y_test_c, majority))

# Feature importances (from RF regressor)
feat_importances = {
    f: round(float(v), 4)
    for f, v in zip(FEATURE_COLS, rf_reg.feature_importances_)
}

# =============================================================================
# SCATTER DATA — sequential 300 samples for visualization
# =============================================================================
n_vis   = min(300, len(actual_prices))
idx_s   = np.arange(n_vis)

def make_scatter(actual, predicted):
    return [{"x": round(float(actual[i]), 2), "y": round(float(predicted[i]), 2)} for i in idx_s]

scatter_lr  = make_scatter(actual_prices, pred_prices_lr)
scatter_dtr = make_scatter(actual_prices, pred_prices_dt)
scatter_rfr = make_scatter(actual_prices, pred_prices_rf)
scatter_gbr = make_scatter(actual_prices, pred_prices_gb)

# Cluster points
cluster_points = [
    {
        "ticker":  row['Ticker'],
        "x":       round(float(X_pca[i, 0]), 3),
        "y":       round(float(X_pca[i, 1]), 3),
        "cluster": int(labels[i]),
        "ret":     round(float(row['Return']     * 100), 2),
        "vol":     round(float(row['Volatility'] * 100), 2)
    }
    for i, (_, row) in enumerate(df_cluster.iterrows())
]

# =============================================================================
# CONSOLE SUMMARY
# =============================================================================
print("\n" + "=" * 90)
print("SUMMARY REPORT")
print("=" * 90)
print(f"\nREGRESSION RESULTS  (target = next-day return)")
print("-" * 60)
for name, r2, mae, rmse in [
    ("Linear Reg (Ridge)", lr_r2, lr_mae, lr_rmse),
    ("Decision Tree",      dt_r2, dt_mae, dt_rmse),
    ("Random Forest",      rf_r2, rf_mae, rf_rmse),
    ("Gradient Boosting",  gb_r2, gb_mae, gb_rmse),
    ("Baseline: no change", base_r2, base_mae, base_rmse),
]:
    print(f"  {name:<22}  R²={r2:+.4f}  MAE={mae:.6f}  RMSE={rmse:.6f}")

print(f"\nCLASSIFICATION RESULTS  (target = up/down day)")
print("-" * 60)
print(f"  Decision Tree   Acc={dt_acc:.4f}  Prec={dt_prec:.4f}  Rec={dt_rec:.4f}  F1={dt_f1:.4f}")
print(f"  Random Forest   Acc={rf_acc:.4f}  Prec={rf_prec:.4f}  Rec={rf_rec:.4f}  F1={rf_f1:.4f}")
print(f"  Baseline        Acc={base_acc:.4f}  (always predicts {'up' if majority else 'down'})")
print(f"\nCLUSTERING   Silhouette={sil:.4f}  Stocks={len(df_cluster)}")
print("=" * 90)

# =============================================================================
# BUILD INTERACTIVE HTML DASHBOARD
# =============================================================================
metrics_json     = json.dumps({
    "lr":  {"r2": float(lr_r2),  "mae": float(lr_mae),  "rmse": float(lr_rmse)},
    "dtr": {"r2": float(dt_r2),  "mae": float(dt_mae),  "rmse": float(dt_rmse)},
    "rfr": {"r2": float(rf_r2),  "mae": float(rf_mae),  "rmse": float(rf_rmse)},
    "gbr": {"r2": float(gb_r2),  "mae": float(gb_mae),  "rmse": float(gb_rmse)},
    "dtc": {"acc": float(dt_acc), "prec": float(dt_prec), "rec": float(dt_rec), "f1": float(dt_f1), "cm": cm_dt},
    "rfc": {"acc": float(rf_acc), "prec": float(rf_prec), "rec": float(rf_rec), "f1": float(rf_f1), "cm": cm_rf},
    "km":  {"silhouette": float(sil), "n_clusters": int(n_k)}
})
scatter_lr_json  = json.dumps(scatter_lr)
scatter_dtr_json = json.dumps(scatter_dtr)
scatter_rfr_json = json.dumps(scatter_rfr)
scatter_gbr_json = json.dumps(scatter_gbr)
cluster_json     = json.dumps(cluster_points)
feat_json        = json.dumps(feat_importances)
ts               = datetime.now().strftime('%Y-%m-%d %H:%M')

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Stock ML Dashboard — {user_ticker}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;500;700&display=swap');
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0;}}
  :root{{
    --bg:#0b0d11; --surface:#13161d; --surface2:#1a1e28;
    --border:rgba(255,255,255,0.07); --border2:rgba(255,255,255,0.13);
    --text:#e8eaf0; --muted:#6b7080;
    --blue:#5b7bff; --green:#34c78a; --amber:#e8a840;
    --coral:#e05b45; --pink:#c45fa0; --purple:#8b72e8;
    --teal:#2dd4bf;
    --grid:rgba(255,255,255,0.05); --tick:#4a5060;
    --r:10px; --rl:16px;
  }}
  html,body{{background:var(--bg);color:var(--text);font-family:'Syne',sans-serif;min-height:100vh;overflow-x:hidden;}}

  header{{padding:2rem 2rem 1.2rem;border-bottom:0.5px solid var(--border);display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;flex-wrap:wrap;}}
  header h1{{font-size:clamp(1.1rem,2.8vw,1.7rem);font-weight:700;letter-spacing:-0.02em;line-height:1.2;}}
  header h1 span{{color:var(--blue);}}
  header p{{font-size:0.75rem;color:var(--muted);font-family:'DM Mono',monospace;margin-top:5px;}}
  .badge{{font-family:'DM Mono',monospace;font-size:0.68rem;padding:4px 10px;border-radius:20px;background:rgba(91,123,255,0.12);color:var(--blue);border:0.5px solid rgba(91,123,255,0.3);white-space:nowrap;}}

  .tabs-wrap{{padding:1rem 2rem 0;border-bottom:0.5px solid var(--border);overflow-x:auto;}}
  .tabs{{display:flex;gap:4px;width:max-content;}}
  .tab{{display:flex;align-items:center;gap:7px;padding:9px 16px 11px;border:none;background:none;cursor:pointer;font-family:'Syne',sans-serif;font-size:0.8rem;font-weight:500;color:var(--muted);border-bottom:2px solid transparent;margin-bottom:-0.5px;transition:color 0.2s,border-color 0.2s;white-space:nowrap;}}
  .tab:hover{{color:var(--text);}}
  .tab.active{{color:var(--text);border-bottom-color:var(--tc,var(--blue));}}
  .dot{{width:7px;height:7px;border-radius:50%;background:var(--tc,var(--blue));flex-shrink:0;}}

  main{{padding:1.5rem 2rem 3rem;max-width:1200px;}}
  .section{{display:none;animation:fadeIn 0.22s ease;}}
  .section.active{{display:block;}}
  @keyframes fadeIn{{from{{opacity:0;transform:translateY(5px);}}to{{opacity:1;transform:translateY(0);}}}}

  .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-bottom:1.4rem;}}
  .metric{{background:var(--surface);border:0.5px solid var(--border);border-radius:var(--r);padding:13px 15px;}}
  .metric-label{{font-size:0.62rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--muted);margin-bottom:5px;font-family:'DM Mono',monospace;}}
  .metric-value{{font-size:1.55rem;font-weight:700;line-height:1;}}
  .metric-sub{{font-size:0.65rem;color:var(--muted);margin-top:3px;font-family:'DM Mono',monospace;}}

  .chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:1.4rem;}}
  @media(max-width:680px){{.chart-grid{{grid-template-columns:1fr;}}}}
  .chart-card{{background:var(--surface);border:0.5px solid var(--border);border-radius:var(--rl);padding:16px;}}
  .chart-card h3{{font-size:0.7rem;text-transform:uppercase;letter-spacing:0.07em;color:var(--muted);margin-bottom:12px;font-family:'DM Mono',monospace;}}
  .chart-wrap{{position:relative;width:100%;height:215px;}}

  .legend{{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:9px;}}
  .li{{display:flex;align-items:center;gap:5px;font-size:0.68rem;color:var(--muted);font-family:'DM Mono',monospace;}}
  .ls{{width:8px;height:8px;border-radius:2px;flex-shrink:0;}}

  .stitle{{font-size:1rem;font-weight:700;margin-bottom:1.1rem;padding-bottom:9px;border-bottom:0.5px solid var(--border);display:flex;align-items:center;gap:8px;}}
  .pill{{font-size:0.62rem;font-family:'DM Mono',monospace;padding:3px 8px;border-radius:20px;background:rgba(255,255,255,0.07);color:var(--muted);}}

  .verdict{{display:grid;grid-template-columns:1fr 1fr;gap:12px;}}
  @media(max-width:560px){{.verdict{{grid-template-columns:1fr;}}}}
  .vc{{border-radius:var(--r);padding:15px 17px;border:0.5px solid;}}
  .vg{{background:rgba(52,199,138,0.07);border-color:rgba(52,199,138,0.25);}}
  .vb{{background:rgba(224,91,69,0.07);border-color:rgba(224,91,69,0.25);}}
  .vt{{font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:9px;}}
  .vg .vt{{color:var(--green);}} .vb .vt{{color:var(--coral);}}
  .vl{{font-size:0.76rem;color:#9aa0b0;line-height:1.9;font-family:'DM Mono',monospace;}}

  ::-webkit-scrollbar{{width:4px;height:4px;}}
  ::-webkit-scrollbar-track{{background:transparent;}}
  ::-webkit-scrollbar-thumb{{background:var(--border2);border-radius:4px;}}
</style>
</head>
<body>

<header>
  <div>
    <h1><span>{user_ticker}</span> — Stock ML Explorer</h1>
    <p>7 models · 5-year dataset · {len(FEATURE_COLS)} features · Generated {ts}</p>
  </div>
  <span class="badge">Interactive Dashboard</span>
</header>

<div class="tabs-wrap">
  <div class="tabs" role="tablist">
    <button class="tab active" style="--tc:#5b7bff" onclick="show('lr')"  role="tab"><span class="dot"></span>Linear Reg</button>
    <button class="tab"        style="--tc:#e8a840" onclick="show('rfr')" role="tab"><span class="dot" style="background:#e8a840"></span>RF Regressor</button>
    <button class="tab"        style="--tc:#e05b45" onclick="show('dtr')" role="tab"><span class="dot" style="background:#e05b45"></span>DT Regressor</button>
    <button class="tab"        style="--tc:#2dd4bf" onclick="show('gbr')" role="tab"><span class="dot" style="background:#2dd4bf"></span>GB Regressor</button>
    <button class="tab"        style="--tc:#34c78a" onclick="show('rfc')" role="tab"><span class="dot" style="background:#34c78a"></span>RF Classifier</button>
    <button class="tab"        style="--tc:#c45fa0" onclick="show('dtc')" role="tab"><span class="dot" style="background:#c45fa0"></span>DT Classifier</button>
    <button class="tab"        style="--tc:#8b72e8" onclick="show('km')"  role="tab"><span class="dot" style="background:#8b72e8"></span>K-Means</button>
  </div>
</div>

<main>

<!-- ═══ LINEAR REGRESSION ═══ -->
<div class="section active" id="sec-lr">
  <div class="stitle">Linear Regression (Ridge) <span class="pill">Regression · Baseline</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">R² score</div><div class="metric-value" style="color:#5b7bff" id="lr-r2">—</div><div class="metric-sub">vs RF: <span id="lr-r2-vs">—</span></div></div>
    <div class="metric"><div class="metric-label">MAE</div><div class="metric-value" id="lr-mae">—</div><div class="metric-sub">mean abs error</div></div>
    <div class="metric"><div class="metric-label">RMSE</div><div class="metric-value" id="lr-rmse">—</div><div class="metric-sub">root mean sq err</div></div>
    <div class="metric"><div class="metric-label">Regularization</div><div class="metric-value" style="font-size:1rem">Ridge α=1</div><div class="metric-sub">fastest model</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Actual vs predicted price</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#5b7bff"></span>Predicted</span><span class="li"><span class="ls" style="background:#e05b45"></span>Ideal line</span></div>
      <div class="chart-wrap"><canvas id="lr-scatter"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>Residuals distribution</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#5b7bff"></span>Residuals</span></div>
      <div class="chart-wrap"><canvas id="lr-resid"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Fastest training of all models<br>· Ridge regularization reduces overfitting<br>· Interpretable coefficients<br>· Low memory footprint<br>· Good baseline for comparison</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Cannot capture non-linear patterns<br>· Sensitive to multicollinearity<br>· Lower R² than ensemble methods<br>· Assumes linear feature relationships<br>· Less expressive than tree models</div></div>
  </div>
</div>

<!-- ═══ RF REGRESSOR ═══ -->
<div class="section" id="sec-rfr">
  <div class="stitle">Random Forest Regressor <span class="pill">Regression · Ensemble</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">R² score</div><div class="metric-value" style="color:#e8a840" id="rfr-r2">—</div><div class="metric-sub">best regressor</div></div>
    <div class="metric"><div class="metric-label">MAE</div><div class="metric-value" id="rfr-mae">—</div><div class="metric-sub">mean abs error</div></div>
    <div class="metric"><div class="metric-label">RMSE</div><div class="metric-value" id="rfr-rmse">—</div><div class="metric-sub">root mean sq err</div></div>
    <div class="metric"><div class="metric-label">Estimators</div><div class="metric-value">300</div><div class="metric-sub">max_depth=20</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Actual vs predicted price</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#e8a840"></span>Predicted</span><span class="li"><span class="ls" style="background:#e05b45"></span>Ideal line</span></div>
      <div class="chart-wrap"><canvas id="rfr-scatter"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>Top feature importances</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#e8a840"></span>Importance score</span></div>
      <div class="chart-wrap"><canvas id="rfr-feat"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Typically highest R² of regressors<br>· Lowest MAE and RMSE<br>· Handles non-linear patterns well<br>· Built-in feature importance<br>· Robust to outliers via bagging</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Slowest training (300 trees)<br>· Black-box — low interpretability<br>· High memory usage<br>· Can overfit very deep trees<br>· Slow prediction vs linear</div></div>
  </div>
</div>

<!-- ═══ DT REGRESSOR ═══ -->
<div class="section" id="sec-dtr">
  <div class="stitle">Decision Tree Regressor <span class="pill">Regression · Single tree</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">R² score</div><div class="metric-value" style="color:#e05b45" id="dtr-r2">—</div><div class="metric-sub">mid-range</div></div>
    <div class="metric"><div class="metric-label">MAE</div><div class="metric-value" id="dtr-mae">—</div><div class="metric-sub">mean abs error</div></div>
    <div class="metric"><div class="metric-label">RMSE</div><div class="metric-value" id="dtr-rmse">—</div><div class="metric-sub">root mean sq err</div></div>
    <div class="metric"><div class="metric-label">Max depth</div><div class="metric-value">15</div><div class="metric-sub">min_leaf=5</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Actual vs predicted price</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#e05b45"></span>Predicted</span><span class="li"><span class="ls" style="background:#5b7bff"></span>Ideal line</span></div>
      <div class="chart-wrap"><canvas id="dtr-scatter"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>R² comparison — all regressors</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#e05b45"></span>DT</span><span class="li"><span class="ls" style="background:#e8a840"></span>RF</span><span class="li"><span class="ls" style="background:#5b7bff"></span>LR</span><span class="li"><span class="ls" style="background:#2dd4bf"></span>GB</span></div>
      <div class="chart-wrap"><canvas id="dtr-compare"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Fully interpretable tree structure<br>· Fast training (~2–3 s)<br>· Captures non-linear patterns<br>· Handles feature interactions natively<br>· No scaling required</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Lower R² than RF/GB<br>· Prone to overfitting<br>· Step-function predictions<br>· High variance on noisy data<br>· Less robust than ensembles</div></div>
  </div>
</div>

<!-- ═══ GB REGRESSOR ═══ -->
<div class="section" id="sec-gbr">
  <div class="stitle">Gradient Boosting Regressor <span class="pill">Regression · Boosted ensemble</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">R² score</div><div class="metric-value" style="color:#2dd4bf" id="gbr-r2">—</div><div class="metric-sub">boosted</div></div>
    <div class="metric"><div class="metric-label">MAE</div><div class="metric-value" id="gbr-mae">—</div><div class="metric-sub">mean abs error</div></div>
    <div class="metric"><div class="metric-label">RMSE</div><div class="metric-value" id="gbr-rmse">—</div><div class="metric-sub">root mean sq err</div></div>
    <div class="metric"><div class="metric-label">Config</div><div class="metric-value" style="font-size:0.9rem">200 / lr=0.05</div><div class="metric-sub">subsample=0.8</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Actual vs predicted price</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#2dd4bf"></span>Predicted</span><span class="li"><span class="ls" style="background:#e05b45"></span>Ideal line</span></div>
      <div class="chart-wrap"><canvas id="gbr-scatter"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>All regressor R² head-to-head</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#5b7bff"></span>LR</span><span class="li"><span class="ls" style="background:#e05b45"></span>DT</span><span class="li"><span class="ls" style="background:#e8a840"></span>RF</span><span class="li"><span class="ls" style="background:#2dd4bf"></span>GB</span></div>
      <div class="chart-wrap"><canvas id="gbr-compare"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Sequential error correction<br>· Often rivals RF with fewer trees<br>· Subsample reduces overfitting<br>· Works well on structured data<br>· Good bias-variance trade-off</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Sensitive to learning rate tuning<br>· Sequential — can't parallelise<br>· Slower than RF per-tree<br>· Risk of overfitting without tuning<br>· Less interpretable than single tree</div></div>
  </div>
</div>

<!-- ═══ RF CLASSIFIER ═══ -->
<div class="section" id="sec-rfc">
  <div class="stitle">Random Forest Classifier <span class="pill">Classification · Direction</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">Accuracy</div><div class="metric-value" style="color:#34c78a" id="rfc-acc">—</div><div class="metric-sub">best classifier</div></div>
    <div class="metric"><div class="metric-label">Precision</div><div class="metric-value" id="rfc-prec">—</div><div class="metric-sub">up-day calls</div></div>
    <div class="metric"><div class="metric-label">Recall</div><div class="metric-value" id="rfc-rec">—</div><div class="metric-sub">true positives</div></div>
    <div class="metric"><div class="metric-label">F1 score</div><div class="metric-value" id="rfc-f1">—</div><div class="metric-sub">balanced</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Confusion matrix</h3>
      <div class="chart-wrap"><canvas id="rfc-cm"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>Metrics vs random baseline</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#34c78a"></span>RF classifier</span><span class="li"><span class="ls" style="background:#e05b45"></span>Random (50%)</span></div>
      <div class="chart-wrap"><canvas id="rfc-bar"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Best classifier accuracy overall<br>· Non-linear decision boundaries<br>· Feature importance available<br>· More robust than single tree<br>· Better recall on up-days</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Only slightly above random chance<br>· Market direction is near-random<br>· Not suitable for live trading signals<br>· Slower than DT classifier<br>· Risk of regime overfitting</div></div>
  </div>
</div>

<!-- ═══ DT CLASSIFIER ═══ -->
<div class="section" id="sec-dtc">
  <div class="stitle">Decision Tree Classifier <span class="pill">Classification · Direction</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">Accuracy</div><div class="metric-value" style="color:#c45fa0" id="dtc-acc">—</div><div class="metric-sub">vs RF: <span id="dtc-acc-vs">—</span></div></div>
    <div class="metric"><div class="metric-label">Precision</div><div class="metric-value" id="dtc-prec">—</div><div class="metric-sub">up-day calls</div></div>
    <div class="metric"><div class="metric-label">Recall</div><div class="metric-value" id="dtc-rec">—</div><div class="metric-sub">true positives</div></div>
    <div class="metric"><div class="metric-label">F1 score</div><div class="metric-value" id="dtc-f1">—</div><div class="metric-sub">balanced</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Confusion matrix</h3>
      <div class="chart-wrap"><canvas id="dtc-cm"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>DT vs RF head-to-head</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#c45fa0"></span>DT</span><span class="li"><span class="ls" style="background:#34c78a"></span>RF</span><span class="li"><span class="ls" style="background:#e05b45"></span>Random</span></div>
      <div class="chart-wrap"><canvas id="dtc-compare"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Fastest classifier to train<br>· Fully interpretable decision rules<br>· No ensemble overhead<br>· Works without feature scaling<br>· Easy to visualise and debug</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· Lowest accuracy of classifiers<br>· Unstable — small data changes flip tree<br>· Worse recall than RF<br>· Overfits to training noise<br>· Barely beats random baseline</div></div>
  </div>
</div>

<!-- ═══ K-MEANS ═══ -->
<div class="section" id="sec-km">
  <div class="stitle">K-Means Clustering <span class="pill">Unsupervised · Risk profiles</span></div>
  <div class="metrics">
    <div class="metric"><div class="metric-label">Silhouette score</div><div class="metric-value" style="color:#8b72e8" id="km-sil">—</div><div class="metric-sub">cluster quality</div></div>
    <div class="metric"><div class="metric-label">Clusters</div><div class="metric-value" id="km-k">—</div><div class="metric-sub">risk profiles</div></div>
    <div class="metric"><div class="metric-label">Stocks</div><div class="metric-value" id="km-n">—</div><div class="metric-sub">tickers analysed</div></div>
    <div class="metric"><div class="metric-label">Method</div><div class="metric-value" style="font-size:1rem">PCA+2D</div><div class="metric-sub">return + vol</div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-card">
      <h3>Stock clusters — PCA space</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#8b72e8"></span>Cluster A</span><span class="li"><span class="ls" style="background:#34c78a"></span>Cluster B</span><span class="li"><span class="ls" style="background:#e8a840"></span>Cluster C</span></div>
      <div class="chart-wrap"><canvas id="km-pca"></canvas></div>
    </div>
    <div class="chart-card">
      <h3>Annualised return vs volatility</h3>
      <div class="legend"><span class="li"><span class="ls" style="background:#8b72e8"></span>Cluster A</span><span class="li"><span class="ls" style="background:#34c78a"></span>Cluster B</span><span class="li"><span class="ls" style="background:#e8a840"></span>Cluster C</span></div>
      <div class="chart-wrap"><canvas id="km-rv"></canvas></div>
    </div>
  </div>
  <div class="verdict">
    <div class="vc vg"><div class="vt">▲ Strengths</div><div class="vl">· Reveals natural risk-return groupings<br>· Actionable for portfolio construction<br>· No labels needed (unsupervised)<br>· Fast and scalable<br>· Highlights peer-group comparisons</div></div>
    <div class="vc vb"><div class="vt">▼ Weaknesses</div><div class="vl">· K must be chosen manually<br>· Assumes spherical clusters<br>· Sensitive to outlier stocks<br>· Only uses 2 features (return, vol)<br>· Cluster labels shift with more data</div></div>
  </div>
</div>

</main>

<script>
const M            = {metrics_json};
const SCATTER_LR   = {scatter_lr_json};
const SCATTER_DTR  = {scatter_dtr_json};
const SCATTER_RFR  = {scatter_rfr_json};
const SCATTER_GBR  = {scatter_gbr_json};
const CLUSTER_PTS  = {cluster_json};
const FEAT_IMP     = {feat_json};

// ── Populate metric cards ──
const pct = v => (v*100).toFixed(1)+'%';
const r2f = v => {{
  if(v < 0) return v.toFixed(3);
  return v.toFixed(4);
}};
const fmtErr = v => v < 0.001 ? v.toExponential(2) : v.toFixed(4);

document.getElementById('lr-r2').textContent    = r2f(M.lr.r2);
document.getElementById('lr-r2-vs').textContent = r2f(M.rfr.r2);
document.getElementById('lr-mae').textContent   = fmtErr(M.lr.mae);
document.getElementById('lr-rmse').textContent  = fmtErr(M.lr.rmse);
document.getElementById('rfr-r2').textContent   = r2f(M.rfr.r2);
document.getElementById('rfr-mae').textContent  = fmtErr(M.rfr.mae);
document.getElementById('rfr-rmse').textContent = fmtErr(M.rfr.rmse);
document.getElementById('dtr-r2').textContent   = r2f(M.dtr.r2);
document.getElementById('dtr-mae').textContent  = fmtErr(M.dtr.mae);
document.getElementById('dtr-rmse').textContent = fmtErr(M.dtr.rmse);
document.getElementById('gbr-r2').textContent   = r2f(M.gbr.r2);
document.getElementById('gbr-mae').textContent  = fmtErr(M.gbr.mae);
document.getElementById('gbr-rmse').textContent = fmtErr(M.gbr.rmse);
document.getElementById('rfc-acc').textContent  = pct(M.rfc.acc);
document.getElementById('rfc-prec').textContent = pct(M.rfc.prec);
document.getElementById('rfc-rec').textContent  = pct(M.rfc.rec);
document.getElementById('rfc-f1').textContent   = M.rfc.f1.toFixed(3);
document.getElementById('dtc-acc').textContent     = pct(M.dtc.acc);
document.getElementById('dtc-acc-vs').textContent  = pct(M.rfc.acc);
document.getElementById('dtc-prec').textContent    = pct(M.dtc.prec);
document.getElementById('dtc-rec').textContent     = pct(M.dtc.rec);
document.getElementById('dtc-f1').textContent      = M.dtc.f1.toFixed(3);
document.getElementById('km-sil').textContent   = M.km.silhouette.toFixed(3);
document.getElementById('km-k').textContent     = M.km.n_clusters;
document.getElementById('km-n').textContent     = CLUSTER_PTS.length;

const C  = {{blue:'#5b7bff',amber:'#e8a840',coral:'#e05b45',green:'#34c78a',pink:'#c45fa0',purple:'#8b72e8',teal:'#2dd4bf',grid:'rgba(255,255,255,0.05)',tick:'#4a5060'}};
const CL = ['#8b72e8','#34c78a','#e8a840'];

function bOpts(xl,yl){{
  return {{
    responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}},tooltip:{{bodyFont:{{size:11}},titleFont:{{size:11}}}}}},
    scales:{{
      x:{{title:{{display:!!xl,text:xl,font:{{size:10}},color:C.tick}},grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}},
      y:{{title:{{display:!!yl,text:yl,font:{{size:10}},color:C.tick}},grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}}
    }}
  }};
}}

const reg = {{}};
function mk(id,cfg){{
  const el=document.getElementById(id);
  if(!el)return;
  if(reg[id])reg[id].destroy();
  reg[id]=new Chart(el,cfg);
}}

function scatterCfg(pts,col){{
  const xs=pts.map(p=>p.x),ys=pts.map(p=>p.y);
  const mn=Math.min(...xs,...ys),mx=Math.max(...xs,...ys),pad=(mx-mn)*0.05;
  return {{
    type:'scatter',
    data:{{datasets:[
      {{label:'Pred',data:pts,backgroundColor:col+'44',borderColor:col,pointRadius:2.5,borderWidth:0.5}},
      {{label:'Ideal',data:[{{x:mn-pad,y:mn-pad}},{{x:mx+pad,y:mx+pad}}],type:'line',
        borderColor:C.coral,borderDash:[6,3],pointRadius:0,borderWidth:1.5}}
    ]}},
    options:{{
      ...bOpts('Actual price ($)','Predicted price ($)'),
      scales:{{
        x:{{min:mn-pad,max:mx+pad,grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}},
        y:{{min:mn-pad,max:mx+pad,grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}}
      }}
    }}
  }};
}}

function residCfg(pts,col){{
  const bins=Array(24).fill(0);
  const maxR=Math.max(...pts.map(p=>Math.abs(p.y-p.x)))||1;
  pts.forEach(p=>{{const r=p.y-p.x;const b=Math.min(23,Math.max(0,Math.round(r/(maxR/12))+12));bins[b]++;}});
  return {{
    type:'bar',
    data:{{labels:bins.map((_,i)=>i-12),datasets:[{{data:bins,backgroundColor:col+'88',borderColor:col,borderWidth:1}}]}},
    options:{{...bOpts('Residual bucket','Count')}}
  }};
}}

function cmCfg(id,cm,col){{
  const flat=[{{x:0,y:1,v:cm[0][0],lb:'TN'}},{{x:1,y:1,v:cm[0][1],lb:'FP'}},
              {{x:0,y:0,v:cm[1][0],lb:'FN'}},{{x:1,y:0,v:cm[1][1],lb:'TP'}}];
  const mx=Math.max(...flat.map(d=>d.v));
  mk(id,{{
    type:'scatter',
    data:{{datasets:[{{
      data:flat.map(d=>{{return{{x:d.x,y:d.y}}}}),
      backgroundColor:flat.map(d=>col+Math.round((d.v/mx)*180+55).toString(16).padStart(2,'0')),
      pointRadius:40,pointHoverRadius:40
    }}]}},
    options:{{
      responsive:true,maintainAspectRatio:false,
      plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>flat[ctx.dataIndex].lb+': '+flat[ctx.dataIndex].v}}}}}},
      scales:{{
        x:{{min:-0.5,max:1.5,ticks:{{callback:v=>v===0?'Pred ↓':v===1?'Pred ↑':'',color:C.tick,font:{{size:9}}}},grid:{{display:false}}}},
        y:{{min:-0.5,max:1.5,ticks:{{callback:v=>v===0?'Act ↓':v===1?'Act ↑':'',color:C.tick,font:{{size:9}}}},grid:{{display:false}}}}
      }}
    }}
  }});
}}

// Top-15 feature importances
function topFeats(n=15){{
  return Object.entries(FEAT_IMP).sort((a,b)=>b[1]-a[1]).slice(0,n);
}}

const inits = {{
  lr: ()=>{{
    mk('lr-scatter',scatterCfg(SCATTER_LR,C.blue));
    mk('lr-resid',residCfg(SCATTER_LR,C.blue));
  }},
  rfr: ()=>{{
    mk('rfr-scatter',scatterCfg(SCATTER_RFR,C.amber));
    const top=topFeats();
    const feats=top.map(e=>e[0]).reverse();
    const vals=top.map(e=>e[1]).reverse();
    mk('rfr-feat',{{
      type:'bar',
      data:{{labels:feats,datasets:[{{data:vals,backgroundColor:C.amber+'88',borderColor:C.amber,borderWidth:1}}]}},
      options:{{...bOpts('Importance',''),indexAxis:'y',
        scales:{{
          x:{{ticks:{{color:C.tick,font:{{size:9}},callback:v=>(v*100).toFixed(1)+'%'}},grid:{{color:C.grid}}}},
          y:{{ticks:{{color:C.tick,font:{{size:8}}}},grid:{{color:C.grid}}}}
        }}
      }}
    }});
  }},
  dtr: ()=>{{
    mk('dtr-scatter',scatterCfg(SCATTER_DTR,C.coral));
    const allR2=[M.lr.r2,M.dtr.r2,M.rfr.r2,M.gbr.r2];
    const minR2=Math.min(...allR2)-0.05, maxR2=Math.max(...allR2)+0.01;
    mk('dtr-compare',{{
      type:'bar',
      data:{{labels:['Linear (Ridge)','Decision Tree','Random Forest','Grad. Boosting'],
        datasets:[{{data:allR2,
          backgroundColor:[C.blue+'88',C.coral+'88',C.amber+'88',C.teal+'88'],
          borderColor:[C.blue,C.coral,C.amber,C.teal],borderWidth:1}}]}},
      options:{{...bOpts('','R² score'),
        scales:{{
          x:{{ticks:{{color:C.tick,font:{{size:9}}}},grid:{{color:C.grid}}}},
          y:{{min:minR2,max:maxR2 > 1?1:maxR2,
              ticks:{{color:C.tick,font:{{size:9}},callback:v=>v.toFixed(3)}},grid:{{color:C.grid}}}}
        }}
      }}
    }});
  }},
  gbr: ()=>{{
    mk('gbr-scatter',scatterCfg(SCATTER_GBR,C.teal));
    const allR2=[M.lr.r2,M.dtr.r2,M.rfr.r2,M.gbr.r2];
    const minR2=Math.min(...allR2)-0.05;
    mk('gbr-compare',{{
      type:'bar',
      data:{{labels:['Linear (Ridge)','Decision Tree','Random Forest','Grad. Boosting'],
        datasets:[{{data:allR2,
          backgroundColor:[C.blue+'88',C.coral+'88',C.amber+'88',C.teal+'88'],
          borderColor:[C.blue,C.coral,C.amber,C.teal],borderWidth:1}}]}},
      options:{{...bOpts('','R² score'),
        scales:{{
          x:{{ticks:{{color:C.tick,font:{{size:9}}}},grid:{{color:C.grid}}}},
          y:{{min:minR2,ticks:{{color:C.tick,font:{{size:9}},callback:v=>v.toFixed(3)}},grid:{{color:C.grid}}}}
        }}
      }}
    }});
  }},
  rfc: ()=>{{
    cmCfg('rfc-cm',M.rfc.cm,C.green);
    mk('rfc-bar',{{
      type:'bar',
      data:{{labels:['Accuracy','Precision','Recall','F1'],
        datasets:[
          {{label:'RF',data:[M.rfc.acc*100,M.rfc.prec*100,M.rfc.rec*100,M.rfc.f1*100],backgroundColor:C.green+'88',borderColor:C.green,borderWidth:1}},
          {{label:'Baseline',data:[50,50,50,50],backgroundColor:C.coral+'33',borderColor:C.coral,borderWidth:1}}
        ]}},
      options:{{...bOpts('','Score (%)'),plugins:{{legend:{{display:false}}}},
        scales:{{
          x:{{ticks:{{color:C.tick,font:{{size:9}}}},grid:{{color:C.grid}}}},
          y:{{min:46,max:58,ticks:{{color:C.tick,font:{{size:9}},callback:v=>v.toFixed(1)+'%'}},grid:{{color:C.grid}}}}
        }}
      }}
    }});
  }},
  dtc: ()=>{{
    cmCfg('dtc-cm',M.dtc.cm,C.pink);
    mk('dtc-compare',{{
      type:'bar',
      data:{{labels:['Accuracy','Precision','Recall'],
        datasets:[
          {{label:'DT', data:[M.dtc.acc*100,M.dtc.prec*100,M.dtc.rec*100],backgroundColor:C.pink+'88',borderColor:C.pink,borderWidth:1}},
          {{label:'RF', data:[M.rfc.acc*100,M.rfc.prec*100,M.rfc.rec*100],backgroundColor:C.green+'88',borderColor:C.green,borderWidth:1}},
          {{label:'Rnd',data:[50,50,50],backgroundColor:C.coral+'33',borderColor:C.coral,borderWidth:1}}
        ]}},
      options:{{...bOpts('','Score (%)'),plugins:{{legend:{{display:false}}}},
        scales:{{
          x:{{ticks:{{color:C.tick,font:{{size:9}}}},grid:{{color:C.grid}}}},
          y:{{min:46,max:58,ticks:{{color:C.tick,font:{{size:9}},callback:v=>v.toFixed(1)+'%'}},grid:{{color:C.grid}}}}
        }}
      }}
    }});
  }},
  km: ()=>{{
    mk('km-pca',{{
      type:'scatter',
      data:{{datasets:CLUSTER_PTS.map(p=>{{return{{
        label:p.ticker,
        data:[{{x:p.x,y:p.y}}],
        backgroundColor:CL[p.cluster]+'88',
        borderColor:CL[p.cluster],
        pointRadius:12,borderWidth:1.5
      }}}})}},
      options:{{
        responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.dataset.label}}}}}},
        scales:{{
          x:{{title:{{display:true,text:'PCA component 1',font:{{size:10}},color:C.tick}},grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}},
          y:{{title:{{display:true,text:'PCA component 2',font:{{size:10}},color:C.tick}},grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}}
        }}
      }}
    }});
    mk('km-rv',{{
      type:'bubble',
      data:{{datasets:CLUSTER_PTS.map(p=>{{return{{
        label:p.ticker,
        data:[{{x:p.vol,y:p.ret,r:9}}],
        backgroundColor:CL[p.cluster]+'88',
        borderColor:CL[p.cluster],borderWidth:1.5
      }}}})}},
      options:{{
        responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:ctx=>ctx.dataset.label+' | Vol:'+ctx.raw.x.toFixed(1)+'%  Ret:'+ctx.raw.y.toFixed(1)+'%'}}}}}},
        scales:{{
          x:{{title:{{display:true,text:'Annualised volatility (%)',font:{{size:10}},color:C.tick}},min:0,max:55,grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}},
          y:{{title:{{display:true,text:'Annualised return (%)',font:{{size:10}},color:C.tick}},grid:{{color:C.grid}},ticks:{{color:C.tick,font:{{size:9}}}}}}
        }}
      }}
    }});
  }}
}};

const done={{}};
function show(key){{
  document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  document.getElementById('sec-'+key).classList.add('active');
  ['lr','rfr','dtr','gbr','rfc','dtc','km'].forEach((k,i)=>{{
    if(k===key) document.querySelectorAll('.tab')[i].classList.add('active');
  }});
  if(!done[key]){{done[key]=true;setTimeout(()=>inits[key](),60);}}
}}

inits['lr'](); done['lr']=true;
</script>
</body>
</html>"""

# =============================================================================
# SAVE & DISPLAY
# =============================================================================
output_path = args.output

with open(output_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"\n{'='*90}")
print(f" Dashboard saved → {output_path}")
print(f"{'='*90}")

# In a notebook, also show the dashboard inline
try:
    get_ipython()
except NameError:
    pass
else:
    from IPython.display import HTML, display
    display(HTML(html_content))
