"""
Unified crypto direction predictor (BTC/USDT by default).

Lineage
-------
- model15: multi-model comparison (LogisticRegression / RandomForest / XGBoost)
           with RandomizedSearchCV + TimeSeriesSplit and a colored CLI forecast.
- model17: automatic overfitting detection that shrinks the search space and
           retrains (up to 3 attempts) when the winner memorizes the train set.

This file supersedes the numbered scripts and fixes the methodology problems
they all shared:

1. No SMOTE. Up/down on a 4h candle is ~50/50; SMOTE invents synthetic rows by
   interpolating temporal neighbors, which leaks structure. Class skew is
   handled honestly with `class_weight`/`scale_pos_weight`.
2. No scaling leakage. Scaling lives inside an sklearn Pipeline so the scaler
   is fitted on the training fold only (true for every CV split too).
3. No look-ahead in the multi-timeframe merge. Higher-timeframe features are
   aligned with `merge_asof` using each candle's *close* time, so a 4h row only
   ever sees higher-TF candles that had already closed at decision time.
4. Stationary features. Absolute price levels are replaced with returns and
   price/indicator ratios so the model generalizes outside the training range.
5. A naive persistence baseline is reported so the models' edge over a coin
   flip is visible.
6. Chronological hold-out (`shuffle=False`) plus `TimeSeriesSplit` CV — no
   future rows in training.

CLI:  py predict.py [SYMBOL]
"""
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, f1_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from ta.volatility import average_true_range
from sklearn.linear_model import LogisticRegression
from ta.momentum import rsi, stoch, stoch_signal
from sklearn.preprocessing import StandardScaler
from data import client
from sklearn.pipeline import Pipeline
from ta.trend import sma_indicator, macd
from xgboost import XGBClassifier
from colorama import Fore, Style
from datetime import datetime
import pandas as pd
import numpy as np
import warnings
import sys
import os

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_TOKEN = "BTCUSDT"
TEST_FRACTION = 0.2

# ~3 years of history. An empirical walk-forward study (experiments/explore.py)
# showed test ROC-AUC rising consistently from ~0.527 (1yr) to ~0.540 (3yr)
# while macro/regime features and a longer horizon did not help — so more
# data is the one lever that genuinely improves this model. Override with the
# HIST_DAYS env var (smaller = much faster, since short timeframes paginate).
HIST_DAYS = int(os.getenv("HIST_DAYS", "1095"))
BARS = {
    '4h': HIST_DAYS * 6,
    '1h': HIST_DAYS * 24,
    '2h': HIST_DAYS * 12,
    '12h': HIST_DAYS * 2,
    '1d': HIST_DAYS,
}

# Higher timeframes merged onto the 4h base, with their candle length.
TF_DELTAS = {
    '1h': pd.Timedelta(hours=1),
    '2h': pd.Timedelta(hours=2),
    '12h': pd.Timedelta(hours=12),
    '1d': pd.Timedelta(days=1),
}
BASE_DELTA = pd.Timedelta(hours=4)

FEATURES = [
    # 4h, all stationary (returns / ratios / bounded oscillators)
    'rsi', 'rsi_change', 'stoch', 'stoch_signal',
    'macd_norm', 'macd_change', 'atr_pct',
    'ret_1', 'ret_2', 'mom_20', 'vol_20',
    'close_to_daily_sma', 'daily_volatility',
    'close_to_ewma_12', 'close_to_ewma_26', 'ewma_diff_norm',
    # higher-timeframe context
    'close_to_sma10_1h', 'rsi_1h', 'atr_pct_1h',
    'close_to_sma10_2h', 'rsi_2h', 'atr_pct_2h',
    'close_to_sma10_12h', 'rsi_12h', 'atr_pct_12h',
    'close_to_sma10_1d', 'rsi_1d', 'atr_pct_1d',
]


# --------------------------------------------------------------------------- #
# Data + features
# --------------------------------------------------------------------------- #

def _fetch(token, interval, n):
    """Paginated klines fetch (Binance caps a single request at 1500)."""
    rows, end = [], None
    while len(rows) < n:
        kw = {'symbol': token, 'interval': interval, 'limit': 1500}
        if end is not None:
            kw['endTime'] = end
        batch = client.klines(**kw)
        if not batch:
            break
        rows = batch + rows
        end = int(batch[0][0]) - 1
        if len(batch) < 1500:
            break
    rows = rows[-n:]
    df = pd.DataFrame(rows).iloc[:, :5]
    df.columns = ['time', 'open', 'high', 'low', 'close']
    df['time'] = pd.to_datetime(df['time'].astype('int64'), unit='ms')
    for col in ('open', 'high', 'low', 'close'):
        df[col] = df[col].astype(float)
    return df.drop_duplicates('time').sort_values('time').reset_index(drop=True)


def _higher_tf_features(token, interval):
    """Compute a timeframe's indicators on its own series, keyed by the time
    the candle's information becomes known (its close = open + length)."""
    df = _fetch(token, interval, BARS[interval])
    out = pd.DataFrame()
    out['avail_time'] = df['time'] + TF_DELTAS[interval]
    out[f'close_to_sma10_{interval}'] = df['close'] / sma_indicator(df['close'], 10) - 1
    out[f'rsi_{interval}'] = rsi(df['close'], 14)
    out[f'atr_pct_{interval}'] = (
        average_true_range(df['high'], df['low'], df['close'], 14) / df['close'])
    return out.dropna().sort_values('avail_time').reset_index(drop=True)


def load_and_engineer(token):
    base = _fetch(token, '4h', BARS['4h'])

    c = base['close']
    base['rsi'] = rsi(c, 14)
    base['rsi_change'] = base['rsi'].diff()
    base['stoch'] = stoch(base['high'], base['low'], c, window=14, smooth_window=3)
    base['stoch_signal'] = stoch_signal(base['high'], base['low'], c, window=14, smooth_window=3)

    macd_line = macd(c)
    base['macd_norm'] = macd_line / c
    base['macd_change'] = macd_line.diff() / c
    base['atr_pct'] = average_true_range(base['high'], base['low'], c, 14) / c

    base['ret_1'] = c.pct_change(1)
    base['ret_2'] = c.pct_change(2)
    base['mom_20'] = c.pct_change(20)
    base['vol_20'] = c.pct_change().rolling(20).std()

    daily_sma = c.rolling(6).mean()                     # 6 x 4h = 1 day
    base['close_to_daily_sma'] = c / daily_sma - 1
    base['daily_volatility'] = c.pct_change().rolling(6).std()

    ewma_12 = c.ewm(span=12, adjust=False).mean()
    ewma_26 = c.ewm(span=26, adjust=False).mean()
    base['close_to_ewma_12'] = c / ewma_12 - 1
    base['close_to_ewma_26'] = c / ewma_26 - 1
    base['ewma_diff_norm'] = (ewma_12 - ewma_26) / c

    # Higher timeframes: only candles already closed at this 4h decision point
    # (decision is taken at the close of the current 4h candle).
    base = base.sort_values('time').reset_index(drop=True)
    base['decision_time'] = base['time'] + BASE_DELTA
    for interval in TF_DELTAS:
        htf = _higher_tf_features(token, interval)
        base = pd.merge_asof(base, htf, left_on='decision_time',
                             right_on='avail_time', direction='backward')
        base = base.drop(columns=['avail_time'])
    base = base.drop(columns=['decision_time'])

    # Target: does the next 4h candle close higher?
    base['target'] = (base['close'].shift(-1) > base['close']).astype(int)
    base = base.dropna(subset=FEATURES + ['target']).reset_index(drop=True)
    return base


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

def _pipe(estimator):
    return Pipeline([('scaler', StandardScaler()), ('clf', estimator)])


def default_param_dists():
    """Fresh copies each run so the simplification step can mutate freely."""
    return {
        'RandomForest': {
            'clf__n_estimators': [100, 200, 400],
            'clf__max_depth': [3, 5, 8, None],
            'clf__min_samples_split': [2, 5, 10],
            'clf__min_samples_leaf': [1, 2, 4],
            'clf__max_features': ['sqrt', 'log2'],
        },
        'LogisticRegression': [
            {'clf__solver': ['liblinear'], 'clf__penalty': ['l1', 'l2'],
             'clf__C': [0.01, 0.1, 1, 10]},
            {'clf__solver': ['lbfgs'], 'clf__penalty': ['l2'],
             'clf__C': [0.01, 0.1, 1, 10]},
        ],
        'XGBoost': {
            'clf__n_estimators': [100, 200, 400],
            'clf__max_depth': [2, 3, 4, 5],
            'clf__learning_rate': [0.01, 0.05, 0.1],
            'clf__subsample': [0.7, 0.9, 1.0],
            'clf__colsample_bytree': [0.7, 0.9, 1.0],
        },
    }


def _base_estimator(name, y_train):
    if name == 'RandomForest':
        return RandomForestClassifier(random_state=42, n_jobs=-1,
                                      class_weight='balanced')
    if name == 'LogisticRegression':
        return LogisticRegression(class_weight='balanced', max_iter=2000)
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    return XGBClassifier(eval_metric='logloss', random_state=42,
                         scale_pos_weight=(neg / pos if pos else 1.0))


def search(name, x_train, y_train, param_dist, n_iter):
    print(f"\n[{name}] Hyperparameter optimization...")
    s = RandomizedSearchCV(
        _pipe(_base_estimator(name, y_train)),
        param_dist, n_iter=n_iter, cv=TimeSeriesSplit(n_splits=4),
        scoring='roc_auc', random_state=42, n_jobs=-1, verbose=0)
    s.fit(x_train, y_train)
    return s.best_estimator_


N_ITER = {'RandomForest': 25, 'LogisticRegression': 8, 'XGBoost': 25}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def evaluate(model, x_train, y_train, x_test, y_test):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    train_acc = accuracy_score(y_train, model.predict(x_train))
    test_acc = accuracy_score(y_test, y_pred)

    fit_status = 'well fitted'
    if (train_acc - test_acc) > 0.1:
        fit_status = 'overfitted'
    elif test_acc < 0.52:
        fit_status = 'underfitted'

    return {
        'model': model, 'fit_status': fit_status,
        'train_acc': train_acc, 'test_acc': test_acc,
        'test_f1': f1_score(y_test, y_pred, zero_division=0),
        'test_roc': roc_auc_score(y_test, y_proba),
        'y_pred': y_pred, 'y_proba': y_proba,
    }


def reduce_complexity(name, param_dists):
    """Shrink the search space for an overfitted winner (from model17)."""
    if name == 'RandomForest':
        d = param_dists['RandomForest']
        d['clf__max_depth'] = [m for m in d['clf__max_depth'] if m is not None and m <= 5] or [3]
        d['clf__min_samples_leaf'] = [4, 8]
    elif name == 'LogisticRegression':
        for sub in param_dists['LogisticRegression']:
            sub['clf__C'] = [c for c in sub['clf__C'] if c <= 1] or [0.01]
    elif name == 'XGBoost':
        d = param_dists['XGBoost']
        d['clf__max_depth'] = [m for m in d['clf__max_depth'] if m <= 3] or [2]
        d['clf__learning_rate'] = [lr for lr in d['clf__learning_rate'] if lr <= 0.05] or [0.01]
        d['clf__n_estimators'] = [n for n in d['clf__n_estimators'] if n <= 200]


def simplify_if_overfitted(name, param_dists, x_tr, y_tr, x_te, y_te):
    results = None
    for attempt in range(1, 4):
        print(f"\n--- Re-tuning {name} to curb overfitting, attempt {attempt} ---")
        model = search(name, x_tr, y_tr, param_dists[name], N_ITER[name])
        results = evaluate(model, x_tr, y_tr, x_te, y_te)
        print(f"Fit: {results['fit_status']} "
              f"(train={results['train_acc']:.3f}, test={results['test_acc']:.3f})")
        if results['fit_status'] != 'overfitted':
            break
        reduce_complexity(name, param_dists)
    return results


def feature_importance(model, feature_names):
    clf = model.named_steps['clf'] if hasattr(model, 'named_steps') else model
    if hasattr(clf, 'feature_importances_'):
        vals = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        vals = np.abs(clf.coef_).ravel()
    elif hasattr(clf, 'estimators_'):
        collected = []
        for est in clf.estimators_:
            inner = est.named_steps['clf'] if hasattr(est, 'named_steps') else est
            if hasattr(inner, 'feature_importances_'):
                collected.append(inner.feature_importances_)
            elif hasattr(inner, 'coef_'):
                collected.append(np.abs(inner.coef_).ravel())
        if not collected:
            return {}
        vals = np.mean([v / (v.sum() or 1) for v in collected], axis=0)
    else:
        return {}
    return dict(sorted(zip(feature_names, vals), key=lambda kv: kv[1], reverse=True))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_prediction(token=DEFAULT_TOKEN):
    """Train, compare, and forecast. Returns a result dict for CLI/Streamlit."""
    print(f"Loading and preparing data for {token}...")
    df = load_and_engineer(token)
    x = df[FEATURES].to_numpy()
    y = df['target'].to_numpy()

    split = int(len(x) * (1 - TEST_FRACTION))
    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = y[:split], y[split:]

    param_dists = default_param_dists()
    singles = {}
    for name in ('LogisticRegression', 'RandomForest', 'XGBoost'):
        model = search(name, x_tr, y_tr, param_dists[name], N_ITER[name])
        singles[name] = evaluate(model, x_tr, y_tr, x_te, y_te)

    print("\n[Ensemble] Fitting soft-voting classifier...")
    ensemble = VotingClassifier(
        estimators=[(n, singles[n]['model']) for n in singles],
        voting='soft', n_jobs=-1)
    ensemble.fit(x_tr, y_tr)
    all_results = dict(singles)
    all_results['Ensemble'] = evaluate(ensemble, x_tr, y_tr, x_te, y_te)

    best_name = max(all_results, key=lambda n: all_results[n]['test_roc'])
    best = all_results[best_name]

    if best['fit_status'] == 'overfitted' and best_name != 'Ensemble':
        print(f"\n[INFO] Best model {best_name} is overfitted; re-tuning.")
        retuned = simplify_if_overfitted(best_name, param_dists, x_tr, y_tr, x_te, y_te)
        if retuned:
            all_results[best_name] = best = retuned
    else:
        print(f"\n[INFO] Best model is {best_name} ({best['fit_status']}).")

    # Naive persistence baseline: predict the next move equals the last move.
    last_move = (df['close'].diff() > 0).astype(int).to_numpy()[split:]
    base_acc = accuracy_score(y_te, last_move)

    # Forecast the next 4h candle from the most recent fully-closed candle.
    next_proba = best['model'].predict_proba(x[-1:])[0]
    prediction = 'UP' if next_proba[1] >= next_proba[0] else 'DOWN'
    fpr, tpr, _ = roc_curve(y_te, best['y_proba'])

    models_out = {
        n: {k: r[k] for k in
            ('fit_status', 'train_acc', 'test_acc', 'test_f1', 'test_roc')}
        for n, r in all_results.items()
    }
    models_out['Baseline (persistence)'] = {
        'fit_status': 'baseline', 'train_acc': float('nan'),
        'test_acc': base_acc, 'test_f1': float('nan'),
        'test_roc': float('nan'),
    }

    return {
        'token': token,
        'timestamp': datetime.now().strftime('%d.%m.%Y %H:%M:%S'),
        'n_samples': int(len(x)), 'n_test': int(len(x_te)),
        'models': models_out,
        'best_model_name': best_name,
        'best': {k: best[k] for k in
                 ('fit_status', 'train_acc', 'test_acc', 'test_f1', 'test_roc')},
        'baseline_acc': base_acc,
        'y_test': np.asarray(y_te),
        'y_pred': best['y_pred'],
        'y_proba': best['y_proba'],
        'confusion_matrix': confusion_matrix(y_te, best['y_pred']).tolist(),
        'classification_report': classification_report(
            y_te, best['y_pred'], target_names=['DOWN', 'UP'],
            output_dict=True, zero_division=0),
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
                      'auc': best['test_roc']},
        'feature_importance': feature_importance(best['model'], FEATURES),
        'price_history': df[['time', 'close']].tail(300).reset_index(drop=True),
        'prediction': prediction,
        'prob_up': float(next_proba[1]) * 100,
        'prob_down': float(next_proba[0]) * 100,
    }


def _print_cli(res):
    print(f"\nSamples: {res['n_samples']} (test {res['n_test']}) | "
          f"Naive baseline acc: {res['baseline_acc'] * 100:.2f}%")
    print(f"\nModel chosen: {res['best_model_name']}")
    b = res['best']
    print(f"Model Fittedness: {b['fit_status']}")
    print(f"Accuracy: {b['test_acc'] * 100:.2f}%  "
          f"F1: {b['test_f1'] * 100:.2f}%  AUC-ROC: {b['test_roc'] * 100:.2f}%")

    color = Fore.GREEN if res['prediction'] == 'UP' else Fore.RED
    direction = color + res['prediction'] + Style.RESET_ALL
    print(f"\nPrediction: {res['token']} is likely to go {direction} "
          f"in the next 4 hours.")
    print(f"Prediction Probability: UP {res['prob_up']:.2f}%, "
          f"DOWN {res['prob_down']:.2f}%")
    print(f"\n{res['timestamp']}")


def main():
    token = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TOKEN
    _print_cli(run_prediction(token))


if __name__ == "__main__":
    main()
