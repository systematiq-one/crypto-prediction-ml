"""
Quick empirical study: does a bigger historical picture improve the
direction prediction?

We hold the model family fixed (no hyperparameter search, for speed) and
vary only the things the user asked about:

  - amount of history (1y vs 3y)
  - "big-picture" macro/regime features (200-period trend, range position,
    long momentum/volatility) on top of the short-term features
  - prediction horizon (next 4h candle vs next ~1 day = 6 candles)

Each config is scored with walk-forward TimeSeriesSplit (5 folds) and
compared against a naive persistence baseline. Not part of the app; run
manually:  py experiments/explore.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, roc_auc_score
from ta.momentum import rsi
from ta.trend import macd
from ta.volatility import average_true_range

from predict import _fetch

MAX_DAYS = 1095  # fetch 3y once, slice down for the 1y case


def build(df, macro, horizon):
    c = df['close']
    f = pd.DataFrame(index=df.index)
    f['ret_1'] = c.pct_change(1)
    f['ret_2'] = c.pct_change(2)
    f['mom_20'] = c.pct_change(20)
    f['vol_20'] = c.pct_change().rolling(20).std()
    f['rsi'] = rsi(c, 14)
    f['rsi_change'] = f['rsi'].diff()
    m = macd(c)
    f['macd_norm'] = m / c
    f['macd_change'] = m.diff() / c
    f['atr_pct'] = average_true_range(df['high'], df['low'], c, 14) / c
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    f['close_to_ewma_12'] = c / e12 - 1
    f['close_to_ewma_26'] = c / e26 - 1
    f['ewma_diff_norm'] = (e12 - e26) / c

    if macro:
        sma50 = c.rolling(50).mean()
        sma200 = c.rolling(200).mean()
        f['close_to_sma200'] = c / sma200 - 1
        f['sma50_to_sma200'] = sma50 / sma200 - 1
        f['mom_200'] = c.pct_change(200)
        f['vol_100'] = c.pct_change().rolling(100).std()
        rmax = c.rolling(252).max()
        rmin = c.rolling(252).min()
        f['pos_in_range_252'] = (c - rmin) / (rmax - rmin)
        f['dist_high_252'] = c / rmax - 1

    y = (c.shift(-horizon) > c).astype(int)
    data = f.join(y.rename('target')).dropna()
    return data.drop(columns='target').to_numpy(), data['target'].to_numpy()


def evaluate(x, y):
    models = {
        'LogReg': Pipeline([('s', StandardScaler()),
                            ('c', LogisticRegression(C=1.0, class_weight='balanced',
                                                     max_iter=2000))]),
        'RandForest': RandomForestClassifier(n_estimators=300, max_depth=4,
                                             class_weight='balanced',
                                             random_state=42, n_jobs=-1),
        'HistGBM': HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                  random_state=42),
    }
    out = {}
    for name, mdl in models.items():
        accs, aucs = [], []
        for tr, te in TimeSeriesSplit(n_splits=5).split(x):
            mdl.fit(x[tr], y[tr])
            p = mdl.predict(x[te])
            pr = mdl.predict_proba(x[te])[:, 1]
            accs.append(accuracy_score(y[te], p))
            aucs.append(roc_auc_score(y[te], pr))
        out[name] = (np.mean(accs), np.mean(aucs))
    return out


def baseline(df, horizon, n):
    c = df['close']
    last_move = (c.diff() > 0).astype(int)
    y = (c.shift(-horizon) > c).astype(int)
    d = pd.concat([last_move.rename('p'), y.rename('y')], axis=1).dropna()
    d = d.tail(n)
    return accuracy_score(d['y'], d['p'])


def main():
    print(f"Fetching {MAX_DAYS}d of 4h candles for BTCUSDT...")
    full = _fetch('BTCUSDT', '4h', MAX_DAYS * 6)
    one_year = full.tail(365 * 6).reset_index(drop=True)
    print(f"3y rows={len(full)}  1y rows={len(one_year)}\n")

    configs = [
        ("base  | 1y | h=1", one_year, False, 1),
        ("base  | 3y | h=1", full,     False, 1),
        ("+macro| 3y | h=1", full,     True,  1),
        ("+macro| 3y | h=6", full,     True,  6),
        ("base  | 3y | h=6", full,     False, 6),
    ]
    header = f"{'config':<18} {'n':>5} {'base%':>6} | " \
             f"{'LogReg ac/auc':>16} {'RForest ac/auc':>16} {'HGBM ac/auc':>16}"
    print(header)
    print("-" * len(header))
    for label, df, macro, h in configs:
        x, y = build(df, macro, h)
        res = evaluate(x, y)
        b = baseline(df, h, len(y))
        cells = "  ".join(f"{a*100:5.1f}/{u:.3f}" for a, u in res.values())
        print(f"{label:<18} {len(y):>5} {b*100:5.1f}  |  {cells}")


if __name__ == "__main__":
    main()
