<div align="center">

# ₿ Crypto Direction Predictor

**A machine-learning playground that forecasts whether BTC/USDT (or any Binance pair) closes _up_ or _down_ on the next 4-hour candle.**

![Python](https://img.shields.io/badge/python-%E2%89%A53.8-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-brightgreen)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/purpose-educational-yellow)

</div>

---

## ⚠️ Disclaimer — please read ⚠️

> **This is an educational / informational project for practicing machine
> learning. It is _not_ financial, investment, or trading advice.**
>
> Short-horizon crypto price movement is, for all practical purposes, close to
> random. This project is here to practice a clean ML workflow — honest
> validation, leakage-free pipelines, feature engineering, model selection and
> visualization — **not** to make money. The models in this repo perform only
> marginally better than a coin flip, *by design and by honest measurement*.
> Do **not** trade on these outputs. Always do your own research and consult a
> licensed professional before any financial decision. ⚠️

---

## 📝 What it does

1. 📥 Pulls multi-timeframe candlestick data (1h / 2h / 4h / 12h / 1d) from
   Binance's **public** USD-M Futures API — no API keys required.
2. 🧮 Engineers **stationary** technical-analysis features (returns, RSI,
   MACD, ATR, EWMA ratios, Stochastic, volatility, multi-timeframe context).
3. 🤖 Trains and tunes **Logistic Regression**, **Random Forest** and
   **XGBoost**, then blends them in a soft-voting **ensemble**.
4. 🎯 Picks the best model by ROC-AUC, auto-simplifies it if it overfits, and
   forecasts the next 4-hour direction with probabilities.
5. 📊 Serves an interactive **Streamlit dashboard** with price chart, model
   comparison, ROC curve, confusion matrix and feature importance.

## ✨ Highlights

- **Leakage-free by construction** — scaling lives inside an sklearn
  `Pipeline` (fit per fold), higher timeframes are aligned with `merge_asof`
  on each candle's *close* time (no look-ahead), and the split is strictly
  chronological.
- **Honest evaluation** — every run reports a naive persistence baseline and
  warns you when the model fails to beat it.
- **Evidence-driven** — design choices were validated with a walk-forward
  study (`experiments/explore.py`), not vibes.
- **One-command launch** on Windows, macOS and Linux.

## 📸 Screenshots

Forecast, recent price and model comparison:

![Dashboard — forecast and model comparison](screenshot-dark.png)

Diagnostics — confusion matrix, ROC curve and feature importance:

![Dashboard — diagnostics](screenshot-light.png)

## ⚡ Quick start

Clone the repo, then run a single command — it installs dependencies, starts
the dashboard and opens your browser:

| OS | ▶️ Start | ⏹️ Stop |
|----|----------|---------|
| **Windows** | double-click `launch.bat` *(or `py launch.py`)* | `stop.bat` *(or `py stop.py`)* |
| **macOS / Linux** | `./launch.sh` *(or `python3 launch.py`)* | `./stop.sh` *(or `python3 stop.py`)* |

> `launch` records the server PID in `.streamlit_pid`; `stop` reads it and
> shuts the whole process tree down cleanly. Requires Python ≥ 3.8.

### Command-line forecast (no dashboard)

```bash
py predict.py            # defaults to BTCUSDT
py predict.py ETHUSDT    # any Binance USD-M futures symbol
```

```text
Samples: 6484 (test 1297) | Naive baseline acc: 47.57%
Model chosen: Ensemble
Accuracy: 51.97%  F1: 53.05%  AUC-ROC: 53.05%

Prediction: BTCUSDT is likely to go DOWN in the next 4 hours.
Prediction Probability: UP 48.41%, DOWN 51.59%
```
*(Real output from a recent run — note how close to 50/50 it is. That honesty is the point.)*

## 📈 Does it actually work? (an honest answer)

A walk-forward experiment (`experiments/explore.py`) tested what genuinely
moves the needle:

| Change | Effect |
|--------|--------|
| 1 year → **3 years** of history | ✅ Consistent small gain (AUC ≈ 0.527 → 0.540) |
| Add macro / regime "big-picture" features | ❌ No improvement (slightly worse) |
| Predict 1-day horizon instead of 4h | ❌ Worse (closer to random) |

**Takeaway:** more training history is the only lever that reliably helped, so
the default is now ~3 years. Even then, the edge over a coin flip is tiny
(AUC ≈ 0.54) — exactly what you should expect, and exactly why this is a
**learning project, not a trading system.**

## 🗂️ Project structure

```
predict.py            ← unified, leakage-free pipeline (start here)
app.py                ← Streamlit dashboard
data.py               ← Binance API helpers
launch.* / stop.*     ← cross-platform start/stop scripts
experiments/explore.py← walk-forward study behind the design choices
requirements.txt
```

## 🛠️ Requirements

- Python ≥ 3.8
- `pandas`, `numpy`, `scikit-learn`, `xgboost`, `ta`, `matplotlib`,
  `streamlit`, `colorama` (installed automatically by `launch`)
- Internet access to Binance's public market-data endpoint

## 📄 License

MIT © 2025 — provided as-is, for educational use, with no warranty of any kind.

<div align="center">

**Built to learn ML. Not to lose money. ⚠️ Not financial advice. ⚠️**

</div>
