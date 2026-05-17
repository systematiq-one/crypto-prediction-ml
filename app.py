"""
Streamlit dashboard for the BTC/USDT direction predictor.

Run:  py -m streamlit run app.py
"""
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import numpy as np

from predict import run_prediction, DEFAULT_TOKEN

st.set_page_config(page_title="Crypto Direction Predictor", page_icon="₿", layout="wide")


@st.cache_data(show_spinner=False, ttl=900)
def _cached_run(token):
    return run_prediction(token)


st.title("₿ Crypto Direction Predictor")
st.caption("⚠️ Educational/informational only — not financial advice. ⚠️")

with st.sidebar:
    st.header("Settings")
    token = st.text_input("Binance symbol", value=DEFAULT_TOKEN).strip().upper()
    go = st.button("Run prediction", type="primary")
    if st.button("Clear cache"):
        _cached_run.clear()
        st.success("Cache cleared.")

if not go and "res" not in st.session_state:
    st.info("Pick a symbol and press **Run prediction**. "
            "Training takes a minute (live Binance data + hyperparameter search).")
    st.stop()

if go:
    with st.spinner(f"Fetching data and training models for {token}…"):
        try:
            st.session_state.res = _cached_run(token)
        except Exception as exc:  # surface API/key/network errors in the UI
            st.error(f"Run failed: {exc}")
            st.stop()

res = st.session_state.res

# --- Headline forecast --------------------------------------------------- #
up = res["prediction"] == "UP"
c1, c2, c3 = st.columns(3)
c1.metric(f"{res['token']} — next 4h", res["prediction"],
          delta=f"{res['prob_up'] - res['prob_down']:+.1f} pts",
          delta_color="normal" if up else "inverse")
c2.metric("Probability UP", f"{res['prob_up']:.2f}%")
c3.metric("Probability DOWN", f"{res['prob_down']:.2f}%")
st.progress(min(max(res["prob_up"] / 100, 0.0), 1.0),
            text=f"Confidence toward UP: {res['prob_up']:.1f}%")
st.caption(f"Best model: **{res['best_model_name']}** "
           f"({res['best']['fit_status']}) · "
           f"naive baseline {res['baseline_acc'] * 100:.1f}% · "
           f"{res['n_samples']} samples ({res['n_test']} test) · "
           f"generated {res['timestamp']}")
if res['best']['test_acc'] <= res['baseline_acc']:
    st.warning("The best model does not beat the naive persistence baseline — "
               "treat this forecast as no better than a guess.")

st.divider()

# --- Price history ------------------------------------------------------- #
st.subheader("Recent price (last 300 merged 4h candles)")
price = res["price_history"].copy()
price["time"] = pd.to_datetime(price["time"])
st.line_chart(price.set_index("time")["close"], height=320)

# --- Model comparison ---------------------------------------------------- #
st.subheader("Model comparison")
mdf = pd.DataFrame(res["models"]).T
mdf = mdf.rename(columns={
    "train_acc": "Train Acc", "test_acc": "Test Acc",
    "test_f1": "F1", "test_roc": "AUC-ROC", "fit_status": "Fit",
})
for col in ["Train Acc", "Test Acc", "F1", "AUC-ROC"]:
    mdf[col] = (mdf[col].astype(float) * 100).round(2)

left, right = st.columns([1, 1])
with left:
    st.dataframe(
        mdf.style.format({c: "{:.2f}%" for c in ["Train Acc", "Test Acc", "F1", "AUC-ROC"]})
        .highlight_max(subset=["Test Acc"], color="#1b5e20"),
        use_container_width=True)
with right:
    st.bar_chart(mdf[["Test Acc", "F1", "AUC-ROC"]], height=300)

st.divider()

# --- Diagnostics --------------------------------------------------------- #
g1, g2 = st.columns(2)

with g1:
    st.subheader("Confusion matrix")
    cm = np.array(res["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred DOWN", "Pred UP"])
    ax.set_yticks([0, 1], labels=["True DOWN", "True UP"])
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)

with g2:
    st.subheader("ROC curve")
    roc = res["roc_curve"]
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.plot(roc["fpr"], roc["tpr"], label=f"AUC = {roc['auc']:.3f}", color="#1565c0")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    st.pyplot(fig)

# --- Feature importance -------------------------------------------------- #
fi = res["feature_importance"]
if fi:
    st.subheader("Top feature importance")
    fi_df = (pd.DataFrame(list(fi.items()), columns=["feature", "importance"])
             .head(15).set_index("feature"))
    st.bar_chart(fi_df, height=360, horizontal=True)

# --- Classification report ---------------------------------------------- #
with st.expander("Detailed classification report"):
    rep = pd.DataFrame(res["classification_report"]).T
    st.dataframe(rep.style.format("{:.3f}"), use_container_width=True)

st.caption("⚠️ Predictions are probabilistic and frequently wrong. "
           "Do not trade on this. ⚠️")
