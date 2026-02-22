# app.py
import os
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

st.logo(image="./streamlit-logo-primary-colormark-lighttext.png",
        icon_image="./streamlit-mark-color.png")
# =========================
# Config
# =========================
NY_TZ = "America/New_York"
GFZ_API = "https://kp.gfz.de/app/json/"  # GFZ Kp web service
HISTORY_DAYS_BACK = 60  # how much history to fetch (for features)
PLOT_OBS_DAYS = 3  # show last 3 days observed
FORECAST_DAYS = 3  # forecast next 3 days
STEP_HOURS = 3  # Kp cadence (3-hour)

HORIZON_STEPS = int((FORECAST_DAYS * 24) / STEP_HOURS)  # 3 days -> 24 steps


# =========================
# Helpers
# =========================
def risk_label(kp_value: float) -> str:
    if kp_value < 4:
        return "LOW"
    if kp_value < 5:
        return "ELEVATED"
    if kp_value < 7:
        return "STORM"
    return "SEVERE"


@st.cache_data(ttl=900)  # refresh every 15 minutes
def fetch_gfz_kp(days_back: int = HISTORY_DAYS_BACK, status: str = "all") -> pd.DataFrame:
    """
    Fetch Kp from GFZ web service.
    status="all" includes preliminary/near-real-time values; "def" is definitive (can lag).
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)

    params = {
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index": "Kp",
        "status": status,  # "all" for live-ish; "def" for definitive
    }
    r = requests.get(GFZ_API, params=params, timeout=30)
    r.raise_for_status()
    raw = r.json()

    kp = pd.DataFrame({
        "time_tag": raw["datetime"],
        "kp_index": raw["Kp"],
        "status": raw.get("status", [None] * len(raw["Kp"])),
    })
    kp["time_tag"] = pd.to_datetime(kp["time_tag"], utc=True, errors="coerce")
    kp["kp_index"] = pd.to_numeric(kp["kp_index"], errors="coerce")
    kp = kp.dropna(subset=["time_tag", "kp_index"]).sort_values("time_tag").reset_index(drop=True)

    # One-time timezone conversion for display/plotting
    kp["time_tag_ny"] = kp["time_tag"].dt.tz_convert(NY_TZ).dt.tz_localize(None)
    return kp


def call_azureml_endpoint(scoring_uri: str, api_key: str, features: dict) -> dict:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    r = requests.post(scoring_uri, headers=headers, data=json.dumps(features), timeout=30)
    r.raise_for_status()
    return r.json()


def make_features_from_window(window_8: list[float]) -> dict:
    # window_8 must contain at least 8 values (last 24h)
    return {
        "kp_lag1": float(window_8[-1]),
        "kp_lag2": float(window_8[-2]),
        "kp_lag8": float(window_8[-8]),
        "kp_roll8": float(sum(window_8[-8:]) / 8.0),
    }


def recursive_forecast_kp(
        scoring_uri: str,
        api_key: str,
        last_obs_ny: pd.Timestamp,
        last_8_kp: list[float],
        steps: int = HORIZON_STEPS,
) -> pd.DataFrame:
    """
    Multi-step forecast by feeding predictions back into the lag window.
    """
    window = list(last_8_kp)
    times, preds, risks = [], [], []

    for i in range(steps):
        feat = make_features_from_window(window)
        out = call_azureml_endpoint(scoring_uri, api_key, feat)

        yhat = float(out.get("kp_next_3h", out.get("kp_next", 0.0)))
        risk = out.get("risk", risk_label(yhat))

        t = last_obs_ny + pd.Timedelta(hours=STEP_HOURS * (i + 1))
        times.append(t)
        preds.append(yhat)
        risks.append(risk)

        window.append(yhat)

    return pd.DataFrame({"time_tag_ny": times, "kp_index": preds, "type": "forecast", "risk": risks})


# =========================
# UI
# =========================
st.set_page_config(page_title="Space Weather: Kp Forecast", layout="wide")
st.title("🛰️ Space Weather: Live Kp + Forecast")

with st.sidebar:
    st.header("Settings")
    status_choice = st.selectbox("GFZ status", ["all", "def"], index=0,
                                 help="Use 'all' for most up-to-date; 'def' is definitive but can lag.")
    obs_days = st.slider("Observed window (days)", 1, 14, PLOT_OBS_DAYS)
    fc_days = st.slider("Forecast horizon (days)", 1, 7, FORECAST_DAYS)
    st.caption("Times shown in America/New_York")

SCORING_URI = os.getenv("AZUREML_SCORING_URI", "").strip()
API_KEY = os.getenv("AZUREML_API_KEY", "").strip()

if not SCORING_URI or not API_KEY:
    st.error("Missing environment variables: AZUREML_SCORING_URI and/or AZUREML_API_KEY")
    st.stop()

# Load live-ish Kp
kp = fetch_gfz_kp(days_back=HISTORY_DAYS_BACK, status=status_choice)

if kp.empty:
    st.error("No Kp data returned from GFZ. Try again later or change status to 'all'.")
    st.stop()

# Latest observed
last_obs_ny = kp["time_tag_ny"].max()
last_obs_utc = kp["time_tag"].max()
latest_kp = float(kp["kp_index"].iloc[-1])

# Need at least 8 values for our lag/roll features (+ one extra for lag2)
if len(kp) < 9:
    st.error("Not enough Kp points to build features (need at least 9 points / 27 hours).")
    st.stop()

last_8 = kp["kp_index"].astype(float).iloc[-8:].tolist()

# Single-step forecast (next 3 hours) + multi-step forecast
steps = int((fc_days * 24) / STEP_HOURS)
forecast_df = recursive_forecast_kp(SCORING_URI, API_KEY, last_obs_ny, last_8, steps=steps)
next_pred = float(forecast_df["kp_index"].iloc[0])
next_risk = forecast_df["risk"].iloc[0]

# Metrics
c1, c2, c3 = st.columns(3)
c1.metric("Latest observed Kp", round(latest_kp, 2))
c2.metric("Next 3h forecast Kp", round(next_pred, 2), next_risk)
c3.write("**Last update**")
c3.write(f"NY: {last_obs_ny}")
c3.write(f"UTC: {last_obs_utc}")

# Plot observed (last N days) + forecast (next N days)
recent_obs = kp[kp["time_tag_ny"] >= (last_obs_ny - pd.Timedelta(days=obs_days))].copy()
recent_obs["type"] = "observed"
plot_df = pd.concat(
    [recent_obs[["time_tag_ny", "kp_index", "type"]], forecast_df[["time_tag_ny", "kp_index", "type"]]],
    ignore_index=True
).set_index("time_tag_ny")

st.subheader(f"Observed (last {obs_days} days) + Forecast (next {fc_days} days)")
st.line_chart(plot_df["kp_index"])

with st.expander("Show forecast table"):
    st.dataframe(forecast_df)

with st.expander("Debug: last rows (NY time)"):
    st.dataframe(kp[["time_tag_ny", "kp_index", "status"]].tail(20))
