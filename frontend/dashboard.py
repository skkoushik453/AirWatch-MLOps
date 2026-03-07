import streamlit as st
import pandas as pd
import requests
import subprocess
import psycopg2
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import os
from pathlib import Path
from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AirWatch-MLOps", layout="wide", initial_sidebar_state="expanded")

# Force load .env from project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

# ── Hardcoded Supabase connection (most reliable) ────────────────────────────
DB_PARAMS = {
    "host":     "aws-1-us-east-1.pooler.supabase.com",
    "port":     5432,
    "database": "postgres",
    "user":     "postgres.ddyxoacjvtrbxeykuksu",
    "password": os.getenv("DB_PASSWORD", ""),
}

# ── API helpers ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def call_api(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def post_api(path, payload):
    try:
        r = requests.post(f"{API_BASE}{path}", json=payload, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

# ── DB helper ────────────────────────────────────────────────────────────────
def get_db_conn():
    try:
        return psycopg2.connect(**DB_PARAMS)
    except Exception as e:
        st.error(f"❌ Database connection failed: {e}")
        return None

# ── Encoders ─────────────────────────────────────────────────────────────────
def encode_city(c):  return abs(hash(c)) % 10000
def encode_param(p): return abs(hash(p)) % 10000

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🌍 AirWatch-MLOps")
    page = st.selectbox("Navigation", [
        "Home", "Live Predictions", "Pipeline Metrics", "Model Registry", "Drift Monitor"
    ])
    health = call_api("/health")
    dot = "🟢" if health and not health.get("error") else "🔴"
    st.markdown(f"**API Status:** {dot}")
    st.markdown(f"**DB Host:** `{DB_PARAMS['host']}`")
    st.markdown(f"**DB User:** `{DB_PARAMS['user']}`")
    st.markdown(f"**DB Password set:** `{'Yes' if DB_PARAMS['password'] else 'NO ⚠️'}`")
    st.markdown(f"Last updated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    st.markdown("---")
    st.markdown("🔗 **Access Points**")
    st.markdown("- [API Docs](http://localhost:8000/docs)")
    st.markdown("- [MLflow](http://localhost:5000)")
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

# ── Pages ────────────────────────────────────────────────────────────────────

# ── HOME ─────────────────────────────────────────────────────────────────────
if page == "Home":
    st.title("🌍 AirWatch-MLOps — Real-Time Air Quality Monitor")
    st.caption("Real-time PM2.5 Prediction Dashboard with GPU Acceleration")

    h = call_api("/health")
    m = call_api("/model-info")
    d = call_api("/drift-status")

    col1, col2, col3, col4 = st.columns(4)

    # total records from DB directly
    conn = get_db_conn()
    total = "N/A"
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM air_quality_readings")
                total = cur.fetchone()[0]
            conn.close()
        except:
            pass

    col1.metric("DB Records", total)
    col2.metric("Model Version", f"v{m.get('model_version', 'N/A')}" if m and not m.get("error") else "N/A")
    col3.metric("Model R²", round(m.get("test_r2", 0), 4) if m and not m.get("error") else "N/A")

    drift_flag = d.get("drift_detected") if d and not d.get("error") else None
    drift_label = "🟢 No Drift" if drift_flag is False else "🔴 Drift!" if drift_flag else "N/A"
    col4.metric("Drift Status", drift_label)

    st.markdown("---")
    st.info("💡 Click **Refresh Data** in the sidebar to update metrics.")

    # Architecture
    st.subheader("🏗️ Architecture")
    st.code("""
Data Producer (OpenAQ API + Synthetic)
        ↓
   Redis Queue (LPUSH/RPOP)
        ↓
   Stream Processor (Feature Engineering)
        ↓
  PostgreSQL / Supabase (7,000+ records)
        ↓
XGBoost GPU Model (CUDA, R²=0.9983)
        ↓
   MLflow Registry (3 versions)
        ↓
  FastAPI REST API (<50ms latency)
    """)

# ── LIVE PREDICTIONS ──────────────────────────────────────────────────────────
elif page == "Live Predictions":
    st.title("🔮 Live Predictions")

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        lat     = c1.slider("Latitude",         25.0,  50.0,   40.7)
        lon     = c2.slider("Longitude",       -150.0, -70.0, -74.0)
        hour    = c1.slider("Hour of Day",        0,    23,     14)
        dow_str = c2.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        valnorm = c1.slider("Normalized Value",  0.0,   1.0,    0.5)
        city    = c2.selectbox("City", ["New York","Los Angeles","Chicago","Houston","Phoenix",
                                        "Philadelphia","San Antonio","San Diego","Dallas",
                                        "San Jose","Austin","Jacksonville","Seattle","Denver","Boston"])
        param   = c1.selectbox("Parameter", ["PM2.5","PM10","CO","NO2","SO2","O3"])
        submit  = st.form_submit_button("🚀 Predict PM2.5")

    if submit:
        payload = {
            "latitude":          lat,
            "longitude":         lon,
            "hour":              hour,
            "day_of_week":       ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(dow_str),
            "value_normalized":  valnorm,
            "city_encoded":      encode_city(city),
            "parameter_encoded": encode_param(param),
        }
        with st.spinner("Getting prediction..."):
            res = post_api("/predict", payload)

        if res.get("error"):
            st.error("API error: " + res["error"])
        else:
            val = res.get("predicted_pm25", 0)
            if   val < 35:  label, color = "Good 🟢",      "green"
            elif val < 75:  label, color = "Moderate 🟡",  "orange"
            elif val < 115: label, color = "Unhealthy 🟠", "orange"
            else:           label, color = "Hazardous 🔴", "red"

            st.metric("Predicted PM2.5", f"{val:.2f} µg/m³")
            st.markdown(f"**Air Quality:** {label}")
            st.markdown(f"**Confidence:** {res.get('confidence')}")
            st.markdown(f"**Model Version:** v{res.get('model_version')}")
            st.markdown(f"**Timestamp:** {res.get('prediction_timestamp')}")

# ── PIPELINE METRICS ──────────────────────────────────────────────────────────
elif page == "Pipeline Metrics":
    st.title("📊 Pipeline Metrics")

    # Record count history
    if "history" not in st.session_state:
        st.session_state.history = []

    conn = get_db_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM air_quality_readings")
                count = cur.fetchone()[0]
                st.session_state.history.append((datetime.utcnow(), count))
            conn.close()
        except:
            pass

    if len(st.session_state.history) > 20:
        st.session_state.history.pop(0)

    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history, columns=["time", "records"])
        st.plotly_chart(px.line(df, x="time", y="records", title="📈 DB Record Count Over Time"), use_container_width=True)

    # Confidence distribution
    mp = call_api("/metrics/predictions")
    if mp and not mp.get("error"):
        conf = mp.get("confidence_counts", {})
        if conf:
            df2 = pd.DataFrame(list(conf.items()), columns=["confidence", "count"])
            st.plotly_chart(px.bar(df2, x="confidence", y="count", title="Prediction Confidence Distribution"), use_container_width=True)

    # Drift gauge
    d = call_api("/drift-status")
    score = d.get("drift_score", 0) if d and not d.get("error") else 0
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": "Drift Score"},
        gauge={"axis": {"range": [0, 1]},
               "bar": {"color": "red" if score > 0.5 else "green"}}
    ))
    st.plotly_chart(fig, use_container_width=True)

    # Last 10 predictions
    st.subheader("Last 10 Predictions")
    conn = get_db_conn()
    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM prediction_logs ORDER BY timestamp DESC LIMIT 10")
                rows = cur.fetchall()
                if rows:
                    st.dataframe(pd.DataFrame(rows))
                else:
                    st.info("No predictions logged yet.")
            conn.close()
        except Exception as e:
            st.warning(f"Could not fetch predictions: {e}")

# ── MODEL REGISTRY ────────────────────────────────────────────────────────────
elif page == "Model Registry":
    st.title("🤖 Model Registry")

    m = call_api("/model-info")
    if m and not m.get("error"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Active Version",  f"v{m.get('model_version')}")
        c2.metric("Test RMSE",       m.get("test_rmse", "N/A"))
        c3.metric("Test R²",         m.get("test_r2",   "N/A"))

    st.subheader("Version History")
    df = pd.DataFrame([
        {"Version": "v3", "Device": "CUDA", "RMSE": 1.6866, "R²": 0.9983, "Status": "✅ Active"},
        {"Version": "v2", "Device": "CPU",  "RMSE": 1.5444, "R²": 0.9986, "Status": "Backup"},
        {"Version": "v1", "Device": "CPU",  "RMSE": 2.1994, "R²": 0.9971, "Status": "Archive"},
    ])
    st.dataframe(df, use_container_width=True)

    st.subheader("Retrain Model")
    if st.button("🔄 Retrain with Latest Data"):
        with st.spinner("Training GPU-accelerated XGBoost model..."):
            result = subprocess.run(
                ["python", "model_training/train.py"],
                capture_output=True, text=True, cwd=str(Path(__file__).parent.parent)
            )
            if result.returncode == 0:
                st.success("✅ Retraining complete! Check MLflow for new version.")
            else:
                st.error(f"❌ Retraining failed:\n{result.stderr}")

# ── DRIFT MONITOR ─────────────────────────────────────────────────────────────
elif page == "Drift Monitor":
    st.title("🚨 Drift Monitor")

    d = call_api("/drift-status")
    score = d.get("drift_score", 0) if d and not d.get("error") else 0
    status = "🟢 No Drift" if score < 0.5 else "🔴 Drift Detected!"

    c1, c2 = st.columns(2)
    c1.metric("Status", status)
    c2.metric("Drift Score", f"{score:.4f}")

    st.markdown("""
    > **What is drift?** Drift occurs when incoming data distribution shifts away from 
    what the model was trained on — causing prediction degradation. 
    Scores above **0.5** trigger automatic retraining.
    """)

    # Drift history chart
    if "drift_history" not in st.session_state:
        st.session_state.drift_history = []
    st.session_state.drift_history.append((datetime.utcnow(), score))
    if len(st.session_state.drift_history) > 20:
        st.session_state.drift_history.pop(0)

    df = pd.DataFrame(st.session_state.drift_history, columns=["time", "score"])
    st.plotly_chart(px.line(df, x="time", y="score", title="Drift Score History"), use_container_width=True)

    if st.button("🔍 Run Drift Check Now"):
        with st.spinner("Analyzing data distributions..."):
            result = subprocess.run(
                ["python", "drift_detector/detector.py"],
                capture_output=True, text=True, cwd=str(Path(__file__).parent.parent)
            )
            if result.returncode == 0:
                st.success("✅ Drift check complete!")
                st.text(result.stdout)
            else:
                st.error(f"❌ Error:\n{result.stderr}")

    # Drift reports table
    st.subheader("Drift Report History")
    conn = get_db_conn()
    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM drift_reports ORDER BY created_at DESC LIMIT 10")
                rows = cur.fetchall()
                if rows:
                    st.dataframe(pd.DataFrame(rows))
                else:
                    st.info("No drift reports yet.")
            conn.close()
        except Exception as e:
            st.warning(f"Could not fetch drift reports: {e}")