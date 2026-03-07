"""
🚀 ML Pipeline Streamlit Dashboard
Live visualization of air quality predictions, model metrics, and system health
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import psycopg2
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from psycopg2.extras import RealDictCursor
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="🌍 Air Quality ML Pipeline",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .header-title {
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# DATABASE CONNECTION
# ============================================================================

@st.cache_resource
def get_db_connection():
    """Create database connection (cached)"""
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "ml_pipeline"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", "postgres"),
            port=os.getenv("DB_PORT", 5432)
        )
        return conn
    except Exception as e:
        st.error(f"❌ Database connection failed: {e}")
        return None

# ============================================================================
# API FUNCTIONS
# ============================================================================

def get_api_health():
    """Get API health status"""
    try:
        response = requests.get("http://localhost:8000/health", timeout=2)
        return response.json() if response.status_code == 200 else None
    except:
        return None

def get_model_info():
    """Get active model information"""
    try:
        response = requests.get("http://localhost:8000/model-info", timeout=2)
        return response.json() if response.status_code == 200 else None
    except:
        return None

def get_drift_status():
    """Get current drift status"""
    try:
        response = requests.get("http://localhost:8000/drift-status", timeout=2)
        return response.json() if response.status_code == 200 else None
    except:
        return None

def make_prediction(latitude, longitude, hour, day_of_week, value_normalized, city_encoded, parameter_encoded):
    """Make a prediction via API"""
    try:
        payload = {
            "latitude": latitude,
            "longitude": longitude,
            "hour": hour,
            "day_of_week": day_of_week,
            "value_normalized": value_normalized,
            "city_encoded": city_encoded,
            "parameter_encoded": parameter_encoded
        }
        response = requests.post("http://localhost:8000/predict", json=payload, timeout=5)
        return response.json() if response.status_code == 200 else None
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return None

# ============================================================================
# DATABASE QUERIES
# ============================================================================

def get_pm25_timeseries(hours=24):
    """Get PM2.5 prediction timeseries"""
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(f"""
                SELECT 
                    timestamp, 
                    value as pm25_value,
                    location,
                    hour
                FROM air_quality_readings 
                WHERE parameter = 'pm25'
                AND timestamp >= NOW() - INTERVAL '{hours} hours'
                ORDER BY timestamp DESC
                LIMIT 500
            """)
            data = cur.fetchall()
            return pd.DataFrame(data) if data else None
    except Exception as e:
        st.error(f"Query failed: {e}")
        return None
    finally:
        conn.close()

def get_database_stats():
    """Get database statistics"""
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT 
                    COUNT(*) as total_records,
                    COUNT(DISTINCT location) as unique_locations,
                    COUNT(DISTINCT parameter) as unique_parameters,
                    MAX(timestamp) as latest_record
                FROM air_quality_readings
            """)
            return cur.fetchone()
    except Exception as e:
        st.error(f"Stats query failed: {e}")
        return None
    finally:
        conn.close()

def get_predictions_by_location(hours=24):
    """Get PM2.5 by location"""
    conn = get_db_connection()
    if not conn:
        return None
    
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(f"""
                SELECT 
                    location,
                    AVG(value) as avg_pm25,
                    MAX(value) as max_pm25,
                    MIN(value) as min_pm25,
                    COUNT(*) as count
                FROM air_quality_readings 
                WHERE parameter = 'pm25'
                AND timestamp >= NOW() - INTERVAL '{hours} hours'
                GROUP BY location
                ORDER BY avg_pm25 DESC
            """)
            data = cur.fetchall()
            return pd.DataFrame(data) if data else None
    except Exception as e:
        st.error(f"Location query failed: {e}")
        return None
    finally:
        conn.close()

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

def main():
    # Header
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='header-title'>🌍 Air Quality ML Pipeline</div>", unsafe_allow_html=True)
    
    st.markdown("**Real-time PM2.5 Prediction Dashboard with GPU Acceleration**")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Dashboard Controls")
        refresh_interval = st.slider("Refresh Interval (seconds)", 5, 60, 30)
        hours_to_display = st.selectbox("Time Range", [6, 12, 24, 48, 72])
        
        st.markdown("---")
        st.markdown("### 🔗 Access Points")
        st.info("""
        - **API Docs:** http://localhost:8000/docs
        - **MLflow:** http://localhost:5000
        - **Prometheus:** http://localhost:9090
        """)

    # ========================================================================
    # TOP METRICS ROW
    # ========================================================================
    
    col1, col2, col3, col4 = st.columns(4)
    
    # API Health
    with col1:
        health = get_api_health()
        status = "✅ Healthy" if health else "❌ Down"
        st.metric("API Status", status, delta="Live" if health else "Offline")
    
    # Model Info
    with col2:
        model_info = get_model_info()
        if model_info:
            st.metric("Model Version", f"v{model_info.get('model_version', 'N/A')}", 
                     delta=f"R²: {model_info.get('test_r2', 'N/A')}")
        else:
            st.metric("Model Version", "N/A", delta="Load failed")
    
    # Drift Status
    with col3:
        drift = get_drift_status()
        if drift:
            drift_score = drift.get('drift_score', 0)
            color = "🔴" if drift_score > 0.5 else "🟢"
            st.metric("Drift Score", f"{color} {drift_score:.2f}", 
                     delta="ALERT" if drift_score > 0.5 else "Normal")
        else:
            st.metric("Drift Score", "N/A", delta="Unknown")
    
    # Database Records
    with col4:
        db_stats = get_database_stats()
        if db_stats:
            st.metric("DB Records", f"{db_stats['total_records']:,}", 
                     delta=f"{db_stats['unique_locations']} locations")
        else:
            st.metric("DB Records", "N/A")
    
    st.markdown("---")
    
    # ========================================================================
    # MAIN VISUALIZATIONS
    # ========================================================================
    
    # Row 1: Timeseries + Location Stats
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📈 PM2.5 Timeseries")
        df_ts = get_pm25_timeseries(hours=hours_to_display)
        
        if df_ts is not None and len(df_ts) > 0:
            df_ts['timestamp'] = pd.to_datetime(df_ts['timestamp'])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_ts['timestamp'],
                y=df_ts['pm25_value'],
                mode='lines+markers',
                name='PM2.5',
                line=dict(color='#FF6B6B', width=2),
                marker=dict(size=4),
                hovertemplate='<b>%{y:.2f}</b> µg/m³<br>%{x}<extra></extra>'
            ))
            
            fig.add_hline(y=35, line_dash="dash", line_color="orange", 
                         annotation_text="WHO Standard", annotation_position="right")
            
            fig.update_layout(
                hovermode='x unified',
                height=400,
                template='plotly_dark',
                xaxis_title="Time",
                yaxis_title="PM2.5 (µg/m³)"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data available")
    
    with col2:
        st.markdown("### 📍 Top Locations")
        df_loc = get_predictions_by_location(hours=hours_to_display)
        
        if df_loc is not None and len(df_loc) > 0:
            fig = go.Figure(data=[
                go.Bar(
                    y=df_loc['location'].head(10),
                    x=df_loc['avg_pm25'].head(10),
                    orientation='h',
                    marker_color='#4ECDC4',
                    text=df_loc['avg_pm25'].head(10).round(1),
                    textposition='auto'
                )
            ])
            fig.update_layout(
                height=400,
                template='plotly_dark',
                xaxis_title="Avg PM2.5 (µg/m³)",
                yaxis_title="Location",
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # ========================================================================
    # MODEL PREDICTION TEST
    # ========================================================================
    
    st.markdown("### 🔮 Test Model Prediction")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        lat = st.number_input("Latitude", -90.0, 90.0, 40.7128)
        lon = st.number_input("Longitude", -180.0, 180.0, -74.0060)
        hour = st.slider("Hour (0-23)", 0, 23, 12)
    
    with col2:
        day_of_week = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        value_norm = st.slider("Value Normalized (0-1)", 0.0, 1.0, 0.5)
        city_code = st.number_input("City Code", 0, 10000, 1234)
    
    with col3:
        param_code = st.number_input("Parameter Code", 0, 10000, 5678)
        st.empty()
        st.empty()
    
    if st.button("🚀 Make Prediction", use_container_width=True):
        prediction = make_prediction(lat, lon, hour, day_of_week, value_norm, city_code, param_code)
        
        if prediction:
            st.success(f"**Predicted PM2.5:** {prediction['predicted_pm25']:.2f} µg/m³")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Confidence", prediction['confidence'])
            with col2:
                st.metric("Model Version", prediction['model_version'])
            with col3:
                st.metric("Timestamp", prediction['prediction_timestamp'][:10])
        else:
            st.error("❌ Prediction failed. Is the API running?")
    
    st.markdown("---")
    
    # ========================================================================
    # INFO SECTION
    # ========================================================================
    
    st.markdown("### ℹ️ System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🏗️ Architecture:**
        - Producer → Redis → Processor → PostgreSQL
        - GPU-accelerated XGBoost training
        - FastAPI REST endpoints
        - MLflow model registry
        """)
    
    with col2:
        db_stats = get_database_stats()
        if db_stats:
            st.markdown(f"""
            **📊 Database Stats:**
            - Total Records: {db_stats['total_records']:,}
            - Unique Locations: {db_stats['unique_locations']}
            - Unique Parameters: {db_stats['unique_parameters']}
            - Latest Update: {db_stats['latest_record']}
            """)

if __name__ == "__main__":
    main()
