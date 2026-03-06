"""
FastAPI Application for Air Quality Prediction

Provides endpoints for:
- Health checks
- Real-time PM2.5 predictions
- Drift status monitoring
- Model information
"""

import os
from datetime import datetime
from typing import Optional, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import psycopg2
from psycopg2 import Error
import xgboost as xgb
import mlflow
import mlflow.xgboost
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
MODEL_NAME = os.getenv("MODEL_NAME", "air_quality_model")

# Initialize FastAPI app
app = FastAPI(
    title="Air Quality Prediction API",
    description="ML pipeline for air quality PM2.5 predictions with drift monitoring",
    version="1.0.0"
)

# Global model cache
_model_cache = None
_model_version = None


# ============================================================================
# Pydantic Models for Request/Response
# ============================================================================

class PredictionRequest(BaseModel):
    """Request model for predictions"""
    latitude: float = Field(..., description="Location latitude")
    longitude: float = Field(..., description="Location longitude")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    value_normalized: Optional[float] = Field(default=0.0, description="Normalized previous value")
    city_encoded: int = Field(..., description="Encoded city identifier")
    parameter_encoded: int = Field(..., description="Encoded parameter identifier")
    
    class Config:
        json_schema_extra = {
            "example": {
                "latitude": 40.7128,
                "longitude": -74.0060,
                "hour": 14,
                "day_of_week": 2,
                "value_normalized": 0.5,
                "city_encoded": 1234,
                "parameter_encoded": 5678
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    predicted_pm25: float = Field(..., description="Predicted PM2.5 value")
    confidence: str = Field(..., description="Confidence level: high/medium/low")
    model_version: str = Field(..., description="Model version used")
    prediction_timestamp: str = Field(..., description="ISO format prediction time")


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str = Field(..., description="API status: ok/degraded/down")
    timestamp: str = Field(..., description="ISO format timestamp")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    database_connected: bool = Field(..., description="Whether database is connected")
    message: str = Field(default="", description="Additional message")


class DriftReport(BaseModel):
    """Drift report summary"""
    report_id: int
    drift_detected: bool
    drift_score: float
    reference_samples: int
    current_samples: int
    report_timestamp: str


class ModelInfo(BaseModel):
    """Model information"""
    model_name: str
    model_version: str
    stage: str
    created_at: Optional[str] = None
    metrics: Optional[Dict] = None


# ============================================================================
# Helper Functions
# ============================================================================

def get_db_connection():
    """
    Connect to PostgreSQL using DATABASE_URL.
    
    Returns:
        psycopg2 connection object or None
    """
    if not DATABASE_URL:
        return None
    
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Error:
        return None


def load_model():
    """
    Load XGBoost model from MLflow.
    
    Returns:
        Loaded model or None
    """
    global _model_cache, _model_version
    
    try:
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
        # Load latest model (stages are deprecated in newer MLflow)
        try:
            client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            
            # Try to get all registered versions (new API)
            model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            
            if not model_versions:
                print("[WARNING] No model versions found in registry")
                return None
            
            # Get the latest version
            latest_version = max(model_versions, key=lambda v: int(v.version))
            _model_version = str(latest_version.version)
            
            # Load model using run_id approach (compatible with new MLflow)
            # First try to load from latest run
            try:
                model_uri = f"runs:/{latest_version.run_id}/model"
                _model_cache = mlflow.xgboost.load_model(model_uri)
                print(f"[SUCCESS] Loaded model {MODEL_NAME} version {_model_version}")
                return _model_cache
            except:
                # Fallback: try direct model registry load
                model_uri = f"models:/{MODEL_NAME}"
                _model_cache = mlflow.xgboost.load_model(model_uri)
                print(f"[SUCCESS] Loaded model {MODEL_NAME} version {_model_version}")
                return _model_cache
        
        except Exception as e:
            print(f"[WARNING] Could not load from MLflow registry: {e}")
            print(f"[INFO] API will still work but predictions may fail until model is retrained")
            return None
    
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None


def check_database():
    """
    Check if database connection is available.
    
    Returns:
        True if connected, False otherwise
    """
    try:
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.close()
            conn.close()
            return True
    except Exception:
        pass
    
    return False


# ============================================================================
# Endpoints
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """
    Initialize model on application startup.
    """
    print("[INFO] Starting Air Quality Prediction API...")
    print(f"[INFO] Model Name: {MODEL_NAME}")
    print(f"[INFO] MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
    
    # Load model
    model = load_model()
    if model is None:
        print("[WARNING] Could not load model on startup")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Check API health status.
    
    Returns:
        Health status including model and database status
    """
    model_loaded = _model_cache is not None
    db_connected = check_database()
    
    if model_loaded and db_connected:
        status = "ok"
        message = "All systems operational"
    elif model_loaded or db_connected:
        status = "degraded"
        message = "Some components unavailable"
    else:
        status = "down"
        message = "Critical components unavailable"
    
    return HealthResponse(
        status=status,
        timestamp=datetime.utcnow().isoformat(),
        model_loaded=model_loaded,
        database_connected=db_connected,
        message=message
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Make a PM2.5 prediction based on input features.
    
    Args:
        request: Prediction request with features
        
    Returns:
        Prediction result with confidence and model version
    """
    global _model_cache
    
    # Load model if not cached
    if _model_cache is None:
        _model_cache = load_model()
    
    if _model_cache is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare features in correct order
        features = [
            [
                request.latitude,
                request.longitude,
                request.hour,
                request.day_of_week,
                request.value_normalized,
                request.city_encoded,
                request.parameter_encoded
            ]
        ]
        
        # Make prediction
        prediction = _model_cache.predict(features)[0]
        
        # Determine confidence based on value range
        if 0 <= prediction <= 50:
            confidence = "high"
        elif 50 < prediction <= 150:
            confidence = "medium"
        else:
            confidence = "low"
        
        return PredictionResponse(
            predicted_pm25=float(prediction),
            confidence=confidence,
            model_version=_model_version or "unknown",
            prediction_timestamp=datetime.utcnow().isoformat()
        )
    
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/drift-status", response_model=DriftReport)
async def get_drift_status() -> DriftReport:
    """
    Get the latest drift detection report.
    
    Returns:
        Latest drift report from database or default if none exists
    """
    try:
        conn = get_db_connection()
        if not conn:
            raise HTTPException(status_code=503, detail="Database unavailable")
        
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS drift_reports (
            id SERIAL PRIMARY KEY,
            report_timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            reference_samples INT,
            current_samples INT,
            drift_detected BOOLEAN,
            drift_score FLOAT,
            value_drift_detected BOOLEAN,
            value_drift_score FLOAT,
            report_json JSONB
        );
        """
        cursor.execute(create_table_sql)
        conn.commit()
        
        query = """
        SELECT id, drift_detected, drift_score, reference_samples, 
               current_samples, report_timestamp
        FROM drift_reports
        ORDER BY report_timestamp DESC
        LIMIT 1
        """
        
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if result:
            return DriftReport(
                report_id=result[0],
                drift_detected=result[1],
                drift_score=float(result[2]) if result[2] else 0.0,
                reference_samples=result[3],
                current_samples=result[4],
                report_timestamp=result[5].isoformat() if result[5] else ""
            )
        else:
            # Return default response if no drift reports yet
            return DriftReport(
                report_id=0,
                drift_detected=False,
                drift_score=0.0,
                reference_samples=0,
                current_samples=0,
                report_timestamp=datetime.utcnow().isoformat()
            )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Failed to get drift status: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve drift status")


@app.get("/model-info", response_model=ModelInfo)
async def get_model_info() -> ModelInfo:
    """
    Get information about the current model in production.
    
    Returns:
        Model metadata from MLflow
    """
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        
        # Get latest model versions (stages deprecated in new MLflow)
        model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        
        if model_versions:
            # Get the latest version
            latest_version = max(model_versions, key=lambda v: int(v.version))
            
            return ModelInfo(
                model_name=MODEL_NAME,
                model_version=str(latest_version.version),
                stage=latest_version.current_stage or "Production",
                created_at=datetime.fromtimestamp(
                    latest_version.creation_timestamp / 1000
                ).isoformat() if latest_version.creation_timestamp else None,
                metrics=None
            )
        else:
            raise HTTPException(status_code=404, detail="No model versions found")
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model info")


@app.get("/metrics/predictions")
async def get_prediction_metrics(hours: int = 24) -> Dict:
    """
    Get prediction metrics for the past N hours.
    
    Args:
        hours: Number of hours to look back
        
    Returns:
        Prediction statistics
    """
    try:
        conn = get_db_connection()
        if not conn:
            raise HTTPException(status_code=503, detail="Database unavailable")
        
        cursor = conn.cursor()
        
        query = f"""
        SELECT COUNT(*), AVG(value), MAX(value), MIN(value), STDDEV(value)
        FROM air_quality_readings
        WHERE timestamp >= NOW() - INTERVAL '{hours} hours'
        """
        
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        return {
            "period_hours": hours,
            "total_predictions": result[0] if result[0] else 0,
            "average_pm25": float(result[1]) if result[1] else 0.0,
            "max_pm25": float(result[2]) if result[2] else 0.0,
            "min_pm25": float(result[3]) if result[3] else 0.0,
            "std_pm25": float(result[4]) if result[4] else 0.0,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Failed to get prediction metrics: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve metrics")


@app.get("/")
async def root():
    """
    Root endpoint - provides API information.
    """
    return {
        "name": "Air Quality Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "drift_status": "/drift-status",
            "model_info": "/model-info",
            "metrics": "/metrics/predictions",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    print("[INFO] Starting FastAPI server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
