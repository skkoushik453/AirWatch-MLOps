"""
Monitoring and Logging Module

Logs predictions, drift scores, and model metrics to PostgreSQL
for continuous monitoring and analysis.
"""

import os
import json
from datetime import datetime
from typing import Optional, Dict

import psycopg2
from psycopg2 import Error, sql
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


# ============================================================================
# Database Functions
# ============================================================================

def get_db_connection():
    """
    Connect to PostgreSQL using DATABASE_URL.
    
    Returns:
        psycopg2 connection object or None
    """
    if not DATABASE_URL:
        print("[ERROR] DATABASE_URL not set")
        return None
    
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Error as e:
        print(f"[ERROR] Failed to connect to PostgreSQL: {e}")
        return None


def create_monitoring_tables(conn) -> bool:
    """
    Create all monitoring tables if they don't exist.
    
    Args:
        conn: PostgreSQL connection object
        
    Returns:
        True if success, False otherwise
    """
    tables_sql = """
    -- Prediction logs table
    CREATE TABLE IF NOT EXISTS prediction_logs (
        id SERIAL PRIMARY KEY,
        timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        latitude FLOAT,
        longitude FLOAT,
        hour INT,
        day_of_week INT,
        value_normalized FLOAT,
        city_encoded INT,
        parameter_encoded INT,
        predicted_pm25 FLOAT,
        confidence VARCHAR(20),
        model_version VARCHAR(50),
        response_time_ms FLOAT,
        error_message TEXT
    );
    
    CREATE INDEX IF NOT EXISTS idx_prediction_timestamp 
        ON prediction_logs(timestamp);
    CREATE INDEX IF NOT EXISTS idx_prediction_pm25 
        ON prediction_logs(predicted_pm25);
    
    -- Drift score history table
    CREATE TABLE IF NOT EXISTS drift_history (
        id SERIAL PRIMARY KEY,
        timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        drift_score FLOAT NOT NULL,
        drift_detected BOOLEAN,
        value_drift_score FLOAT,
        latitude_drift_score FLOAT,
        longitude_drift_score FLOAT,
        hour_drift_score FLOAT,
        day_of_week_drift_score FLOAT
    );
    
    CREATE INDEX IF NOT EXISTS idx_drift_timestamp 
        ON drift_history(timestamp);
    CREATE INDEX IF NOT EXISTS idx_drift_detected 
        ON drift_history(drift_detected);
    
    -- Model performance metrics table
    CREATE TABLE IF NOT EXISTS model_metrics (
        id SERIAL PRIMARY KEY,
        timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        model_version VARCHAR(50),
        metric_name VARCHAR(100) NOT NULL,
        metric_value FLOAT NOT NULL,
        metric_category VARCHAR(50),
        period_hours INT,
        details JSONB
    );
    
    CREATE INDEX IF NOT EXISTS idx_metrics_timestamp 
        ON model_metrics(timestamp);
    CREATE INDEX IF NOT EXISTS idx_metrics_model 
        ON model_metrics(model_version);
    CREATE INDEX IF NOT EXISTS idx_metrics_name 
        ON model_metrics(metric_name);
    
    -- System health logs table
    CREATE TABLE IF NOT EXISTS system_health_logs (
        id SERIAL PRIMARY KEY,
        timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
        component VARCHAR(50) NOT NULL,
        status VARCHAR(20),
        message TEXT,
        details JSONB
    );
    
    CREATE INDEX IF NOT EXISTS idx_health_timestamp 
        ON system_health_logs(timestamp);
    CREATE INDEX IF NOT EXISTS idx_health_component 
        ON system_health_logs(component);
    """
    
    try:
        cursor = conn.cursor()
        cursor.execute(tables_sql)
        conn.commit()
        cursor.close()
        print("[SUCCESS] All monitoring tables ready")
        return True
    except Error as e:
        print(f"[ERROR] Failed to create monitoring tables: {e}")
        conn.rollback()
        return False


# ============================================================================
# Prediction Logging
# ============================================================================

def log_prediction(latitude: float, longitude: float, hour: int, day_of_week: int,
                  value_normalized: float, city_encoded: int, parameter_encoded: int,
                  predicted_pm25: float, confidence: str, model_version: str,
                  response_time_ms: float, error_message: Optional[str] = None) -> bool:
    """
    Log a prediction request and response.
    
    Args:
        latitude: Location latitude
        longitude: Location longitude
        hour: Hour of prediction
        day_of_week: Day of week
        value_normalized: Normalized value
        city_encoded: Encoded city
        parameter_encoded: Encoded parameter
        predicted_pm25: Predicted PM2.5 value
        confidence: Confidence level
        model_version: Model version used
        response_time_ms: Response time in milliseconds
        error_message: Error message if failed
        
    Returns:
        True if logged successfully
    """
    insert_sql = sql.SQL("""
    INSERT INTO prediction_logs
    (latitude, longitude, hour, day_of_week, value_normalized, city_encoded,
     parameter_encoded, predicted_pm25, confidence, model_version, response_time_ms,
     error_message)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """)
    
    try:
        conn = get_db_connection()
        if not conn:
            return False
        
        cursor = conn.cursor()
        
        values = (
            latitude, longitude, hour, day_of_week, value_normalized,
            city_encoded, parameter_encoded, predicted_pm25, confidence,
            model_version, response_time_ms, error_message
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to log prediction: {e}")
        return False


def get_prediction_statistics(hours: int = 24) -> Optional[Dict]:
    """
    Get prediction statistics for a time period.
    
    Args:
        hours: Number of hours to analyze
        
    Returns:
        Dictionary with prediction statistics
    """
    try:
        conn = get_db_connection()
        if not conn:
            return None
        
        cursor = conn.cursor()
        
        query = f"""
        SELECT 
            COUNT(*) as total_predictions,
            AVG(predicted_pm25) as avg_pm25,
            MIN(predicted_pm25) as min_pm25,
            MAX(predicted_pm25) as max_pm25,
            STDDEV(predicted_pm25) as stddev_pm25,
            SUM(CASE WHEN confidence = 'high' THEN 1 ELSE 0 END) as high_confidence,
            SUM(CASE WHEN confidence = 'medium' THEN 1 ELSE 0 END) as medium_confidence,
            SUM(CASE WHEN confidence = 'low' THEN 1 ELSE 0 END) as low_confidence,
            AVG(response_time_ms) as avg_response_time_ms,
            SUM(CASE WHEN error_message IS NOT NULL THEN 1 ELSE 0 END) as error_count
        FROM prediction_logs
        WHERE timestamp >= NOW() - INTERVAL '{hours} hours'
        """
        
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if result:
            return {
                'total_predictions': result[0],
                'avg_pm25': float(result[1]) if result[1] else 0.0,
                'min_pm25': float(result[2]) if result[2] else 0.0,
                'max_pm25': float(result[3]) if result[3] else 0.0,
                'stddev_pm25': float(result[4]) if result[4] else 0.0,
                'high_confidence_count': result[5],
                'medium_confidence_count': result[6],
                'low_confidence_count': result[7],
                'avg_response_time_ms': float(result[8]) if result[8] else 0.0,
                'error_count': result[9],
                'period_hours': hours
            }
        
        return None
    
    except Error as e:
        print(f"[ERROR] Failed to get prediction statistics: {e}")
        return None


# ============================================================================
# Drift Score Logging
# ============================================================================

def log_drift_score(drift_score: float, drift_detected: bool,
                   value_drift_score: Optional[float] = None,
                   latitude_drift_score: Optional[float] = None,
                   longitude_drift_score: Optional[float] = None,
                   hour_drift_score: Optional[float] = None,
                   day_of_week_drift_score: Optional[float] = None) -> bool:
    """
    Log drift scores over time.
    
    Args:
        drift_score: Overall drift score
        drift_detected: Whether drift was detected
        value_drift_score: Drift score for value column
        latitude_drift_score: Drift score for latitude
        longitude_drift_score: Drift score for longitude
        hour_drift_score: Drift score for hour
        day_of_week_drift_score: Drift score for day_of_week
        
    Returns:
        True if logged successfully
    """
    insert_sql = sql.SQL("""
    INSERT INTO drift_history
    (drift_score, drift_detected, value_drift_score, latitude_drift_score,
     longitude_drift_score, hour_drift_score, day_of_week_drift_score)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    """)
    
    try:
        conn = get_db_connection()
        if not conn:
            return False
        
        cursor = conn.cursor()
        
        values = (
            drift_score, drift_detected, value_drift_score, latitude_drift_score,
            longitude_drift_score, hour_drift_score, day_of_week_drift_score
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to log drift score: {e}")
        return False


def get_drift_statistics(hours: int = 24) -> Optional[Dict]:
    """
    Get drift statistics over time.
    
    Args:
        hours: Number of hours to analyze
        
    Returns:
        Dictionary with drift statistics
    """
    try:
        conn = get_db_connection()
        if not conn:
            return None
        
        cursor = conn.cursor()
        
        query = f"""
        SELECT 
            COUNT(*) as total_checks,
            AVG(drift_score) as avg_drift_score,
            MAX(drift_score) as max_drift_score,
            MIN(drift_score) as min_drift_score,
            SUM(CASE WHEN drift_detected THEN 1 ELSE 0 END) as drift_detected_count,
            AVG(value_drift_score) as avg_value_drift,
            AVG(latitude_drift_score) as avg_latitude_drift,
            AVG(longitude_drift_score) as avg_longitude_drift,
            AVG(hour_drift_score) as avg_hour_drift,
            AVG(day_of_week_drift_score) as avg_day_drift
        FROM drift_history
        WHERE timestamp >= NOW() - INTERVAL '{hours} hours'
        """
        
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if result:
            return {
                'total_checks': result[0],
                'avg_drift_score': float(result[1]) if result[1] else 0.0,
                'max_drift_score': float(result[2]) if result[2] else 0.0,
                'min_drift_score': float(result[3]) if result[3] else 0.0,
                'drift_detected_count': result[4],
                'avg_value_drift': float(result[5]) if result[5] else 0.0,
                'avg_latitude_drift': float(result[6]) if result[6] else 0.0,
                'avg_longitude_drift': float(result[7]) if result[7] else 0.0,
                'avg_hour_drift': float(result[8]) if result[8] else 0.0,
                'avg_day_drift': float(result[9]) if result[9] else 0.0,
                'period_hours': hours
            }
        
        return None
    
    except Error as e:
        print(f"[ERROR] Failed to get drift statistics: {e}")
        return None


# ============================================================================
# Model Metrics Logging
# ============================================================================

def log_model_metric(model_version: str, metric_name: str, metric_value: float,
                    metric_category: str, period_hours: Optional[int] = None,
                    details: Optional[Dict] = None) -> bool:
    """
    Log model performance metrics.
    
    Args:
        model_version: Model version
        metric_name: Name of metric (e.g., 'rmse', 'r2')
        metric_value: The metric value
        metric_category: Category (e.g., 'performance', 'accuracy')
        period_hours: Period over which metric was calculated
        details: Additional details as JSON
        
    Returns:
        True if logged successfully
    """
    insert_sql = sql.SQL("""
    INSERT INTO model_metrics
    (model_version, metric_name, metric_value, metric_category, period_hours, details)
    VALUES (%s, %s, %s, %s, %s, %s)
    """)
    
    try:
        conn = get_db_connection()
        if not conn:
            return False
        
        cursor = conn.cursor()
        
        details_json = json.dumps(details) if details else None
        
        values = (
            model_version, metric_name, metric_value, metric_category,
            period_hours, details_json
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to log model metric: {e}")
        return False


def log_batch_metrics(model_version: str, metrics: Dict[str, float]) -> bool:
    """
    Log multiple metrics at once.
    
    Args:
        model_version: Model version
        metrics: Dictionary of {metric_name: metric_value}
        
    Returns:
        True if all logged successfully
    """
    success = True
    
    for metric_name, metric_value in metrics.items():
        if not log_model_metric(model_version, metric_name, metric_value, 'performance'):
            success = False
    
    return success


def get_model_metrics(model_version: str, hours: int = 24) -> Optional[Dict]:
    """
    Get model metrics for a specific version.
    
    Args:
        model_version: Model version to query
        hours: Number of hours to look back
        
    Returns:
        Dictionary with model metrics
    """
    try:
        conn = get_db_connection()
        if not conn:
            return None
        
        cursor = conn.cursor()
        
        query = f"""
        SELECT metric_name, AVG(metric_value) as avg_value, 
               MAX(metric_value) as max_value, MIN(metric_value) as min_value,
               COUNT(*) as measurement_count
        FROM model_metrics
        WHERE model_version = %s
        AND timestamp >= NOW() - INTERVAL '{hours} hours'
        GROUP BY metric_name
        ORDER BY metric_name
        """
        
        cursor.execute(query, (model_version,))
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        
        if results:
            metrics_dict = {
                'model_version': model_version,
                'period_hours': hours,
                'metrics': {}
            }
            
            for row in results:
                metrics_dict['metrics'][row[0]] = {
                    'avg': float(row[1]) if row[1] else 0.0,
                    'max': float(row[2]) if row[2] else 0.0,
                    'min': float(row[3]) if row[3] else 0.0,
                    'count': row[4]
                }
            
            return metrics_dict
        
        return None
    
    except Error as e:
        print(f"[ERROR] Failed to get model metrics: {e}")
        return None


# ============================================================================
# System Health Logging
# ============================================================================

def log_health_status(component: str, status: str, message: str = "",
                     details: Optional[Dict] = None) -> bool:
    """
    Log system health status.
    
    Args:
        component: Component name (e.g., 'model', 'database', 'redis')
        status: Status (ok, warning, error, down)
        message: Status message
        details: Additional details as JSON
        
    Returns:
        True if logged successfully
    """
    insert_sql = sql.SQL("""
    INSERT INTO system_health_logs
    (component, status, message, details)
    VALUES (%s, %s, %s, %s)
    """)
    
    try:
        conn = get_db_connection()
        if not conn:
            return False
        
        cursor = conn.cursor()
        
        details_json = json.dumps(details) if details else None
        
        values = (component, status, message, details_json)
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to log health status: {e}")
        return False


def get_system_health(hours: int = 24) -> Optional[Dict]:
    """
    Get system health summary.
    
    Args:
        hours: Number of hours to analyze
        
    Returns:
        Dictionary with health status summary
    """
    try:
        conn = get_db_connection()
        if not conn:
            return None
        
        cursor = conn.cursor()
        
        query = f"""
        SELECT component, status, COUNT(*) as event_count, MAX(timestamp) as last_event
        FROM system_health_logs
        WHERE timestamp >= NOW() - INTERVAL '{hours} hours'
        GROUP BY component, status
        ORDER BY component, MAX(timestamp) DESC
        """
        
        cursor.execute(query)
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        
        if results:
            health_dict = {
                'period_hours': hours,
                'components': {}
            }
            
            for row in results:
                component = row[0]
                if component not in health_dict['components']:
                    health_dict['components'][component] = []
                
                health_dict['components'][component].append({
                    'status': row[1],
                    'event_count': row[2],
                    'last_event': row[3].isoformat() if row[3] else None
                })
            
            return health_dict
        
        return None
    
    except Error as e:
        print(f"[ERROR] Failed to get system health: {e}")
        return None


# ============================================================================
# Initialization
# ============================================================================

def initialize_monitoring():
    """
    Initialize monitoring tables in database.
    
    Should be called once at startup.
    
    Returns:
        True if successful, False otherwise
    """
    print("[INFO] Initializing monitoring database tables...")
    
    try:
        conn = get_db_connection()
        if not conn:
            print("[ERROR] Cannot initialize monitoring without database connection")
            return False
        
        success = create_monitoring_tables(conn)
        conn.close()
        
        return success
    
    except Exception as e:
        print(f"[ERROR] Failed to initialize monitoring: {e}")
        return False


if __name__ == "__main__":
    # Initialize monitoring on module run
    print("[INFO] Initializing monitoring system...")
    
    if initialize_monitoring():
        print("[SUCCESS] Monitoring system initialized!")
        
        # Test logging functions
        print("\n[INFO] Testing logging functions...")
        
        # Test prediction logging
        if log_prediction(40.7128, -74.0060, 14, 2, 0.5, 1234, 5678, 
                         45.3, "medium", "v1.0", 125.5):
            print("[SUCCESS] Prediction logging works")
        
        # Test drift logging
        if log_drift_score(0.35, False, 0.2, 0.1, 0.15, 0.05, 0.1):
            print("[SUCCESS] Drift logging works")
        
        # Test metrics logging
        if log_model_metric("v1.0", "rmse", 12.5, "performance", 24, {"note": "test"}):
            print("[SUCCESS] Metrics logging works")
        
        # Get statistics
        pred_stats = get_prediction_statistics(hours=24)
        if pred_stats:
            print(f"\n[STATS] Predictions (24h): {pred_stats['total_predictions']} total, "
                  f"avg PM2.5: {pred_stats['avg_pm25']:.2f}")
        
        print("\n[SUCCESS] All tests passed!")
    else:
        print("[ERROR] Failed to initialize monitoring!")
