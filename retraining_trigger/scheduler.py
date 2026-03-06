"""
Retraining Trigger Module

Uses APScheduler to check for data drift every 6 hours.
If drift is detected, automatically triggers model retraining.
Logs all retraining events to PostgreSQL.
"""

import os
import sys
import subprocess
import json
from datetime import datetime
from typing import Optional

import psycopg2
from psycopg2 import Error, sql
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
CHECK_INTERVAL_HOURS = 6  # Check for drift every 6 hours


def get_db_connection():
    """
    Connect to PostgreSQL using DATABASE_URL.
    
    Returns:
        psycopg2 connection object
    """
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL environment variable not set")
    
    try:
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Error as e:
        print(f"[ERROR] Failed to connect to PostgreSQL: {e}")
        raise


def create_retraining_logs_table(conn) -> bool:
    """
    Create retraining_logs table if it doesn't exist.
    
    Args:
        conn: PostgreSQL connection object
        
    Returns:
        True if success, False otherwise
    """
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS retraining_logs (
        id SERIAL PRIMARY KEY,
        check_timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
        drift_detected BOOLEAN,
        drift_score FLOAT,
        retraining_triggered BOOLEAN,
        retraining_started_at TIMESTAMP WITH TIME ZONE,
        retraining_completed_at TIMESTAMP WITH TIME ZONE,
        retraining_status VARCHAR(50),
        model_version VARCHAR(50),
        test_rmse FLOAT,
        test_r2 FLOAT,
        error_message TEXT,
        log_details JSONB,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE INDEX IF NOT EXISTS idx_retraining_timestamp 
        ON retraining_logs(check_timestamp);
    CREATE INDEX IF NOT EXISTS idx_retraining_triggered 
        ON retraining_logs(retraining_triggered);
    CREATE INDEX IF NOT EXISTS idx_retraining_status 
        ON retraining_logs(retraining_status);
    """
    
    try:
        cursor = conn.cursor()
        cursor.execute(create_table_sql)
        conn.commit()
        cursor.close()
        print("[SUCCESS] Table retraining_logs ready")
        return True
    except Error as e:
        print(f"[ERROR] Failed to create table: {e}")
        conn.rollback()
        return False


def get_latest_drift_status() -> Optional[dict]:
    """
    Get the latest drift detection report from PostgreSQL.
    
    Returns:
        Dictionary with latest drift status or None
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        query = """
        SELECT drift_detected, drift_score, report_timestamp
        FROM drift_reports
        ORDER BY report_timestamp DESC
        LIMIT 1
        """
        
        cursor.execute(query)
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if result:
            return {
                'drift_detected': result[0],
                'drift_score': result[1],
                'report_timestamp': result[2]
            }
        return None
    
    except Error as e:
        print(f"[ERROR] Failed to get latest drift status: {e}")
        return None


def log_retraining_check(check_timestamp: datetime, drift_detected: bool,
                        drift_score: float, retraining_triggered: bool,
                        error_message: Optional[str] = None) -> bool:
    """
    Log drift check and retraining decision to PostgreSQL.
    
    Args:
        check_timestamp: When the check occurred
        drift_detected: Whether drift was detected
        drift_score: Drift score from report
        retraining_triggered: Whether retraining was triggered
        error_message: Optional error message
        
    Returns:
        True if success, False otherwise
    """
    insert_sql = sql.SQL("""
    INSERT INTO retraining_logs
    (check_timestamp, drift_detected, drift_score, retraining_triggered, error_message)
    VALUES (%s, %s, %s, %s, %s)
    """)
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        values = (
            check_timestamp,
            drift_detected,
            drift_score,
            retraining_triggered,
            error_message
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to log retraining check: {e}")
        return False


def run_model_training() -> Optional[dict]:
    """
    Execute the model training script.
    
    Returns:
        Dictionary with training results or None if failed
    """
    print("[INFO] Triggering model retraining...")
    
    try:
        # Get the path to train.py
        script_path = os.path.join(
            os.path.dirname(__file__),
            '..',
            'model_training',
            'train.py'
        )
        
        if not os.path.exists(script_path):
            print(f"[ERROR] Training script not found: {script_path}")
            return None
        
        print(f"[INFO] Running: {script_path}")
        
        # Run training script
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if result.returncode == 0:
            print("[SUCCESS] Model training completed successfully")
            return {
                'status': 'success',
                'output': result.stdout,
                'return_code': result.returncode
            }
        else:
            print(f"[ERROR] Model training failed with code {result.returncode}")
            print(f"[ERROR] stderr: {result.stderr}")
            return {
                'status': 'failed',
                'error': result.stderr,
                'return_code': result.returncode
            }
    
    except subprocess.TimeoutExpired:
        print("[ERROR] Model training timed out")
        return {
            'status': 'timeout',
            'error': 'Training exceeded 1 hour timeout'
        }
    except Exception as e:
        print(f"[ERROR] Unexpected error running training: {e}")
        return {
            'status': 'error',
            'error': str(e)
        }


def update_retraining_log(log_id: int, status: str, started_at: datetime,
                         completed_at: datetime, test_rmse: Optional[float] = None,
                         test_r2: Optional[float] = None,
                         error_message: Optional[str] = None) -> bool:
    """
    Update retraining log with completion status.
    
    Args:
        log_id: ID of the log entry
        status: Status string (success, failed, timeout)
        started_at: When retraining started
        completed_at: When retraining completed
        test_rmse: Test RMSE score if successful
        test_r2: Test R² score if successful
        error_message: Error message if failed
        
    Returns:
        True if success, False otherwise
    """
    update_sql = sql.SQL("""
    UPDATE retraining_logs
    SET retraining_status = %s,
        retraining_started_at = %s,
        retraining_completed_at = %s,
        test_rmse = %s,
        test_r2 = %s,
        error_message = %s
    WHERE id = %s
    """)
    
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        values = (
            status,
            started_at,
            completed_at,
            test_rmse,
            test_r2,
            error_message,
            log_id
        )
        
        cursor.execute(update_sql, values)
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to update retraining log: {e}")
        return False


def drift_check_job():
    """
    Scheduled job that checks for drift and triggers retraining if needed.
    
    This function is called every CHECK_INTERVAL_HOURS hours.
    """
    print("\n" + "=" * 80)
    check_time = datetime.utcnow()
    print(f"[SCHEDULED JOB] Drift Check - {check_time.isoformat()}")
    print("=" * 80)
    
    # Get latest drift status
    drift_status = get_latest_drift_status()
    
    if drift_status is None:
        print("[WARNING] No drift report found, skipping retraining trigger")
        log_retraining_check(check_time, False, 0.0, False,
                           "No drift report available")
        return
    
    drift_detected = drift_status['drift_detected']
    drift_score = drift_status['drift_score']
    
    print(f"[INFO] Latest drift status:")
    print(f"  - Drift Detected: {drift_detected}")
    print(f"  - Drift Score: {drift_score:.4f}")
    print(f"  - Report Time: {drift_status['report_timestamp']}")
    
    retraining_triggered = False
    error_msg = None
    
    if drift_detected:
        print("\n[ALERT] DRIFT DETECTED - Triggering automatic retraining...")
        
        retraining_triggered = True
        training_start = datetime.utcnow()
        
        # Run training
        training_result = run_model_training()
        
        training_end = datetime.utcnow()
        
        if training_result and training_result['status'] == 'success':
            print("\n[SUCCESS] Automatic retraining completed successfully")
            update_retraining_log(
                log_id=None,  # Will set up below with proper logging
                status='success',
                started_at=training_start,
                completed_at=training_end,
                error_message=None
            )
        else:
            error_msg = training_result.get('error', 'Unknown error') if training_result else 'Training returned None'
            print(f"\n[ERROR] Automatic retraining failed: {error_msg}")
    else:
        print("\n[INFO] No drift detected. Model remains in production.")
    
    # Log the check
    log_retraining_check(check_time, drift_detected, drift_score,
                        retraining_triggered, error_msg)
    
    print("=" * 80)


def run_scheduler():
    """
    Start the APScheduler background scheduler.
    
    Runs drift check every CHECK_INTERVAL_HOURS hours.
    """
    print("[INFO] Starting Retraining Trigger Scheduler")
    print(f"[INFO] Drift check interval: {CHECK_INTERVAL_HOURS} hours")
    print()
    
    # Connect to database
    try:
        conn = get_db_connection()
        print("[SUCCESS] Connected to PostgreSQL!")
    except Exception as e:
        print(f"[CRITICAL] Failed to connect to database: {e}")
        return
    
    # Create retraining logs table
    if not create_retraining_logs_table(conn):
        print("[WARNING] Failed to create retraining_logs table")
    
    conn.close()
    
    # Create and configure scheduler
    scheduler = BackgroundScheduler()
    
    # Add job to run drift check every 6 hours
    scheduler.add_job(
        func=drift_check_job,
        trigger=IntervalTrigger(hours=CHECK_INTERVAL_HOURS),
        id='drift_check_job',
        name='Drift Check and Retraining Trigger',
        replace_existing=True,
        coalesce=True,
        max_instances=1
    )
    
    # Also run immediately on startup
    print("[INFO] Running initial drift check...")
    drift_check_job()
    
    # Start scheduler
    scheduler.start()
    
    print(f"\n[SUCCESS] Scheduler started!")
    print(f"[INFO] Next drift check in {CHECK_INTERVAL_HOURS} hours")
    
    try:
        # Keep the scheduler running
        while True:
            import time
            time.sleep(60)
    
    except KeyboardInterrupt:
        print("\n[INFO] Scheduler stopped by user")
    except Exception as e:
        print(f"[ERROR] Scheduler error: {e}")
    finally:
        scheduler.shutdown()
        print("[INFO] Scheduler shut down")


if __name__ == "__main__":
    run_scheduler()
