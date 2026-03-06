"""
Drift Detection Module

Uses Evidently AI to detect data drift between reference (training) and current datasets.
Saves drift reports to PostgreSQL.
"""

import os
import json
from datetime import datetime, timedelta
from typing import Tuple, Optional

import pandas as pd
import psycopg2
from psycopg2 import Error, sql
from evidently.test_suite import TestSuite
from evidently.tests import *
from evidently.report import Report
from evidently.metrics import *
import numpy as np
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
DRIFT_THRESHOLD = 0.5  # Threshold for detecting drift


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


def create_drift_reports_table(conn) -> bool:
    """
    Create drift_reports table if it doesn't exist.
    
    Args:
        conn: PostgreSQL connection object
        
    Returns:
        True if success, False otherwise
    """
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
        latitude_drift_detected BOOLEAN,
        longitude_drift_detected BOOLEAN,
        hour_drift_detected BOOLEAN,
        day_of_week_drift_detected BOOLEAN,
        report_json JSONB,
        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
    );
    
    CREATE INDEX IF NOT EXISTS idx_drift_timestamp ON drift_reports(report_timestamp);
    CREATE INDEX IF NOT EXISTS idx_drift_detected ON drift_reports(drift_detected);
    """
    
    try:
        cursor = conn.cursor()
        cursor.execute(create_table_sql)
        conn.commit()
        cursor.close()
        print("[SUCCESS] Table drift_reports ready")
        return True
    except Error as e:
        print(f"[ERROR] Failed to create table: {e}")
        conn.rollback()
        return False


def load_reference_dataset(days: int = 30) -> Optional[pd.DataFrame]:
    """
    Load reference dataset (training data from earlier period).
    
    Args:
        days: How far back to look for reference data
        
    Returns:
        DataFrame with reference data
    """
    try:
        conn = get_db_connection()
        
        query = f"""
        SELECT 
            value,
            latitude,
            longitude,
            hour,
            day_of_week,
            value_normalized,
            city_encoded,
            parameter_encoded,
            timestamp
        FROM air_quality_readings
        WHERE timestamp >= NOW() - INTERVAL '{days} days'
        AND timestamp < NOW() - INTERVAL '7 days'
        AND value IS NOT NULL
        ORDER BY timestamp
        LIMIT 5000
        """
        
        df = pd.read_sql(query, conn)
        conn.close()
        
        if len(df) == 0:
            print("[WARNING] No reference data found")
            return None
        
        print(f"[SUCCESS] Loaded {len(df)} reference samples")
        return df
    
    except Error as e:
        print(f"[ERROR] Failed to load reference data: {e}")
        return None
    except Exception as e:
        print(f"[ERROR] Unexpected error loading reference data: {e}")
        return None


def load_current_dataset(hours: int = 24) -> Optional[pd.DataFrame]:
    """
    Load current dataset (recent incoming data).
    
    Args:
        hours: How many hours of recent data to analyze
        
    Returns:
        DataFrame with current data
    """
    try:
        conn = get_db_connection()
        
        query = f"""
        SELECT 
            value,
            latitude,
            longitude,
            hour,
            day_of_week,
            value_normalized,
            city_encoded,
            parameter_encoded,
            timestamp
        FROM air_quality_readings
        WHERE timestamp >= NOW() - INTERVAL '{hours} hours'
        AND value IS NOT NULL
        ORDER BY timestamp
        LIMIT 5000
        """
        
        df = pd.read_sql(query, conn)
        conn.close()
        
        if len(df) == 0:
            print("[WARNING] No current data found")
            return None
        
        print(f"[SUCCESS] Loaded {len(df)} current samples")
        return df
    
    except Error as e:
        print(f"[ERROR] Failed to load current data: {e}")
        return None
    except Exception as e:
        print(f"[ERROR] Unexpected error loading current data: {e}")
        return None


def prepare_for_evidently(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare dataframe for Evidently analysis.
    
    Args:
        df: Raw dataframe
        
    Returns:
        Cleaned dataframe
    """
    # Ensure numeric types
    numeric_cols = ['value', 'latitude', 'longitude', 'hour', 'day_of_week', 
                   'value_normalized', 'city_encoded', 'parameter_encoded']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Drop rows with NaN values
    df = df.dropna(subset=numeric_cols, how='any')
    
    return df


def detect_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> Tuple[bool, dict]:
    """
    Detect drift using Evidently AI TestSuite.
    
    Args:
        reference_df: Reference dataset
        current_df: Current dataset
        
    Returns:
        Tuple of (drift_detected, detailed_results)
    """
    print("\n[INFO] Running Evidently AI Drift Detection...")
    
    try:
        # Prepare data
        reference_df = prepare_for_evidently(reference_df.copy())
        current_df = prepare_for_evidently(current_df.copy())
        
        if len(reference_df) == 0 or len(current_df) == 0:
            print("[ERROR] Insufficient data for drift detection")
            return False, {}
        
        # Define test suite for drift detection
        tests = TestSuite(tests=[
            TestValueMean(column_name='value'),
            TestValueStd(column_name='value'),
            TestColumnDrift(column_name='value'),
            TestColumnDrift(column_name='latitude'),
            TestColumnDrift(column_name='longitude'),
            TestColumnDrift(column_name='hour'),
            TestColumnDrift(column_name='day_of_week'),
            TestShareOfOutliersInColumn(column_name='value'),
        ])
        
        # Run tests
        tests.run(reference_data=reference_df, current_data=current_df)
        
        # Extract results
        results = tests.as_dict()
        
        # Count passed/failed tests
        passed_tests = sum(1 for test in results['tests'] if test['status'] == 'success')
        failed_tests = sum(1 for test in results['tests'] if test['status'] == 'fail')
        total_tests = len(results['tests'])
        
        print(f"[INFO] Test Results: {passed_tests} passed, {failed_tests} failed out of {total_tests}")
        
        # Determine drift
        drift_detected = failed_tests > 0
        
        # Calculate drift score (0-1)
        drift_score = failed_tests / total_tests if total_tests > 0 else 0
        
        print(f"[INFO] Drift Score: {drift_score:.4f}")
        
        # Build detailed results
        detailed_results = {
            'reference_samples': len(reference_df),
            'current_samples': len(current_df),
            'total_tests': total_tests,
            'failed_tests': failed_tests,
            'drift_score': float(drift_score),
            'tests': results['tests']
        }
        
        if drift_detected:
            print("[ALERT] DRIFT DETECTED!")
            # Print failed tests
            for test in results['tests']:
                if test['status'] == 'fail':
                    print(f"  - Failed: {test.get('name', 'Unknown test')}")
        else:
            print("[INFO] No drift detected")
        
        return drift_detected, detailed_results
    
    except Exception as e:
        print(f"[ERROR] Drift detection failed: {e}")
        return False, {'error': str(e)}


def analyze_column_drifts(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    """
    Analyze drift for individual columns.
    
    Args:
        reference_df: Reference dataset
        current_df: Current dataset
        
    Returns:
        Dictionary with column-specific drift info
    """
    column_drifts = {}
    
    columns_to_check = ['value', 'latitude', 'longitude', 'hour', 'day_of_week']
    
    for col in columns_to_check:
        if col in reference_df.columns and col in current_df.columns:
            try:
                ref_mean = reference_df[col].mean()
                curr_mean = current_df[col].mean()
                
                ref_std = reference_df[col].std()
                curr_std = current_df[col].std()
                
                # Simple drift detection: compare means
                mean_shift = abs(curr_mean - ref_mean) / (ref_mean if ref_mean != 0 else 1)
                std_shift = abs(curr_std - ref_std) / (ref_std if ref_std != 0 else 1)
                
                column_drifts[col] = {
                    'drift_detected': mean_shift > 0.1 or std_shift > 0.1,
                    'mean_shift': float(mean_shift),
                    'std_shift': float(std_shift),
                    'ref_mean': float(ref_mean),
                    'curr_mean': float(curr_mean),
                    'ref_std': float(ref_std),
                    'curr_std': float(curr_std),
                }
            except Exception as e:
                print(f"[WARNING] Error analyzing column {col}: {e}")
    
    return column_drifts


def save_drift_report(conn, drift_detected: bool, drift_score: float,
                     column_drifts: dict, detailed_results: dict) -> bool:
    """
    Save drift report to PostgreSQL.
    
    Args:
        conn: PostgreSQL connection
        drift_detected: Whether drift was detected
        drift_score: Overall drift score
        column_drifts: Per-column drift analysis
        detailed_results: Detailed test results
        
    Returns:
        True if success, False otherwise
    """
    insert_sql = sql.SQL("""
    INSERT INTO drift_reports
    (drift_detected, drift_score, value_drift_detected, value_drift_score,
     latitude_drift_detected, longitude_drift_detected, hour_drift_detected,
     day_of_week_drift_detected, reference_samples, current_samples, report_json)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """)
    
    try:
        cursor = conn.cursor()
        
        # Extract column-specific drift info
        value_drift = column_drifts.get('value', {})
        latitude_drift = column_drifts.get('latitude', {})
        longitude_drift = column_drifts.get('longitude', {})
        hour_drift = column_drifts.get('hour', {})
        day_of_week_drift = column_drifts.get('day_of_week', {})
        
        values = (
            drift_detected,
            drift_score,
            value_drift.get('drift_detected', False),
            value_drift.get('mean_shift', 0),
            latitude_drift.get('drift_detected', False),
            longitude_drift.get('drift_detected', False),
            hour_drift.get('drift_detected', False),
            day_of_week_drift.get('drift_detected', False),
            detailed_results.get('reference_samples', 0),
            detailed_results.get('current_samples', 0),
            json.dumps(detailed_results)
        )
        
        cursor.execute(insert_sql, values)
        conn.commit()
        cursor.close()
        
        print("[SUCCESS] Drift report saved to PostgreSQL")
        return True
    
    except Error as e:
        print(f"[ERROR] Failed to save drift report: {e}")
        conn.rollback()
        return False


def detect_drift_pipeline():
    """
    Main drift detection pipeline.
    
    Loads reference and current datasets, runs Evidently AI tests,
    analyzes drift, and saves results to PostgreSQL.
    
    Returns:
        True if drift detected, False otherwise
    """
    print("[INFO] Starting Drift Detection Pipeline")
    print()
    
    # Connect to database
    try:
        conn = get_db_connection()
        print("[SUCCESS] Connected to PostgreSQL!")
    except Exception as e:
        print(f"[CRITICAL] Failed to connect to database: {e}")
        return False
    
    # Create drift reports table
    if not create_drift_reports_table(conn):
        print("[WARNING] Failed to create drift reports table")
    
    # Load datasets
    print("\n[INFO] Loading reference dataset (training data from 7-37 days ago)...")
    reference_df = load_reference_dataset(days=37)
    
    if reference_df is None or len(reference_df) == 0:
        print("[ERROR] Cannot proceed without reference data")
        conn.close()
        return False
    
    print("[INFO] Loading current dataset (data from past 24 hours)...")
    current_df = load_current_dataset(hours=24)
    
    if current_df is None or len(current_df) == 0:
        print("[ERROR] Cannot proceed without current data")
        conn.close()
        return False
    
    # Analyze column drifts
    print("\n[INFO] Analyzing column-level drifts...")
    column_drifts = analyze_column_drifts(reference_df, current_df)
    
    for col, results in column_drifts.items():
        status = "DRIFT" if results['drift_detected'] else "OK"
        print(f"  {col}: {status} (mean shift: {results['mean_shift']:.4f})")
    
    # Run Evidently AI drift detection
    print("\n[INFO] Running Evidently AI Test Suite...")
    drift_detected, detailed_results = detect_drift(reference_df, current_df)
    
    drift_score = detailed_results.get('drift_score', 0)
    
    # Save report
    print("\n[INFO] Saving drift report...")
    save_drift_report(conn, drift_detected, drift_score, column_drifts, detailed_results)
    
    conn.close()
    
    # Summary
    print("\n" + "=" * 80)
    print("DRIFT DETECTION SUMMARY")
    print("=" * 80)
    print(f"Drift Detected: {drift_detected}")
    print(f"Drift Score: {drift_score:.4f}")
    print(f"Reference Samples: {detailed_results.get('reference_samples', 0)}")
    print(f"Current Samples: {detailed_results.get('current_samples', 0)}")
    print("=" * 80)
    
    return drift_detected


if __name__ == "__main__":
    detect_drift_pipeline()
