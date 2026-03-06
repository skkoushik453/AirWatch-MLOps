"""
Model Training Module

Loads data from PostgreSQL, trains XGBoost model with GPU acceleration,
and logs metrics and model to MLflow.
"""

import os
from datetime import datetime, timedelta
from typing import Tuple, Optional

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import psycopg2
from psycopg2 import Error
import mlflow
import mlflow.xgboost
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
MODEL_NAME = os.getenv("MODEL_NAME", "air_quality_model")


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


def load_training_data(days: int = 7) -> Optional[pd.DataFrame]:
    """
    Load training data from PostgreSQL.
    
    Args:
        days: Number of days of historical data to load
        
    Returns:
        DataFrame with training data or None if load fails
    """
    try:
        conn = get_db_connection()
        
        # Query data from past N days
        query = f"""
        SELECT 
            value,
            latitude,
            longitude,
            hour,
            day_of_week,
            value_normalized,
            city_encoded,
            parameter_encoded
        FROM air_quality_readings
        WHERE timestamp >= NOW() - INTERVAL '{days} days'
        AND value IS NOT NULL
        AND value_normalized IS NOT NULL
        AND city_encoded IS NOT NULL
        AND parameter_encoded IS NOT NULL
        ORDER BY timestamp DESC
        """
        
        df = pd.read_sql(query, conn)
        conn.close()
        
        print(f"[SUCCESS] Loaded {len(df)} training samples from PostgreSQL")
        return df
    
    except Error as e:
        print(f"[ERROR] Failed to load training data: {e}")
        return None
    except Exception as e:
        print(f"[ERROR] Unexpected error loading data: {e}")
        return None


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix X and target variable y.
    
    Args:
        df: Raw dataframe from database
        
    Returns:
        Tuple of (X features, y target)
    """
    # Target variable is 'value' (PM2.5)
    y = df['value'].copy()
    
    # Features - exclude target
    X = df.drop('value', axis=1)
    
    # Handle missing values
    X = X.fillna(X.mean(numeric_only=True))
    
    print(f"[INFO] Features shape: {X.shape}")
    print(f"[INFO] Target shape: {y.shape}")
    print(f"[INFO] Feature columns: {list(X.columns)}")
    
    return X, y


def train_xgboost_model(X_train, X_test, y_train, y_test) -> Tuple[xgb.XGBRegressor, dict]:
    """
    Train XGBoost model with CPU or GPU acceleration.
    
    Args:
        X_train, X_test: Feature matrices
        y_train, y_test: Target variables
        
    Returns:
        Tuple of (trained model, metrics dictionary)
    """
    print("\n[INFO] Starting XGBoost training...")
    
    # XGBoost parameters optimized for GPU and this problem
    params = {
        'objective': 'reg:squarederror',
        'tree_method': 'hist',  # 'hist' works with device='cuda' for GPU acceleration
        'device': 'cuda',  # Use 'cuda' for GPU acceleration (gpu_hist not available in this version)
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_estimators': 200,
        'early_stopping_rounds': 20,
        'verbosity': 1
    }
    
    try:
        # Initialize model
        model = xgb.XGBRegressor(**params)
        
        print(f"[INFO] Using device: {params['device']}")
        print(f"[INFO] Tree method: {params['tree_method']}")
        
        # Train with early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        print("[SUCCESS] Model training completed!")
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
        }
        
        return model, metrics
    
    except Exception as e:
        print(f"[ERROR] Failed to train XGBoost model: {e}")
        return None, None


def log_to_mlflow(model: xgb.XGBRegressor, metrics: dict, params: dict):
    """
    Log model, parameters, and metrics to MLflow.
    
    Args:
        model: Trained XGBoost model
        metrics: Dictionary of metrics
        params: Dictionary of parameters
    """
    try:
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("air_quality_prediction")
        
        # Start MLflow run
        with mlflow.start_run() as run:
            # Log parameters
            mlflow.log_params({
                'tree_method': params.get('tree_method', 'gpu_hist'),
                'device': params.get('device', 'cuda'),
                'max_depth': params.get('max_depth', 6),
                'learning_rate': params.get('learning_rate', 0.1),
                'n_estimators': params.get('n_estimators', 200),
                'training_samples': params.get('training_samples', 0),
            })
            
            # Log metrics
            mlflow.log_metrics({
                'train_rmse': metrics['train_rmse'],
                'test_rmse': metrics['test_rmse'],
                'train_mae': metrics['train_mae'],
                'test_mae': metrics['test_mae'],
                'train_r2': metrics['train_r2'],
                'test_r2': metrics['test_r2'],
            })
            
            # Log model
            mlflow.xgboost.log_model(
                model,
                "model",
                registered_model_name=MODEL_NAME
            )
            
            print(f"[SUCCESS] Logged run to MLflow: {run.info.run_id}")
            return run.info.run_id
    
    except Exception as e:
        print(f"[ERROR] Failed to log to MLflow: {e}")
        return None


def register_model_in_registry(run_id: str, stage: str = "Production"):
    """
    Register or update model in MLflow Model Registry.
    Stages are deprecated in newer MLflow, model is auto-registered during training.
    
    Args:
        run_id: MLflow run ID
        stage: Model stage (deprecated - kept for backward compatibility)
    """
    try:
        # Stages are deprecated in MLflow 2.9+
        # Model is already registered during training
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        
        # Get all model versions
        model_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        
        if model_versions:
            latest_version = max(model_versions, key=lambda v: int(v.version))
            print(f"[INFO] Latest model version: {latest_version.version}")
            print(f"[SUCCESS] Model is registered and ready to serve")
        else:
            print("[WARNING] No model versions found")
    
    except Exception as e:
        print(f"[WARNING] Could not verify model registration: {e}")


def print_training_summary(metrics: dict):
    """
    Print a summary of training results.
    
    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Train RMSE:  {metrics['train_rmse']:.4f}")
    print(f"Test RMSE:   {metrics['test_rmse']:.4f}")
    print(f"Train MAE:   {metrics['train_mae']:.4f}")
    print(f"Test MAE:    {metrics['test_mae']:.4f}")
    print(f"Train R²:    {metrics['train_r2']:.4f}")
    print(f"Test R²:     {metrics['test_r2']:.4f}")
    print("=" * 80)


def train():
    """
    Main training function.
    
    Orchestrates loading data, training model, and logging to MLflow.
    """
    print(f"[INFO] Starting Model Training Pipeline")
    print(f"[INFO] Model Name: {MODEL_NAME}")
    print(f"[INFO] MLflow Tracking URI: {MLFLOW_TRACKING_URI}")
    print()
    
    # Load data
    df = load_training_data(days=7)
    if df is None or len(df) == 0:
        print("[ERROR] Failed to load training data or insufficient data")
        return
    
    print(f"[INFO] Loaded {len(df)} samples")
    
    # Check if we have enough data
    if len(df) < 100:
        print("[WARNING] Very small dataset, training may not be reliable")
    
    # Prepare features and target
    X, y = prepare_features_and_target(df)
    
    # Check for sufficient data
    if len(X) < 20:
        print("[ERROR] Insufficient data for training")
        return
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    
    print(f"\n[INFO] Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train model
    model, metrics = train_xgboost_model(X_train, X_test, y_train, y_test)
    
    if model is None:
        print("[ERROR] Failed to train model")
        return
    
    # Print results
    print_training_summary(metrics)
    
    # Log to MLflow
    params = {
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 200,
        'training_samples': len(X_train),
    }
    
    run_id = log_to_mlflow(model, metrics, params)
    
    if run_id:
        # Register in model registry
        register_model_in_registry(run_id, stage="Production")
    
    print("\n[SUCCESS] Training pipeline completed!")


if __name__ == "__main__":
    train()
