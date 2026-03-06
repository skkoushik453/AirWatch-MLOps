"""
Quick Verification Script

Tests all pipeline components and reports their status.
Run this to verify everything is properly configured.
"""

import os
import sys
from datetime import datetime

# Color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'

def print_header(text):
    """Print a colored header"""
    print(f"\n{BLUE}{'='*80}")
    print(f"{text}")
    print(f"{'='*80}{RESET}\n")

def print_success(text):
    """Print success message"""
    print(f"{GREEN}✓ {text}{RESET}")

def print_error(text):
    """Print error message"""
    print(f"{RED}✗ {text}{RESET}")

def print_warning(text):
    """Print warning message"""
    print(f"{YELLOW}⚠ {text}{RESET}")

def verify_environment_variables():
    """Verify .env file and variables"""
    print_header("1. ENVIRONMENT VARIABLES")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    required_vars = {
        'DATABASE_URL': 'PostgreSQL connection string',
        'REDIS_URL': 'Redis connection string',
        'MLFLOW_TRACKING_URI': 'MLflow tracking directory',
        'MODEL_NAME': 'Model name for MLflow'
    }
    
    all_set = True
    for var, description in required_vars.items():
        value = os.getenv(var)
        if value:
            # Mask sensitive parts
            if 'PASSWORD' in var or 'URL' in var:
                display_value = value[:20] + "***" if len(value) > 20 else value
            else:
                display_value = value
            print_success(f"{var} = {display_value} ({description})")
        else:
            print_error(f"{var} not set ({description})")
            all_set = False
    
    if not all_set:
        print_warning("Please configure missing variables in .env file")
    
    return all_set

def verify_python_packages():
    """Verify required Python packages"""
    print_header("2. PYTHON PACKAGES")
    
    packages = {
        'redis': 'Redis client',
        'psycopg2': 'PostgreSQL driver',
        'xgboost': 'XGBoost ML library',
        'mlflow': 'MLflow experiment tracking',
        'evidently': 'Drift detection',
        'fastapi': 'Web framework',
        'pandas': 'Data processing',
        'numpy': 'Numerical computing',
        'scikit-learn': 'ML utilities',
        'requests': 'HTTP client',
        'apscheduler': 'Job scheduling',
        'uvicorn': 'ASGI server',
        'pydantic': 'Data validation'
    }
    
    all_installed = True
    for package, description in packages.items():
        try:
            __import__(package)
            print_success(f"{package} installed ({description})")
        except ImportError:
            print_error(f"{package} NOT installed ({description})")
            all_installed = False
    
    if not all_installed:
        print_warning("Install missing packages: pip install -r requirements.txt")
    
    return all_installed

def verify_redis_connection():
    """Verify Redis connection"""
    print_header("3. REDIS CONNECTION")
    
    try:
        import redis
        from dotenv import load_dotenv
        
        load_dotenv()
        redis_url = os.getenv('REDIS_URL', 'redis://localhost:6379')
        
        r = redis.from_url(redis_url, decode_responses=True)
        pong = r.ping()
        
        if pong:
            print_success(f"Connected to Redis: {redis_url}")
            
            # Check for our stream
            stream_length = r.xlen('air_quality_stream')
            print(f"  - Stream 'air_quality_stream' has {stream_length} messages")
            
            return True
    
    except Exception as e:
        print_error(f"Redis connection failed: {e}")
        print_warning("Make sure Redis is running: redis-server")
        return False

def verify_postgresql_connection():
    """Verify PostgreSQL connection"""
    print_header("4. POSTGRESQL CONNECTION")
    
    try:
        import psycopg2
        from dotenv import load_dotenv
        
        load_dotenv()
        database_url = os.getenv('DATABASE_URL')
        
        if not database_url:
            print_error("DATABASE_URL not set in .env")
            return False
        
        conn = psycopg2.connect(database_url)
        cursor = conn.cursor()
        
        # Test query
        cursor.execute("SELECT 1")
        cursor.close()
        conn.close()
        
        print_success(f"Connected to PostgreSQL")
        
        # Check tables
        conn = psycopg2.connect(database_url)
        cursor = conn.cursor()
        
        tables = [
            'air_quality_readings',
            'drift_reports',
            'prediction_logs',
            'retraining_logs',
            'drift_history',
            'model_metrics',
            'system_health_logs'
        ]
        
        cursor.execute("""
            SELECT table_name FROM information_schema.tables 
            WHERE table_schema = 'public'
        """)
        
        existing_tables = [row[0] for row in cursor.fetchall()]
        cursor.close()
        conn.close()
        
        print(f"\n  Database Tables:")
        for table in tables:
            if table in existing_tables:
                # Get row count
                conn = psycopg2.connect(database_url)
                cursor = conn.cursor()
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = cursor.fetchone()[0]
                cursor.close()
                conn.close()
                print(f"  {GREEN}✓{RESET} {table}: {count} rows")
            else:
                print(f"  {YELLOW}⚠{RESET} {table}: not created yet (will auto-create)")
        
        return True
    
    except Exception as e:
        print_error(f"PostgreSQL connection failed: {e}")
        print_warning("Check DATABASE_URL and ensure PostgreSQL is running")
        return False

def verify_mlflow():
    """Verify MLflow setup"""
    print_header("5. MLFLOW SETUP")
    
    try:
        import mlflow
        from dotenv import load_dotenv
        
        load_dotenv()
        mlflow_uri = os.getenv('MLFLOW_TRACKING_URI', './mlruns')
        model_name = os.getenv('MODEL_NAME', 'air_quality_model')
        
        mlflow.set_tracking_uri(mlflow_uri)
        
        print_success(f"MLflow tracking URI: {mlflow_uri}")
        print_success(f"Model name: {model_name}")
        
        # Check if models exist
        client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_uri)
        
        try:
            versions = client.get_latest_versions(model_name)
            if versions:
                print(f"\n  Model Versions:")
                for v in versions:
                    print(f"  - Version {v.version}: {v.stage}")
            else:
                print_warning("No model versions found (train model first)")
        except:
            print_warning("Model registry not initialized yet (train model first)")
        
        return True
    
    except Exception as e:
        print_error(f"MLflow check failed: {e}")
        return False

def verify_gpu():
    """Verify GPU availability for XGBoost"""
    print_header("6. GPU AVAILABILITY")
    
    try:
        import xgboost as xgb
        
        config = xgb.get_config()
        print(f"XGBoost config:\n{config}")
        
        # Try to import CUDA
        try:
            import cupy
            print_success("CUDA available (cupy detected)")
            return True
        except ImportError:
            print_warning("CUDA not available - CPU training will be used")
            print("  Note: Training will still work, just without GPU acceleration")
            print("  Edit model_training/train.py to change tree_method to 'hist'")
            return True
    
    except Exception as e:
        print_error(f"XGBoost check failed: {e}")
        return False

def verify_directory_structure():
    """Verify project directory structure"""
    print_header("7. PROJECT STRUCTURE")
    
    expected_dirs = [
        'data_producer',
        'stream_processor',
        'model_training',
        'drift_detector',
        'retraining_trigger',
        'api',
        'monitoring',
        'gpu_env'
    ]
    
    expected_files = [
        '.env',
        '.gitignore',
        'requirements.txt',
        'RUN_AND_VERIFY.md'
    ]
    
    all_ok = True
    
    print("Directories:")
    for d in expected_dirs:
        path = os.path.join('d:\\ml_pipeline', d)
        if os.path.isdir(d):
            print_success(f"  {d}/")
        else:
            print_warning(f"  {d}/ (not found)")
    
    print("\nKey Files:")
    for f in expected_files:
        if os.path.isfile(f):
            print_success(f"  {f}")
        else:
            print_warning(f"  {f} (not found)")
    
    return True

def verify_startup_items():
    """Verify items needed before startup"""
    print_header("8. PRE-STARTUP CHECKLIST")
    
    checks = []
    
    # Check Redis running
    try:
        import redis
        from dotenv import load_dotenv
        load_dotenv()
        r = redis.from_url(os.getenv('REDIS_URL', 'redis://localhost:6379'))
        r.ping()
        checks.append(('Redis Running', True))
    except:
        checks.append(('Redis Running', False))
    
    # Check PostgreSQL access
    try:
        import psycopg2
        from dotenv import load_dotenv
        load_dotenv()
        conn = psycopg2.connect(os.getenv('DATABASE_URL'))
        conn.close()
        checks.append(('PostgreSQL Access', True))
    except:
        checks.append(('PostgreSQL Access', False))
    
    # Check .env file
    checks.append(('.env File Exists', os.path.isfile('.env')))
    
    # Check requirements.txt
    checks.append(('requirements.txt Exists', os.path.isfile('requirements.txt')))
    
    all_ok = True
    for check_name, result in checks:
        if result:
            print_success(f"{check_name}")
        else:
            print_error(f"{check_name}")
            all_ok = False
    
    return all_ok

def main():
    """Run all verification checks"""
    print(f"\n{BLUE}{'='*80}")
    print(f"ML PIPELINE VERIFICATION SCRIPT")
    print(f"Timestamp: {datetime.utcnow().isoformat()}")
    print(f"{'='*80}{RESET}")
    
    results = {
        'Environment Variables': verify_environment_variables(),
        'Python Packages': verify_python_packages(),
        'Redis Connection': verify_redis_connection(),
        'PostgreSQL Connection': verify_postgresql_connection(),
        'MLflow Setup': verify_mlflow(),
        'GPU Availability': verify_gpu(),
        'Directory Structure': verify_directory_structure(),
        'Startup Checklist': verify_startup_items(),
    }
    
    # Summary
    print_header("VERIFICATION SUMMARY")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check, result in results.items():
        status = f"{GREEN}PASS{RESET}" if result else f"{RED}FAIL{RESET}"
        print(f"{check}: {status}")
    
    print(f"\nTotal: {passed}/{total} checks passed")
    
    if passed == total:
        print_success("All checks passed! Ready to run the pipeline.\n")
    elif passed >= total - 2:
        print_warning("Most checks passed. Some warnings above may need attention.\n")
    else:
        print_error("Some critical checks failed. Review errors above.\n")
    
    print(f"{BLUE}Next Steps:{RESET}")
    print("1. Start Data Producer:        python data_producer/producer.py")
    print("2. Start Stream Processor:     python stream_processor/processor.py")
    print("3. Train Model (after 5 min):  python model_training/train.py")
    print("4. Start API:                  python -m uvicorn api.main:app --port 8000")
    print("5. View Docs:                  http://localhost:8000/docs")
    print()

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print_error(f"Verification failed: {e}")
        sys.exit(1)
