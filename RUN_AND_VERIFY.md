# ML Pipeline: Run and Verification Guide

## Prerequisites Check

```powershell
# 1. Activate GPU environment
& d:\ml_pipeline\gpu_env\Scripts\Activate.ps1

# 2. Verify Python
python --version  # Should be 3.11+

# 3. Check GPU (for XGBoost CUDA)
python -c "import xgboost; print(xgboost.get_config())"

# 4. Verify Redis is running
redis-cli ping  # Should return PONG
```

---

## Environment Setup

### Step 1: Configure .env File

Edit `d:\ml_pipeline\.env` with your values:

```
DATABASE_URL=postgresql://[user]:[password]@[host]:[port]/[database]
REDIS_URL=redis://localhost:6379
MLFLOW_TRACKING_URI=./mlruns
MODEL_NAME=air_quality_model
```

### Step 2: Install Dependencies

```powershell
# Navigate to project
cd d:\ml_pipeline

# Activate environment
& gpu_env\Scripts\Activate.ps1

# Install all packages
pip install -r requirements.txt

# Verify key packages
python -c "import redis, psycopg2, xgboost, mlflow, evidently, fastapi; print('All packages OK')"
```

---

## Running the Pipeline (Step by Step)

### **Phase 1: Data Production (Terminal 1)**

**Start the data producer:**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python data_producer/producer.py
```

**Expected Output:**
```
[INFO] Starting Data Producer...
[INFO] Redis URL: redis://localhost:6379
[INFO] Stream: air_quality_stream
[INFO] Fetch interval: 60 seconds

[SUCCESS] Connected to Redis!

[2026-03-05T14:30:45.123456] Iteration 1
--------------------------------------------------------------------------------
[INFO] Fetched 100 records from OpenAQ API
[INFO] Cleaned 98 records (discarded 2)
[SUCCESS] Successfully pushed 98/98 records
[INFO] Pushing record to air_quality_stream: 1741009845123-0 - Location: Beijing, Parameter: pm25, Value: 45.2
...
```

**Verify in Redis:**
```powershell
redis-cli XLEN air_quality_stream
# Output: (integer) [number of records in stream]
```

---

### **Phase 2: Stream Processing (Terminal 2)**

**Start the stream processor:**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python stream_processor/processor.py
```

**Expected Output:**
```
[INFO] Starting Stream Processor...
[INFO] Connected to Redis!
[SUCCESS] Connected to PostgreSQL!
[SUCCESS] Table air_quality_readings ready
[SUCCESS] Created consumer group: air_quality_processors

[INFO] Processing message: 1741009845123-0
[SUCCESS] Inserted record - Location: Beijing, Parameter: pm25, Value: 45.2
...

[STATS] Processed: 50, Errors: 0
```

**Verify in PostgreSQL:**
```sql
SELECT COUNT(*) FROM air_quality_readings;
SELECT * FROM air_quality_readings LIMIT 5;
```

---

### **Phase 3: Model Training (Terminal 3)**

**When you have ~100+ records, run training:**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python model_training/train.py
```

**Expected Output:**
```
[INFO] Starting Model Training Pipeline
[INFO] Model Name: air_quality_model
[INFO] MLflow Tracking URI: ./mlruns

[SUCCESS] Loaded 157 training samples from PostgreSQL
[INFO] Loaded 157 samples
[INFO] Features shape: (157, 7)
[INFO] Target shape: (157,)

[INFO] Train samples: 125, Test samples: 32
[INFO] Starting XGBoost training with GPU acceleration...
[SUCCESS] Model training completed!

================================================================================
TRAINING SUMMARY
================================================================================
Train RMSE:  8.3421
Test RMSE:   9.5632
Train MAE:   6.1245
Test MAE:    7.3421
Train R²:    0.8234
Test R²:     0.7891
================================================================================

[SUCCESS] Logged run to MLflow: 3fa85f64-5ecc-4c1b-a67f-5f87db12b8f7
[SUCCESS] Model transitioned to Production
[SUCCESS] Training pipeline completed!
```

**Verify MLflow:**
```powershell
# Start MLflow UI
mlflow ui --backend-store-uri ./mlruns

# Visit http://localhost:5000 in browser
# You should see:
# - Experiment: air_quality_prediction
# - Run with parameters and metrics
# - Model registered as air_quality_model
```

---

### **Phase 4: Drift Detection (Terminal 4)**

**Test drift detection (requires 8+ days of data for full reference set):**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python drift_detector/detector.py
```

**Expected Output:**
```
[INFO] Starting Drift Detection Pipeline

[INFO] Loading reference dataset (training data from 7-37 days ago)...
[SUCCESS] Loaded 500 reference samples

[INFO] Loading current dataset (data from past 24 hours)...
[SUCCESS] Loaded 156 current samples

[INFO] Analyzing column-level drifts...
  value: OK (mean shift: 0.0234)
  latitude: OK (mean shift: 0.0001)
  longitude: OK (mean shift: 0.0003)
  hour: DRIFT (mean shift: 0.1523)
  day_of_week: OK (mean shift: 0.0812)

[INFO] Running Evidently AI Test Suite...
[INFO] Test Results: 7 passed, 1 failed out of 8

[ALERT] DRIFT DETECTED!
  - Failed: TestColumnDrift[hour]

[INFO] Drift Score: 0.1250

[SUCCESS] Drift report saved to PostgreSQL

================================================================================
DRIFT DETECTION SUMMARY
================================================================================
Drift Detected: True
Drift Score: 0.1250
Reference Samples: 500
Current Samples: 156
================================================================================
```

**Verify in PostgreSQL:**
```sql
SELECT * FROM drift_reports ORDER BY report_timestamp DESC LIMIT 1;
```

---

### **Phase 5: Retraining Scheduler (Terminal 5)**

**Start the scheduler (runs every 6 hours):**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python retraining_trigger/scheduler.py
```

**Expected Output:**
```
[INFO] Starting Retraining Trigger Scheduler
[INFO] Drift check interval: 6 hours
[INFO] Connected to PostgreSQL!
[SUCCESS] Table retraining_logs ready

[INFO] Running initial drift check...

================================================================================
[SCHEDULED JOB] Drift Check - 2026-03-05T14:35:22.123456
================================================================================

[INFO] Latest drift status:
  - Drift Detected: False
  - Drift Score: 0.0852
  - Report Time: 2026-03-05 14:30:00+00

[INFO] No drift detected. Model remains in production.

================================================================================

[SUCCESS] Scheduler started!
[INFO] Next drift check in 6 hours
```

**Verify in PostgreSQL:**
```sql
SELECT * FROM retraining_logs ORDER BY created_at DESC LIMIT 5;
```

---

### **Phase 6: FastAPI Server (Terminal 6)**

**Start the prediction API:**

```powershell
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1

python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Expected Output:**
```
[INFO] Starting Air Quality Prediction API...
[INFO] Model Name: air_quality_model
[INFO] MLflow Tracking URI: ./mlruns
[SUCCESS] Loaded model air_quality_model version 1

INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

---

## Testing the API

### **1. Health Check**

```powershell
curl -X GET http://localhost:8000/health
```

**Expected Response:**
```json
{
  "status": "ok",
  "timestamp": "2026-03-05T14:40:00.123456",
  "model_loaded": true,
  "database_connected": true,
  "message": "All systems operational"
}
```

### **2. Make a Prediction**

```powershell
$body = @{
    latitude = 40.7128
    longitude = -74.0060
    hour = 14
    day_of_week = 2
    value_normalized = 0.5
    city_encoded = 1234
    parameter_encoded = 5678
} | ConvertTo-Json

curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d $body
```

**Expected Response:**
```json
{
  "predicted_pm25": 45.32,
  "confidence": "medium",
  "model_version": "1",
  "prediction_timestamp": "2026-03-05T14:40:15.234567"
}
```

### **3. Get Drift Status**

```powershell
curl -X GET http://localhost:8000/drift-status
```

**Expected Response:**
```json
{
  "report_id": 1,
  "drift_detected": false,
  "drift_score": 0.0852,
  "reference_samples": 500,
  "current_samples": 156,
  "report_timestamp": "2026-03-05T14:30:00"
}
```

### **4. Get Model Info**

```powershell
curl -X GET http://localhost:8000/model-info
```

**Expected Response:**
```json
{
  "model_name": "air_quality_model",
  "model_version": "1",
  "stage": "Production",
  "created_at": "2026-03-05T14:25:00",
  "metrics": null
}
```

### **5. Get Prediction Metrics**

```powershell
curl -X GET "http://localhost:8000/metrics/predictions?hours=24"
```

**Expected Response:**
```json
{
  "period_hours": 24,
  "total_predictions": 342,
  "average_pm25": 45.23,
  "max_pm25": 89.5,
  "min_pm25": 12.3,
  "std_pm25": 18.7,
  "timestamp": "2026-03-05T14:40:30"
}
```

### **Interactive API Docs**

```
Visit: http://localhost:8000/docs
```

---

## Database Verification Queries

### **Check All Data**

```sql
-- Total records processed
SELECT COUNT(*) as total_records FROM air_quality_readings;

-- Latest records
SELECT location, parameter, value, timestamp 
FROM air_quality_readings 
ORDER BY timestamp DESC 
LIMIT 10;

-- Data by location
SELECT location, COUNT(*) as count, AVG(value) as avg_pm25
FROM air_quality_readings
GROUP BY location
ORDER BY count DESC;
```

### **Check Predictions**

```sql
-- Total predictions served
SELECT COUNT(*) as total_predictions FROM prediction_logs;

-- Prediction statistics
SELECT 
  AVG(predicted_pm25) as avg,
  MAX(predicted_pm25) as max,
  MIN(predicted_pm25) as min,
  AVG(response_time_ms) as avg_response_time
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours';

-- Confidence distribution
SELECT confidence, COUNT(*) 
FROM prediction_logs 
GROUP BY confidence;
```

### **Check Drift History**

```sql
-- Drift trend
SELECT timestamp, drift_score, drift_detected
FROM drift_history
ORDER BY timestamp DESC
LIMIT 20;

-- Column-level drift analysis
SELECT AVG(value_drift_score) as avg_value_drift,
       AVG(latitude_drift_score) as avg_lat_drift,
       AVG(hour_drift_score) as avg_hour_drift
FROM drift_history
WHERE timestamp >= NOW() - INTERVAL '7 days';
```

### **Check Retraining History**

```sql
-- Retraining events
SELECT check_timestamp, drift_detected, retraining_triggered, retraining_status
FROM retraining_logs
ORDER BY created_at DESC
LIMIT 10;

-- Model performance over time
SELECT model_version, AVG(test_rmse) as avg_rmse, AVG(test_r2) as avg_r2
FROM retraining_logs
WHERE test_rmse IS NOT NULL
GROUP BY model_version;
```

---

## Quick Start (All in One)

```powershell
# Terminal 1
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python data_producer/producer.py

# Terminal 2
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python stream_processor/processor.py

# Terminal 3 (After 5+ minutes of data collection)
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python model_training/train.py

# Terminal 4 (Optional - for advanced testing)
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python drift_detector/detector.py

# Terminal 5 (Optional - for production monitoring)
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python retraining_trigger/scheduler.py

# Terminal 6
cd d:\ml_pipeline
& gpu_env\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 7 (Monitoring dashboard)
mlflow ui --backend-store-uri ./mlruns
```

---

## Troubleshooting

### **Issue: "Redis connection refused"**
```powershell
# Check Redis is running
redis-cli ping
# If error, restart Redis
& "C:\Program Files\Redis\redis-server.exe" "C:\Program Files\Redis\redis.windows.conf"
```

### **Issue: "Cannot connect to PostgreSQL"**
```powershell
# Verify DATABASE_URL in .env
# Test connection
python -c "import psycopg2; psycopg2.connect('[DATABASE_URL]')"
```

### **Issue: "Model not loading in API"**
```powershell
# Check if mlruns folder exists
ls mlruns

# If empty, train model first
python model_training/train.py
```

### **Issue: "CUDA not available for XGBoost"**
```powershell
# Check GPU
python -c "import xgboost as xgb; print(xgb.get_config())"

# If GPU not available, edit model_training/train.py:
# Change: 'tree_method': 'gpu_hist',
# To: 'tree_method': 'hist',
```

---

## Expected Data Flow

```
OpenAQ API
    ↓ (60 sec intervals)
DATA_PRODUCER → Redis Stream (air_quality_stream)
    ↓ (continuous)
STREAM_PROCESSOR → Feature Engineering → PostgreSQL (air_quality_readings)
    ↓ (every 6 hours)
DRIFT_DETECTOR → Check for drift → PostgreSQL (drift_reports)
    ↓ (if drift > threshold)
RETRAINING_TRIGGER → AUTO-RETRAIN → MLflow (model registry)
    ↓
API_SERVER → Serve predictions + monitoring
    ↓
MONITORING → Log predictions & metrics → PostgreSQL
```

---

## Key Success Indicators

✅ **Data Producer**: 100+ records pushed to Redis per minute  
✅ **Stream Processor**: Records inserted into PostgreSQL every few seconds  
✅ **Model Training**: RMSE < 20, R² > 0.7  
✅ **Drift Detector**: Reports generated with < 0.5 drift score (normal operating)  
✅ **API**: All endpoints respond with 200 status codes  
✅ **Monitoring**: Prediction logs growing in `prediction_logs` table  

---

You're all set! Start with the data producer first, then add components in sequence.
