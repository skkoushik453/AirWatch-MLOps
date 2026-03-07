# 🔥 Tier 1 Roadmap - Easy & High Impact Features

**Estimated Time: 1-2 days per feature**

---

## 📋 Overview

```
Current State            After Tier 1            After Tier 2
╔════════════════╗      ╔════════════════╗      ╔════════════════╗
║                ║      ║                ║      ║                ║
║ • ML Pipeline  ║  --> ║ • ML Pipeline  ║  --> ║ • ML Pipeline  ║
║ • Model v3     ║      ║ • Model v3     ║      ║ • Model v3     ║
║ • API Server   ║      ║ • API Server   ║      ║ • API Server   ║
║ • MLflow       ║      ║ • MLflow       ║      ║ • MLflow       ║
║                ║      ║ • Streamlit ✨ ║      ║ • Docker 🐳    ║
║                ║      ║ • Tests ✅     ║      ║ • CI/CD 🚀     ║
║                ║      ║ • Email 📧     ║      ║ • SHAP 🔍      ║
║                ║      ║                ║      ║                ║
╚════════════════╝      ╚════════════════╝      ╚════════════════╝
Resume: 9.2/10        Resume: 9.5/10         Resume: 9.7+/10
```

---

## ✅ Feature 1: Streamlit Dashboard [COMPLETED] ✨

**Status:** ✅ READY TO USE

**What's Done:**
- ✅ Dashboard created: `streamlit_dashboard.py` (~200 lines)
- ✅ Live PM2.5 timeseries charts
- ✅ Drift score gauge visualization
- ✅ Model version selector
- ✅ Real-time metrics display
- ✅ Interactive prediction tester
- ✅ Installation scripts (Windows/PowerShell)
- ✅ Comprehensive guide included

**Quick Start:**
```bash
# Activate environment
& .\gpu_env\Scripts\Activate.ps1

# Install if needed
pip install streamlit plotly

# Run dashboard
streamlit run streamlit_dashboard.py

# Or use startup script
& .\START_DASHBOARD.ps1
```

**Features:**
|  | Dashboard |
|---|---|
| PM2.5 Timeseries | ✅ Live charts with WHO standards |
| Drift Monitoring | ✅ Real-time gauge (0.0-1.0) |
| Location Analysis | ✅ Top 10 cities by pollution |
| Prediction Tester | ✅ Interactive model testing |
| API Status | ✅ Health check (✅/❌) |
| Database Stats | ✅ Record count + locations |
| Database Query (Optional) | ✅ Database stats |

**Resume Value:** 🌟🌟🌟
- Professional dashboard in Streamlit
- Real-time data visualization
- Production-ready UI
- Great for demos

**Next:** Email/Slack alerts

---

## 📧 Feature 2: Email/Slack Alerts on Drift [1-2 days]

**When to Use:**
Automatic alerts when model drift is detected (score > 0.5)

**Installation:**
```bash
pip install python-dotenv smtplib
```

**File to Create:** `drift_alerting/alert_sender.py`

**Pseudo-code:**
```python
# 1. Monitor drift_score from /drift-status endpoint
# 2. If drift > 0.5, trigger alert
# 3. Send email with:
#    - Current drift score
#    - Recommendation: retrain model
#    - Link to dashboard
#    - Timestamp

# Email config:
SMTP_SERVER = "smtp.gmail.com"
SENDER_EMAIL = "your-email@gmail.com"
ALERT_THRESHOLD = 0.5
```

**Features to Add:**
```
✓ Email notifications on drift
✓ Slack webhooks (harder, but more pro)
✓ Scheduled checks (every 5 minutes)
✓ Alert history logging
✓ Configurable threshold
```

**Estimated Lines of Code:** 80-120

**Resume Value:** 🌟🌟🌟🌟
- Shows MLOps production thinking
- Automated alerting = business value
- Rare for junior developers

---

## ✅ Feature 3: Pytest Unit Tests [1-2 days]

**When to Use:**
Verify API endpoints, feature engineering, and predictions work correctly

**Installation:**
```bash
pip install pytest pytest-asyncio pytest-cov httpx
```

**Files to Create:**
```
tests/
├── test_api.py              # API endpoint tests
├── test_feature_engineering.py  # Feature processing tests
├── test_model.py            # Model prediction tests
└── test_database.py         # Database operations tests
```

**Test Categories:**

### 1️⃣ API Tests (`test_api.py`)
```python
def test_health_endpoint():
    # GET /health should return 200 with status="ok"
    
def test_predict_endpoint():
    # POST /predict should accept 7 features, return prediction
    
def test_model_info():
    # GET /model-info should return version, RMSE, R²
```

**Sample Test:**
```python
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict():
    payload = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "hour": 14,
        "day_of_week": 2,
        "value_normalized": 0.5,
        "city_encoded": 1234,
        "parameter_encoded": 5678
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "predicted_pm25" in response.json()
```

### 2️⃣ Feature Engineering Tests
```python
def test_hour_extraction():
    # Verify hour is between 0-23
    
def test_normalization():
    # Verify value_normalized is between 0-1
    
def test_encoding():
    # Verify categorical codes are integers
```

### 3️⃣ Model Tests
```python
def test_model_loads():
    # Verify model loads from MLflow
    
def test_prediction_range():
    # Predictions should be reasonable (0-200 µg/m³)
    
def test_feature_count():
    # Model expects exactly 7 features
```

### 4️⃣ Database Tests
```python
def test_db_connection():
    # Verify PostgreSQL connection works
    
def test_query_returns_data():
    # Verify data exists in database
    
def test_table_exists():
    # Verify air_quality_readings table exists
```

**Run Tests:**
```bash
# Run all tests
pytest tests/

# Run with coverage report
pytest tests/ --cov=api --cov=stream_processor

# Run specific test file
pytest tests/test_api.py -v

# Run specific test function
pytest tests/test_api.py::test_health_endpoint -v
```

**Expected Output:**
```
tests/test_api.py::test_health_endpoint PASSED        [25%]
tests/test_api.py::test_predict_endpoint PASSED       [50%]
tests/test_api.py::test_model_info PASSED            [75%]
tests/test_database.py::test_db_connection PASSED     [100%]

====== 4 passed in 0.23s ======
Coverage: 87%
```

**Estimated Lines of Code:** 150-250 (across 4 files)

**Resume Value:** 🌟🌟🌟🌟🌟
- Unit tests = professional developer
- Most juniors have 0 tests 
- Shows testing discipline
- Instant differentiator

---

## 📈 Resume Impact Summary

| Feature | Effort | Impact | Rarity | Start |
|---------|--------|--------|--------|-------|
| **Streamlit** | 1 day | 🌟🌟🌟 | High | ✅ |
| **Email Alerts** | 1-2 days | 🌟🌟🌟🌟 | Very High | Next |
| **Pytest Tests** | 1-2 days | 🌟🌟🌟🌟🌟 | Very High | Then |

**Completed Tiers:**
```
Before Tier 1:     9.2/10  ← Current
After Tier 1:      9.5/10  ← After alerts + tests
After Tier 2:      9.7/10  ← After Docker + CI/CD
After Tier 3:      10/10   ← Complete portfolio
```

---

## 🎯 Recommended Order

### Week 1: Streamlit Dashboard ✅ [DONE]
```
✅ Streamlit dashboard
✅ Interactive charts
✅ Real-time metrics
✅ Prediction tester
```

**Why First?**
- Most visually impressive
- Fastest to complete
- Great for demos
- Boosts confidence

### Week 2: Pytest Tests
```
[ ] Unit test API endpoints
[ ] Test feature engineering
[ ] Test model predictions
[ ] Test database queries
[ ] Aim for 80%+ coverage
```

**Why Second?**
- Builds on existing code
- Tests what you built
- Most developers skip this
- Shows quality mindset

### Week 3: Email/Slack Alerts
```
[ ] Monitor drift_score
[ ] Send email on alert
[ ] Add Slack option
[ ] Log alert history
[ ] Create alerting dashboard
```

**Why Third?**
- Depends on feature pipeline
- Most impressive to interviewers
- Shows "production thinking"
- Sets you apart

---

## 💻 Code Snippets

### Streamlit Dashboard (Done)
See: `streamlit_dashboard.py` (200 lines)

### Email Alert Skeleton
```python
# drift_alerting/alert_sender.py
import smtplib
from email.mime.text import MIMEText
import os
from dotenv import load_dotenv

load_dotenv()

def send_drift_alert(score, recommendation):
    """Send email alert when drift > 0.5"""
    
    SMTP_SERVER = "smtp.gmail.com"
    SENDER = os.getenv("ALERT_EMAIL")
    PASSWORD = os.getenv("ALERT_PASSWORD")
    RECIPIENT = os.getenv("ALERT_RECIPIENT")
    
    message = f"""
    ⚠️ DRIFT ALERT
    
    Drift Score: {score}
    Status: {'CRITICAL' if score > 0.7 else 'WARNING'}
    Recommendation: {recommendation}
    
    Access Dashboard: http://localhost:8501
    """
    
    with smtplib.SMTP(SMTP_SERVER, 587) as server:
        server.starttls()
        server.login(SENDER, PASSWORD)
        server.send_message(
            MIMEText(message),
            from_addr=SENDER,
            to_addrs=RECIPIENT
        )
    
    print(f"✅ Alert sent to {RECIPIENT}")

# Scheduled check
from apscheduler.schedulers.background import BackgroundScheduler

def check_drift():
    response = requests.get("http://localhost:8000/drift-status")
    score = response.json()["drift_score"]
    if score > 0.5:
        send_drift_alert(score, "Model retraining recommended")

scheduler = BackgroundScheduler()
scheduler.add_job(check_drift, 'interval', minutes=5)
scheduler.start()
```

### Pytest Test Skeleton
```python
# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

class TestAPIEndpoints:
    
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200
        
    def test_health_has_status_field(self):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"
    
    def test_predict_accepts_valid_payload(self):
        payload = {
            "latitude": 40.7128,
            "longitude": -74.0060,
            "hour": 14,
            "day_of_week": 2,
            "value_normalized": 0.5,
            "city_encoded": 1234,
            "parameter_encoded": 5678
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        
    def test_predict_returns_pm25_value(self):
        payload = { ... }
        response = client.post("/predict", json=payload)
        data = response.json()
        assert "predicted_pm25" in data
        assert isinstance(data["predicted_pm25"], (int, float))
        assert 0 <= data["predicted_pm25"] <= 500

    @pytest.mark.parametrize("hour", [0, 12, 23])
    def test_predict_accepts_all_hours(self, hour):
        payload = { ... }
        payload["hour"] = hour
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
```

---

## ✅ Checklist

### Streamlit Dashboard
- [x] Create streamlit_dashboard.py
- [x] Add database queries
- [x] Add API integration
- [x] Create startup scripts
- [x] Write user guide
- [x] Update README

### Email Alerts (Next)
- [ ] Create drift_alerting/ directory
- [ ] Write alert_sender.py
- [ ] Add email configuration
- [ ] Set up scheduler
- [ ] Add logging
- [ ] Create monitoring script

### Pytest Tests (Then)
- [ ] Create tests/ directory
- [ ] Write test_api.py
- [ ] Write test_feature_engineering.py
- [ ] Write test_model.py
- [ ] Write test_database.py
- [ ] Set up GitHub Actions for CI/CD

---

## 🚀 Quick Start Commands

```bash
# Start Streamlit Dashboard (DONE ✅)
streamlit run streamlit_dashboard.py

# Install testing dependencies (for next feature)
pip install pytest pytest-asyncio pytest-cov httpx

# Run tests (for next feature)
pytest tests/ -v --cov

# View coverage report (for next feature)
pytest tests/ --cov --cov-report=html
# Then open: htmlcov/index.html
```

---

## 📚 Resources

### Streamlit
- Docs: https://docs.streamlit.io/
- Plotly Gallery: https://plotly.com/python/
- Components: https://streamlit.io/components

### Pytest
- Docs: https://docs.pytest.org/
- FastAPI Testing: https://fastapi.tiangolo.com/advanced/testing-dependencies/
- Parametrize Guide: https://docs.pytest.org/en/stable/parametrize.html

### Email (smtplib)
- Gmail Setup: https://support.google.com/accounts/answer/185833
- Python Docs: https://docs.python.org/3/library/smtplib.html
- Security: Use app-specific passwords, not main Gmail password

---

## Next Steps

1. **Today:** Use Streamlit Dashboard ✅
2. **This Week:** Add pytest tests
3. **Next Week:** Add email alerts
4. **Then:** Move to Tier 2 (Docker, CI/CD, SHAP)

**You've got this!** 🚀

Questions? Check the detailed guides:
- Streamlit: [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md)
- Tests: TODO (will create after pytest implementation)
- Alerts: TODO (will create after email implementation)
