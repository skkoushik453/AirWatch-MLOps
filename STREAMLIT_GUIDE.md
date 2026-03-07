# 🎨 Streamlit Dashboard Guide

**Interactive Real-Time Visualization of Air Quality ML Pipeline**

---

## Quick Start

### Option 1: PowerShell (Recommended)
```powershell
# From project root, run:
& .\START_DASHBOARD.ps1
```

### Option 2: Batch Script
```bash
START_DASHBOARD.bat
```

### Option 3: Manual
```bash
# Activate environment
& .\gpu_env\Scripts\Activate.ps1

# Install dependencies (if needed)
pip install streamlit plotly

# Start dashboard
streamlit run streamlit_dashboard.py
```

**Dashboard opens at:** http://localhost:8501

---

## Prerequisites

The Streamlit dashboard connects to your running services. Make sure these are active:

| Service | Command | Port |
|---------|---------|------|
| **Data Producer** | `python data_producer/producer.py` | - |
| **Stream Processor** | `python stream_processor/processor.py` | - |
| **API Server** | `python api/main.py` | 8000 |
| **PostgreSQL** | Running | 5432 |

Quick start everything:
```bash
python run_all.py
```

---

## Dashboard Features

### 📊 Top Metrics Row
- **API Status** - Real-time health check (✅ Healthy / ❌ Down)
- **Model Version** - Active model + R² score
- **Drift Score** - Data drift detection (🟢 Normal / 🔴 Alert)
- **Database Records** - Total accumulated records + locations

### 📈 PM2.5 Timeseries Chart
- Live visualization of predicted PM2.5 over time
- WHO standard (35 µg/m³) reference line
- Interactive hover for exact values
- Configurable time range (6h, 12h, 24h, 48h, 72h)

### 📍 Top Locations by PM2.5
- Horizontal bar chart of average PM2.5 by city
- Shows which locations have highest pollution levels
- Helps identify geographic hotspots

### 🔮 Model Prediction Tester
Interactive tool to test model predictions:
- **Latitude/Longitude** - Geographic coordinates
- **Hour** - Time of day (0-23)
- **Day of Week** - 0=Monday, 6=Sunday
- **Value Normalized** - PM2.5 normalized (0-1)
- **City Code** - Encoded city identifier
- **Parameter Code** - Encoded pollutant parameter

Click **🚀 Make Prediction** to get real-time PM2.5 forecast with:
- Predicted PM2.5 concentration (µg/m³)
- Confidence level (High/Medium/Low)
- Model version used
- Prediction timestamp

### ℹ️ System Information
- Architecture overview diagram
- Database statistics (records, locations, parameters)
- Latest update timestamp

---

## Sidebar Controls

### Refresh Interval
Adjust how frequently the dashboard updates (5-60 seconds). Default: 30s

```
Lower = more responsive but higher CPU
Higher = less responsive but lower resource use
```

### Time Range
Select historical data window:
- **6 hours** - Recent trends
- **12 hours** - Half-day view
- **24 hours** - Daily patterns
- **48 hours** - Two-day analysis
- **72 hours** - Weekly patterns

### Quick Access Links
Direct access to:
- API Interactive Docs: http://localhost:8000/docs
- MLflow Dashboard: http://localhost:5000
- Prometheus Metrics: http://localhost:9090 (if running)

---

## Data Visualization Details

### PM2.5 Timeseries
```
Why PM2.5?
├─ Fine particulate matter (< 2.5 micrometers)
├─ Most harmful to human health
├─ WHO standard: ≤ 35 µg/m³ (24h average)
└─ Polluted: > 150 µg/m³ (hazardous)
```

**Chart Interaction:**
- Hover over points for exact values
- Click legend to toggle series
- Use toolbar to zoom/pan
- Double-click to reset view

### Location Analysis
Shows which US cities have highest pollution:
- Red bars = High pollution (take action)
- Yellow bars = Moderate pollution (caution)
- Green bars = Normal levels (safe)

---

## API Error Handling

If dashboard shows errors:

### ❌ "Database connection failed"
```bash
# Verify PostgreSQL connection
# Check .env file: DB_HOST, DB_USER, DB_PASSWORD, DB_PORT
# Default: localhost:5432
psql -h localhost -U postgres
```

### ❌ "API health check failed"
```bash
# Verify FastAPI server is running
# Should be on localhost:8000
curl http://localhost:8000/health

# If not running, start it:
python api/main.py
```

### ❌ "No data available"
```bash
# Database is empty or no PI data exists yet
# Wait for data producer and processor to accumulate records
# Check status:
python verify_all.py
```

### ⚠️ Dashboard is slow
```bash
# Increase refresh interval in sidebar
# Reduce time range from 72h to 24h
# Check CPU usage: tasklist | findstr python
```

---

## Interpretation Guide

### What Do These Metrics Mean?

**Drift Score (0.0 - 1.0)**
```
0.0 - 0.3  🟢 Normal (no action needed)
0.3 - 0.5  🟡 Warning (monitor closely)
0.5 - 1.0  🔴 Alert (retrain model)
```

**Model RMSE**
```
RMSE = Root Mean Square Error (µg/m³)
Lower is better
Current v3: 1.6866 µg/m³ = Very good
```

**Model R² (Accuracy)**
```
R² = 0.0 - 1.0 (higher is better)
0.0     = Model is useless
0.5     = Model explains 50% of variance
0.9+    = Excellent predictions
Current v3: 0.9983 = Nearly perfect
```

**Confidence Levels for Predictions**
```
High    = High confidence (typically < 50 µg/m³)
Medium  = Moderate confidence (50-150 µg/m³)
Low     = Low confidence (> 150 µg/m³ - rare values)
```

---

## Advanced Use Cases

### Monitor Production Deployment
```python
# Use dashboard as real-time monitoring tool
# Open on separate screen during production
# Watch for sudden spikes in drift score
# Alert team if drift > 0.5
```

### Review Model Performance Over Time
```
1. Select longest time range (72h)
2. Watch PM2.5 timeseries
3. Compare predicted vs actual patterns
4. Identify if model is tracking correctly
```

### Test Model Predictions Live
```
1. Open prediction tester
2. Input actual conditions from external source
3. Get model's prediction
4. Compare with reality
5. Validate model behavior
```

### Geographic Analysis
```
1. Check "Top Locations by PM2.5"
2. Identify pollution hotspots
3. Investigate causes
4. Plan monitoring locations
```

---

## Integration with Other Tools

### MLflow Comparison
**Streamlit Dashboard:**
- Real-time predictions
- Visual trend analysis
- User-friendly interface

**MLflow UI:**
- Experiment tracking
- Hyperparameter comparison
- Model artifact storage

**Use both together:**
```
1. Monitor live metrics → Streamlit Dashboard
2. Compare model versions → MLflow UI
3. Track experiments → MLflow Runs
4. Analyze predictions → Streamlit
```

### API Documentation
The interactive Swagger UI at `http://localhost:8000/docs` is more powerful for:
- Testing specific payloads
- Understanding request/response schemas
- Debugging API issues

### Prometheus + Grafana (Future)
For advanced infrastructure monitoring:
- CPU/Memory usage
- Request latency distribution
- Database connection pool
- Custom business metrics

---

## Performance Tips

### Optimize Refresh Rate
```
Balance between responsiveness and resource usage:
- 5-10s:   Real-time but CPU-intensive
- 15-30s:  Good balance (recommended)
- 60s+:    Low resource usage but delayed
```

### Optimize Time Range
```
For production:
- Default to 24h (good balance)
- Only extend to 72h when investigating trends
- Reduce to 6h for real-time monitoring
```

### Database Query Optimization
Dashboard queries are optimized with:
- Indexes on timestamp and parameter columns
- LIMIT 500 on timeseries (prevents huge transfers)
- Group-by aggregation for location stats

---

## Troubleshooting

### Dashboard shows old data
```bash
# Check if processor is still running
python stream_processor/processor.py

# Check database connection
select MAX(timestamp) from air_quality_readings;
```

### Charts not rendering
```bash
# Try refreshing browser (Ctrl+R)
# Check browser console for errors (F12)
# Verify Plotly installation:
pip install --upgrade plotly
```

### Streamlit keeps crashing
```bash
# Restart Streamlit
# Kill process:
taskkill /IM streamlit.exe /F

# Start again:
streamlit run streamlit_dashboard.py --logger.level=debug
```

### Can't connect to database
```bash
# Test connection string:
python -c "
import psycopg2
conn = psycopg2.connect(
    host='localhost',
    database='ml_pipeline',
    user='postgres',
    password='password'
)
print('Connected!')
"
```

---

## Next Steps

### Tier 2: Advanced Dashboards
- Prometheus + Grafana (professional monitoring)
- Custom metrics collection
- Infrastructure monitoring

### Tier 3: Alerts & Notifications
- Email alerts on drift detection
- Slack/Teams notifications
- Automated incident response

### Dashboard Customization
Edit `streamlit_dashboard.py` to add:
- More charts (parameter comparison, seasonal trends)
- Custom metrics (business KPIs)
- Export functionality (CSV, PDF)
- Interactive forecasting (future predictions)

---

## Resources

- **Streamlit Docs:** https://docs.streamlit.io/
- **Plotly Visualization:** https://plotly.com/python/
- **MLflow Tracking:** http://localhost:5000 (when running)
- **API Docs:** http://localhost:8000/docs

---

**Happy Monitoring!** 🎉

For issues or improvements, check [FINAL_RESULTS_REPORT.md](../FINAL_RESULTS_REPORT.md)
