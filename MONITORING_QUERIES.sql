-- ML Pipeline Monitoring Dashboard Queries
-- Use these queries to monitor your pipeline in real-time

-- ============================================================================
-- 1. DATA INGESTION METRICS (Latest Hour)
-- ============================================================================

-- Total records by source location
SELECT 
    location,
    COUNT(*) as total_records,
    AVG(value) as avg_pm25,
    MAX(value) as max_pm25,
    MIN(value) as min_pm25
FROM air_quality_readings
WHERE timestamp >= NOW() - INTERVAL '1 hour'
GROUP BY location
ORDER BY total_records DESC;

-- Records ingested in last hour
SELECT 
    COUNT(*) as records_last_hour,
    COUNT(DISTINCT location) as unique_locations,
    DATE_TRUNC('minute', timestamp) as minute,
    COUNT(*)::float / 60 as records_per_minute
FROM air_quality_readings
WHERE timestamp >= NOW() - INTERVAL '1 hour'
GROUP BY DATE_TRUNC('minute', timestamp)
ORDER BY minute DESC;

-- Data quality check
SELECT 
    COUNT(*) as total,
    COUNT(CASE WHEN value IS NOT NULL THEN 1 END) as has_value,
    COUNT(CASE WHEN value_normalized IS NOT NULL THEN 1 END) as normalized,
    COUNT(CASE WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN 1 END) as geotagged,
    COUNT(CASE WHEN hour IS NOT NULL THEN 1 END) as has_hour,
    COUNT(CASE WHEN day_of_week IS NOT NULL THEN 1 END) as has_day_of_week,
    ROUND(100.0 * COUNT(CASE WHEN value IS NOT NULL THEN 1 END) / COUNT(*), 2) as completeness_pct
FROM air_quality_readings
WHERE timestamp >= NOW() - INTERVAL '1 hour';

-- ============================================================================
-- 2. MODEL PREDICTIONS METRICS (Last 24 Hours)
-- ============================================================================

-- Prediction volume and performance
SELECT 
    COUNT(*) as total_predictions,
    AVG(predicted_pm25) as avg_prediction,
    STDDEV(predicted_pm25) as std_prediction,
    AVG(response_time_ms) as avg_response_time_ms,
    MAX(response_time_ms) as max_response_time_ms,
    COUNT(CASE WHEN error_message IS NULL THEN 1 END) as successful,
    COUNT(CASE WHEN error_message IS NOT NULL THEN 1 END) as failed,
    ROUND(100.0 * COUNT(CASE WHEN error_message IS NULL THEN 1 END) / COUNT(*), 2) as success_rate_pct
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours';

-- Confidence distribution
SELECT 
    confidence,
    COUNT(*) as count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER(), 2) as percentage
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours'
GROUP BY confidence
ORDER BY count DESC;

-- Predictions per hour
SELECT 
    DATE_TRUNC('hour', timestamp) as hour,
    COUNT(*) as predictions,
    AVG(predicted_pm25) as avg_pm25,
    AVG(response_time_ms) as avg_response_time_ms
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours'
GROUP BY DATE_TRUNC('hour', timestamp)
ORDER BY hour DESC;

-- ============================================================================
-- 3. DRIFT DETECTION METRICS
-- ============================================================================

-- Latest drift status
SELECT 
    id as report_id,
    report_timestamp,
    drift_detected,
    drift_score,
    ROUND(drift_score::numeric, 4) as drift_score_rounded,
    reference_samples,
    current_samples,
    CASE 
        WHEN drift_score < 0.1 THEN 'NORMAL'
        WHEN drift_score < 0.3 THEN 'WARNING'
        ELSE 'ALERT'
    END as drift_status
FROM drift_reports
ORDER BY report_timestamp DESC
LIMIT 10;

-- Drift trend (last 7 days)
SELECT 
    DATE_TRUNC('hour', report_timestamp) as hour,
    AVG(drift_score) as avg_drift_score,
    MAX(drift_score) as max_drift_score,
    COUNT(CASE WHEN drift_detected THEN 1 END) as drift_alerts,
    COUNT(*) as total_checks
FROM drift_reports
WHERE report_timestamp >= NOW() - INTERVAL '7 days'
GROUP BY DATE_TRUNC('hour', report_timestamp)
ORDER BY hour DESC;

-- Column-level drift analysis
SELECT 
    report_timestamp,
    value_drift_detected,
    value_drift_score,
    latitude_drift_detected,
    longitude_drift_detected,
    hour_drift_detected,
    day_of_week_drift_detected
FROM drift_reports
ORDER BY report_timestamp DESC
LIMIT 5;

-- ============================================================================
-- 4. RETRAINING METRICS
-- ============================================================================

-- Recent retraining events
SELECT 
    check_timestamp,
    drift_detected,
    drift_score,
    retraining_triggered,
    retraining_status,
    EXTRACT(EPOCH FROM (retraining_completed_at - retraining_started_at)) / 60.0 as duration_minutes,
    test_rmse,
    test_r2,
    error_message
FROM retraining_logs
ORDER BY created_at DESC
LIMIT 20;

-- Model performance over time
SELECT 
    model_version,
    COUNT(*) as retraining_count,
    AVG(test_rmse) as avg_rmse,
    AVG(test_r2) as avg_r2,
    MIN(test_rmse) as best_rmse,
    MAX(test_r2) as best_r2,
    MAX(retraining_completed_at) as last_retrained
FROM retraining_logs
WHERE test_rmse IS NOT NULL
GROUP BY model_version
ORDER BY last_retrained DESC;

-- Retraining triggers (drift detections that triggered retraining)
SELECT 
    COUNT(*) as total_drift_events,
    COUNT(CASE WHEN retraining_triggered THEN 1 END) as retraining_triggered,
    COUNT(CASE WHEN retraining_status = 'success' THEN 1 END) as successful_retrainings,
    COUNT(CASE WHEN retraining_status = 'failed' THEN 1 END) as failed_retrainings,
    ROUND(100.0 * COUNT(CASE WHEN retraining_triggered THEN 1 END) / COUNT(*), 2) as trigger_rate_pct
FROM retraining_logs
WHERE check_timestamp >= NOW() - INTERVAL '7 days';

-- ============================================================================
-- 5. SYSTEM HEALTH METRICS
-- ============================================================================

-- Latest component health
SELECT 
    component,
    status,
    message,
    timestamp as last_status_update,
    NOW() - timestamp as time_since_update
FROM system_health_logs
WHERE (component, timestamp) IN (
    SELECT component, MAX(timestamp)
    FROM system_health_logs
    GROUP BY component
)
ORDER BY component;

-- Health timeline (last 24 hours)
SELECT 
    component,
    status,
    COUNT(*) as event_count,
    DATE_TRUNC('hour', timestamp) as hour
FROM system_health_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours'
GROUP BY component, status, DATE_TRUNC('hour', timestamp)
ORDER BY hour DESC, component;

-- ============================================================================
-- 6. DATA PIPELINE THROUGHPUT
-- ============================================================================

-- End-to-end pipeline throughput
WITH last_hour AS (
    SELECT COUNT(*) as data_records FROM air_quality_readings
    WHERE timestamp >= NOW() - INTERVAL '1 hour'
),
predictions AS (
    SELECT COUNT(*) as pred_count FROM prediction_logs
    WHERE timestamp >= NOW() - INTERVAL '1 hour'
),
processing AS (
    SELECT 
        COUNT(DISTINCT DATE_TRUNC('minute', timestamp)) as processing_minutes,
        COUNT(*) as processed_records
    FROM air_quality_readings
    WHERE timestamp >= NOW() - INTERVAL '1 hour'
)
SELECT 
    (SELECT data_records FROM last_hour) as records_ingested_1h,
    (SELECT pred_count FROM predictions) as predictions_served_1h,
    (SELECT processed_records FROM processing) as total_processed_1h,
    ROUND((SELECT pred_count FROM predictions)::float / 
          (SELECT data_records FROM last_hour)::float, 2) as prediction_to_data_ratio;

-- ============================================================================
-- 7. ANOMALIES AND ALERTS
-- ============================================================================

-- Potential data quality issues
SELECT 
    'Missing values in PM2.5' as issue,
    COUNT(*) as record_count,
    MAX(timestamp) as last_occurrence
FROM air_quality_readings
WHERE timestamp >= NOW() - INTERVAL '24 hours'
AND value IS NULL
UNION ALL
SELECT 
    'API response slow (>500ms)' as issue,
    COUNT(*) as record_count,
    MAX(timestamp) as last_occurrence
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours'
AND response_time_ms > 500
UNION ALL
SELECT 
    'Prediction errors' as issue,
    COUNT(*) as record_count,
    MAX(timestamp) as last_occurrence
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '24 hours'
AND error_message IS NOT NULL
UNION ALL
SELECT 
    'High drift score (>0.3)' as issue,
    COUNT(*) as record_count,
    MAX(report_timestamp) as last_occurrence
FROM drift_reports
WHERE report_timestamp >= NOW() - INTERVAL '24 hours'
AND drift_score > 0.3;

-- ============================================================================
-- 8. SUMMARY DASHBOARD (Run this for quick overview)
-- ============================================================================

SELECT 
    'DATA INGESTION' as metric_category,
    'Last 1 hour' as period,
    COUNT(*)::text as value
FROM air_quality_readings
WHERE timestamp >= NOW() - INTERVAL '1 hour'
UNION ALL
SELECT 
    'PREDICTIONS',
    'Last 1 hour',
    COUNT(*)::text
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '1 hour'
UNION ALL
SELECT 
    'DRIFT CHECKS',
    'Last 24 hours',
    COUNT(*)::text
FROM drift_reports
WHERE report_timestamp >= NOW() - INTERVAL '24 hours'
UNION ALL
SELECT 
    'RETRAININGS',
    'Last 7 days',
    COUNT(CASE WHEN retraining_status = 'success' THEN 1 END)::text
FROM retraining_logs
WHERE check_timestamp >= NOW() - INTERVAL '7 days'
UNION ALL
SELECT 
    'AVG PREDICTION TIME',
    'Last hour (ms)',
    ROUND(AVG(response_time_ms), 1)::text
FROM prediction_logs
WHERE timestamp >= NOW() - INTERVAL '1 hour'
UNION ALL
SELECT 
    'CURRENT DRIFT SCORE',
    'Latest',
    ROUND(drift_score::numeric, 4)::text
FROM drift_reports
ORDER BY 1, 2;

-- ============================================================================
-- QUICK COPY-PASTE TEMPLATES
-- ============================================================================

-- Check if data is flowing
-- SELECT COUNT(*) FROM air_quality_readings WHERE timestamp >= NOW() - INTERVAL '5 minutes';

-- Check if predictions are being logged
-- SELECT COUNT(*) FROM prediction_logs WHERE timestamp >= NOW() - INTERVAL '5 minutes';

-- Check latest model performance
-- SELECT model_version, test_rmse, test_r2 FROM retraining_logs WHERE test_rmse IS NOT NULL ORDER BY created_at DESC LIMIT 1;

-- Check streaming lag
-- SELECT MAX(timestamp) as latest_data, NOW() - MAX(timestamp) as lag_time FROM air_quality_readings;

-- Get prediction errors
-- SELECT error_message, COUNT(*) FROM prediction_logs WHERE error_message IS NOT NULL GROUP BY error_message ORDER BY COUNT(*) DESC;
