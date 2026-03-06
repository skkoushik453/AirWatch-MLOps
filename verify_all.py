#!/usr/bin/env python
"""
Comprehensive Pipeline Verification Test
Tests all components: API, Database, Redis, MLflow, Data Flow
"""

import requests
import psycopg2
import redis
import time
import os
from pathlib import Path

print('=' * 80)
print('🧪 COMPREHENSIVE PIPELINE VERIFICATION TEST')
print('=' * 80)

# ============================================================================
# TEST 1: API Health
# ============================================================================
print('\n[TEST 1] API Health Check')
print('-' * 80)
try:
    r = requests.get('http://localhost:8000/health')
    data = r.json()
    print('✅ API Status: ' + str(r.status_code))
    print('   Status: ' + str(data.get('status')))
    print('   Model Loaded: ' + str(data.get('model_loaded')))
    print('   Database Connected: ' + str(data.get('database_connected')))
except Exception as e:
    print('❌ API Error: ' + str(e))

# ============================================================================
# TEST 2: Database Records
# ============================================================================
print('\n[TEST 2] Database Records')
print('-' * 80)
try:
    conn = psycopg2.connect('postgresql://postgres.ddyxoacjvtrbxeykuksu:Koushik1404@aws-1-us-east-1.pooler.supabase.com:5432/postgres')
    cur = conn.cursor()
    
    cur.execute('SELECT COUNT(*) FROM air_quality_readings')
    count = cur.fetchone()[0]
    print('✅ Total Records: ' + str(count))
    
    cur.execute('SELECT location, parameter, value FROM air_quality_readings ORDER BY processed_at DESC LIMIT 3')
    print('\n📍 Latest 3 Records:')
    for i, row in enumerate(cur.fetchall(), 1):
        print('   ' + str(i) + '. ' + str(row[0]) + ': ' + str(row[1]) + ' = ' + str(round(row[2], 2)) + ' µg/m³')
    
    conn.close()
except Exception as e:
    print('❌ Database Error: ' + str(e))

# ============================================================================
# TEST 3: Redis Queue
# ============================================================================
print('\n[TEST 3] Redis Queue Status')
print('-' * 80)
try:
    red = redis.from_url('redis://localhost:6379', decode_responses=True)
    queue_len = red.llen('air_quality_queue')
    print('✅ Queue Length: ' + str(queue_len) + ' items')
    
    # Check queue growth
    count1 = queue_len
    time.sleep(3)
    count2 = red.llen('air_quality_queue')
    if count2 != count1:
        print('✅ Queue is active (changed by ' + str(count2-count1) + ' items)')
    else:
        print('⚠️  Queue may not be changing')
except Exception as e:
    print('❌ Redis Error: ' + str(e))

# ============================================================================
# TEST 4: API Endpoints
# ============================================================================
print('\n[TEST 4] API Endpoints')
print('-' * 80)

endpoints = {
    'GET /health': ('GET', '/health', None),
    'GET /model-info': ('GET', '/model-info', None),
    'POST /predict': ('POST', '/predict', {'latitude': 40.7, 'longitude': -74, 'hour': 14, 'day_of_week': 2, 'value_normalized': 0.5, 'city_encoded': 1234, 'parameter_encoded': 5678}),
    'GET /drift-status': ('GET', '/drift-status', None),
    'GET /metrics/predictions': ('GET', '/metrics/predictions?hours=1', None),
}

for name, (method, path, data) in endpoints.items():
    try:
        if method == 'GET':
            r = requests.get('http://localhost:8000' + path)
        else:
            r = requests.post('http://localhost:8000' + path, json=data)
        
        print('✅ ' + name + ' → Status ' + str(r.status_code))
    except Exception as e:
        print('❌ ' + name + ' → Error: ' + str(e)[:50])

# ============================================================================
# TEST 5: MLflow
# ============================================================================
print('\n[TEST 5] MLflow Model Registry')
print('-' * 80)
try:
    import mlflow
    mlflow.set_tracking_uri('./mlruns')
    client = mlflow.tracking.MlflowClient()
    
    # Check MLflow directory
    mlflow_dir = Path('./mlruns')
    if mlflow_dir.exists():
        print('✅ MLflow directory exists: ./mlruns')
        
        # List contents
        experiments = client.search_experiments()
        print('   Experiments: ' + str(len(experiments)))
        
        # Search for registered models
        try:
            models = client.search_model_versions('name="air_quality_model"')
            if models:
                print('   ✅ Found ' + str(len(models)) + ' model version(s):')
                for model in models:
                    print('      Version ' + str(model.version) + ': ' + str(model.status))
            else:
                print('   ⚠️  No registered models found')
        except Exception as me:
            print('   ⚠️  Issue searching models: ' + str(me))
    else:
        print('❌ MLflow directory not found')
except Exception as e:
    print('❌ MLflow Error: ' + str(e))

# ============================================================================
# TEST 6: Feature Engineering
# ============================================================================
print('\n[TEST 6] Feature Engineering')
print('-' * 80)
try:
    conn = psycopg2.connect('postgresql://postgres.ddyxoacjvtrbxeykuksu:Koushik1404@aws-1-us-east-1.pooler.supabase.com:5432/postgres')
    cur = conn.cursor()
    
    cur.execute('''
    SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN hour IS NOT NULL THEN 1 ELSE 0 END) as with_hour,
        SUM(CASE WHEN value_normalized IS NOT NULL THEN 1 ELSE 0 END) as with_norm,
        SUM(CASE WHEN city_encoded IS NOT NULL THEN 1 ELSE 0 END) as with_city
    FROM air_quality_readings
    ''')
    
    total, w_hour, w_norm, w_city = cur.fetchone()
    print('✅ Feature Engineering Status:')
    print('   Total records: ' + str(total))
    print('   With hour: ' + str(w_hour) + ' (' + str(100*w_hour//max(total,1)) + '%)')
    print('   Normalized: ' + str(w_norm) + ' (' + str(100*w_norm//max(total,1)) + '%)')
    print('   City encoded: ' + str(w_city) + ' (' + str(100*w_city//max(total,1)) + '%)')
    
    conn.close()
except Exception as e:
    print('❌ Feature Engineering Error: ' + str(e))

# ============================================================================
# TEST 7: Data Tables
# ============================================================================
print('\n[TEST 7] Database Tables')
print('-' * 80)
try:
    conn = psycopg2.connect('postgresql://postgres.ddyxoacjvtrbxeykuksu:Koushik1404@aws-1-us-east-1.pooler.supabase.com:5432/postgres')
    cur = conn.cursor()
    
    tables = ['air_quality_readings', 'drift_reports', 'retraining_logs', 'prediction_logs', 'model_metrics', 'system_health_logs']
    
    for table in tables:
        try:
            cur.execute('SELECT COUNT(*) FROM ' + table)
            count = cur.fetchone()[0]
            print('✅ ' + table + ' → ' + str(count) + ' records')
        except:
            print('⚠️  ' + table + ' → table not found or empty')
    
    conn.close()
except Exception as e:
    print('❌ Table Check Error: ' + str(e))

# ============================================================================
# SUMMARY
# ============================================================================
print('\n' + '=' * 80)
print('✅ TEST COMPLETE - See results above')
print('=' * 80)
