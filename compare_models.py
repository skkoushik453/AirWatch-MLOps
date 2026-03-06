#!/usr/bin/env python
"""GPU Training Results - Model Comparison"""

import mlflow

mlflow.set_tracking_uri('./mlruns')
client = mlflow.tracking.MlflowClient()

print('='*80)
print('🎯 GPU TRAINING RESULTS - MODEL VERSION COMPARISON')
print('='*80)

models = client.search_model_versions('name="air_quality_model"')

results = {}
for model in models:
    try:
        run = client.get_run(model.run_id)
        metrics = run.data.metrics
        params = run.data.params
        
        results[int(model.version)] = {
            'version': model.version,
            'device': params.get('device', 'unknown'),
            'tree_method': params.get('tree_method', 'unknown'),
            'test_rmse': metrics.get('test_rmse', 0),
            'test_mae': metrics.get('test_mae', 0),
            'test_r2': metrics.get('test_r2', 0),
        }
    except Exception as e:
        pass

# Sort by version number (descending)
for ver_num in sorted(results.keys(), reverse=True):
    info = results[ver_num]
    emoji = '🚀' if info['device'] == 'cuda' else '⚙️'
    print(f'\n{emoji} Version {info["version"]}')
    print(f'   Device: {info["device"]}')
    print(f'   Tree Method: {info["tree_method"]}')
    print(f'   Test RMSE: {info["test_rmse"]:.4f} µg/m³')
    print(f'   Test MAE: {info["test_mae"]:.4f} µg/m³')
    print(f'   Test R²: {info["test_r2"]:.4f}')

print('\n' + '='*80)
print('SUMMARY:')
print('  🚀 Version 3: GPU-accelerated (device=cuda)')
print('  ⚙️  Version 2: CPU-based')
print('  ⚙️  Version 1: CPU-based')
print('='*80)
print('\nCURRENT ACTIVE MODEL: Version 3 (Latest)')
print('='*80)
