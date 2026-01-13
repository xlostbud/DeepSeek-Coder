"""
Quick test script to verify all components work correctly.
Runs lightweight tests on each module.
"""
import numpy as np
import pandas as pd
import sys
from datetime import datetime

# Ensure pandas is available globally for tests
pd = pd

print("="*80)
print("CRYPTOCURRENCY PREDICTION SYSTEM - COMPONENT TESTS")
print("="*80)
print(f"\nTest Started: {datetime.now()}\n")

test_results = {}

# Test 1: Configuration
print("Test 1: Configuration Module")
try:
    from config import config
    print("✓ Configuration loaded successfully")
    print(f"  Assets: {config.data.assets}")
    print(f"  Timeframe: {config.data.timeframe}")
    test_results['config'] = True
except Exception as e:
    print(f"✗ Configuration test failed: {e}")
    test_results['config'] = False

# Test 2: Utils
print("\nTest 2: Utilities Module")
try:
    from utils import (
        setup_logger, calculate_returns, calculate_volatility,
        normalize_rolling, train_test_split_temporal
    )
    
    # Test calculation functions
    prices = pd.Series([100, 101, 102, 103, 104])
    returns = calculate_returns(prices, method='log')
    volatility = calculate_volatility(returns, window=3)
    
    assert len(returns) == len(prices)
    assert len(volatility) == len(prices)
    
    print("✓ Utilities module working")
    print(f"  Returns calculated: {returns[1]:.4f}")
    print(f"  Volatility calculated: {volatility.iloc[-1]:.4f}")
    
    # Verify assertions passed
    assert len(returns) == len(prices), "Returns length mismatch"
    assert len(volatility) == len(prices), "Volatility length mismatch"
    
    test_results['utils'] = True
except Exception as e:
    print(f"✗ Utilities test failed: {e}")
    test_results['utils'] = False

# Test 3: Feature Engineering
print("\nTest 3: Feature Engineering Module")
try:
    from feature_engineering import FeatureEngineer
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=500, freq='1h')
    returns = np.random.normal(0.0001, 0.02, 500)
    prices = 100 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'open': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': np.random.uniform(1000, 5000, 500)
    })
    df = df.set_index(dates)
    
    # Create features
    engineer = FeatureEngineer()
    df_features = engineer.create_all_features(df)
    
    print("✓ Feature engineering working")
    print(f"  Features created: {df_features.shape[1]} columns")
    print(f"  Observations: {len(df_features)}")
    test_results['feature_engineering'] = True
except Exception as e:
    print(f"✗ Feature engineering test failed: {e}")
    test_results['feature_engineering'] = False

# Test 4: Regime Detection
print("\nTest 4: Regime Detection Module")
try:
    from regime_detection import RegimeDetector
    
    # Create sample data with regime switching
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=1000, freq='1h')
    
    returns = np.zeros(1000)
    regime = 0
    for i in range(1, 1000):
        if np.random.random() < 0.01:  # 1% chance of regime switch
            regime = np.random.randint(0, 3)
        
        # Different distributions for each regime
        if regime == 0:
            returns[i] = np.random.normal(0.0005, 0.01)  # Bull regime
        elif regime == 1:
            returns[i] = np.random.normal(-0.0005, 0.02)  # Bear regime
        else:
            returns[i] = np.random.normal(0.0, 0.005)  # Range-bound regime
    
    df = pd.DataFrame({
        'close': 100 * np.exp(np.cumsum(returns)),
        'return_1h': returns
    })
    df = df.set_index(dates)
    
    # Detect regimes
    detector = RegimeDetector()
    df_regimes = detector.detect_all_regimes(df)
    
    print("✓ Regime detection working")
    print(f"  Regimes detected: {len([col for col in df_regimes.columns if 'regime' in col])}")
    print(f"  Regime distribution: {df_regimes['hmm_regime'].value_counts().to_dict()}")
    test_results['regime_detection'] = True
except Exception as e:
    print(f"✗ Regime detection test failed: {e}")
    test_results['regime_detection'] = False

# Test 5: Models
print("\nTest 5: Models Module")
try:
    from models import (
        create_model, PersistenceModel, MovingAverageModel,
        GradientBoostingQuantileModel
    )
    
    # Create sample data
    np.random.seed(42)
    n_samples = 200
    
    X = pd.DataFrame({
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.randn(n_samples)
    })
    
    y = np.random.randn(n_samples) * 0.02
    
    train_size = 150
    if isinstance(X, pd.DataFrame):
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    else:
        X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Test baseline models
    persistence = create_model('persistence')
    persistence.fit(X_train, y_train)
    pred_persistence = persistence.predict(X_test)
    
    ma_model = create_model('moving_average', window=24)
    ma_model.fit(X_train, y_train)
    pred_ma = ma_model.predict(X_test)
    
    # Test tactical model
    gb_model = create_model('gb_quantile', quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    gb_model.fit(X_train, y_train)
    pred_gb = gb_model.predict(X_test)
    proba_gb = gb_model.predict_proba(X_test)
    
    print("✓ Models working")
    print(f"  Persistence prediction: {pred_persistence[0]:.6f}")
    print(f"  GB prediction: {pred_gb[0]:.6f}")
    print(f"  GB prediction interval (90%): [{proba_gb[0, 0]:.6f}, {proba_gb[0, -1]:.6f}]")
    test_results['models'] = True
except Exception as e:
    print(f"✗ Models test failed: {e}")
    test_results['models'] = False

# Test 6: Walk-Forward Validation
print("\nTest 6: Walk-Forward Validation Module")
try:
    from walk_forward_validation import WalkForwardValidator
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=1500, freq='1h')
    
    n_features = 10
    X = np.random.randn(1500, n_features)
    
    # Create some signal
    signal = np.sum(X[:, :3], axis=1) * 0.001
    noise = np.random.randn(1500) * 0.02
    y = signal + noise
    
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols, index=dates)
    df['target_return'] = y
    df['regime'] = np.random.randint(0, 3, 1500)
    
    # Define model configurations
    model_configs = {
        'persistence': {},
        'moving_average': {'window': 24},
        'gb_quantile': {'quantiles': [0.1, 0.25, 0.5, 0.75, 0.9]}
    }
    
    # Create validator
    validator = WalkForwardValidator(
        initial_train_size=500,
        step_size=100,
        min_train_size=300
    )
    
    # Run validation
    results = validator.validate(
        df=df,
        feature_cols=feature_cols,
        target_col='target_return',
        model_configs=model_configs,
        regime_col='regime'
    )
    
    summary_df = validator.summarize_results(results)
    
    print("✓ Walk-forward validation working")
    print(f"  Windows validated: {len(results['windows'])}")
    print(f"  Models tested: {len(results['metrics'])}")
    print(f"  Best model (RMSE): {summary_df.iloc[0]['Model']}")
    test_results['walk_forward'] = True
except Exception as e:
    print(f"✗ Walk-forward validation test failed: {e}")
    test_results['walk_forward'] = False

# Test 7: Evaluation
print("\nTest 7: Evaluation Module")
try:
    from evaluation import ModelEvaluator
    
    # Create sample predictions
    np.random.seed(42)
    n_samples = 300
    
    y_true = np.random.randn(n_samples) * 0.02
    predictions = {
        'model_a': y_true + np.random.randn(n_samples) * 0.01,
        'model_b': y_true + np.random.randn(n_samples) * 0.015
    }
    
    # Create evaluator
    evaluator = ModelEvaluator()
    
    # Calculate metrics
    results = {}
    for model_name, pred in predictions.items():
        metrics = evaluator.calculate_metrics(y_true, pred)
        results[model_name] = metrics
    
    print("✓ Evaluation working")
    for model_name, metrics in results.items():
        print(f"  {model_name}: MAE={metrics['mae']:.6f}, RMSE={metrics['rmse']:.6f}")
    test_results['evaluation'] = True
except Exception as e:
    print(f"✗ Evaluation test failed: {e}")
    test_results['evaluation'] = False

# Summary
print("\n" + "="*80)
print("TEST SUMMARY")
print("="*80)

passed = sum(test_results.values())
total = len(test_results)

print(f"\nTests Passed: {passed}/{total}")

for test_name, passed in test_results.items():
    status = "✓ PASSED" if passed else "✗ FAILED"
    print(f"  {test_name:20s}: {status}")

print(f"\nTest Completed: {datetime.now()}")

if passed == total:
    print("\n🎉 All tests passed! System is ready to use.")
    sys.exit(0)
else:
    print(f"\n⚠️  {total - passed} test(s) failed. Please check errors above.")
    sys.exit(1)