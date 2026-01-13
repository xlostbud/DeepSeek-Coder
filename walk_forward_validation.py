"""
Walk-forward validation module for cryptocurrency prediction.
Implements rolling/expanding window validation with strict temporal separation.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from config import config
from models import create_model, BaseModel
from utils import logger, save_to_pickle, load_from_pickle, train_test_split_temporal

class WalkForwardValidator:
    """
    Walk-forward validation with strict temporal separation.
    Simulates real-time trading scenario with periodic retraining.
    """
    
    def __init__(
        self,
        initial_train_size: int = None,
        step_size: int = None,
        min_train_size: int = None
    ):
        """
        Initialize walk-forward validator.
        
        Args:
            initial_train_size: Initial training window size
            step_size: Step size between validations
            min_train_size: Minimum training size after rolling
        """
        self.initial_train_size = initial_train_size or config.models.initial_train_size
        self.step_size = step_size or config.models.step_size
        self.min_train_size = min_train_size or config.models.min_train_size
        
        logger.info(f"Initialized WalkForwardValidator")
        logger.info(f"  Initial train size: {self.initial_train_size}")
        logger.info(f"  Step size: {self.step_size}")
        logger.info(f"  Min train size: {self.min_train_size}")
        
        self.results = {}
        self.models_trained = 0
    
    def create_windows(
        self,
        df: pd.DataFrame
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """
        Create walk-forward windows.
        
        Args:
            df: DataFrame indexed by timestamp
        
        Returns:
            List of (train_start, train_end, test_start, test_end) tuples
        """
        windows = []
        n_samples = len(df)
        
        # Initial window
        train_end_idx = self.initial_train_size
        test_end_idx = min(train_end_idx + self.step_size, n_samples)
        
        while train_end_idx < n_samples - self.step_size:
            # Get timestamps
            train_start = df.index[train_end_idx - self.initial_train_size]
            train_end = df.index[train_end_idx - 1]
            test_start = df.index[train_end_idx]
            test_end = df.index[test_end_idx - 1]
            
            windows.append((train_start, train_end, test_start, test_end))
            
            # Move window forward
            train_end_idx += self.step_size
            test_end_idx = min(train_end_idx + self.step_size, n_samples)
            
            # Reduce train size if we're near the end (rolling window)
            current_train_size = self.initial_train_size
            if train_end_idx - self.min_train_size > 0:
                current_train_size = max(self.min_train_size, train_end_idx - (n_samples - self.step_size))
        
        logger.info(f"Created {len(windows)} walk-forward windows")
        return windows
    
    def validate(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        model_configs: Dict[str, Dict],
        regime_col: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform walk-forward validation.
        
        Args:
            df: DataFrame with features and target
            feature_cols: List of feature column names
            target_col: Target column name
            model_configs: Dictionary of model configurations
            regime_col: Optional regime column for regime-specific analysis
        
        Returns:
            Dictionary with validation results
        """
        logger.info("Starting walk-forward validation...")
        
        # Create windows
        windows = self.create_windows(df)
        
        # Initialize results storage
        results = {
            'windows': windows,
            'predictions': {},
            'metrics': {},
            'regime_metrics': {},
            'timestamps': []
        }
        
        # Initialize models
        models = {}
        for model_name, model_config in model_configs.items():
            try:
                models[model_name] = create_model(model_name, **model_config)
                results['predictions'][model_name] = []
                results['metrics'][model_name] = {
                    'mae': [],
                    'rmse': [],
                    'directional_accuracy': [],
                    'coverage': []
                }
                if regime_col:
                    results['regime_metrics'][model_name] = {}
            except Exception as e:
                logger.error(f"Failed to initialize model {model_name}: {e}")
                continue
        
        # Walk-forward validation
        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            logger.info(f"\nWindow {i+1}/{len(windows)}: {train_start} to {test_end}")
            
            # Get train and test data
            train_mask = (df.index >= train_start) & (df.index <= train_end)
            test_mask = (df.index >= test_start) & (df.index <= test_end)
            
            X_train = df.loc[train_mask, feature_cols]
            y_train = df.loc[train_mask, target_col]
            X_test = df.loc[test_mask, feature_cols]
            y_test = df.loc[test_mask, target_col]
            
            # Store timestamps
            results['timestamps'].extend(df.loc[test_mask].index.tolist())
            
            # Evaluate each model
            for model_name, model in models.items():
                try:
                    # Fit model
                    model.fit(X_train, y_train)
                    self.models_trained += 1
                    
                    # Make predictions
                    predictions = model.predict(X_test)
                    proba_predictions = model.predict_proba(X_test)
                    
                    # Store predictions
                    results['predictions'][model_name].extend(predictions.tolist())
                    
                    # Calculate metrics
                    mae = np.mean(np.abs(predictions - y_test))
                    rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
                    directional_acc = np.mean(
                        ((predictions > 0) == (y_test > 0)).astype(float)
                    )
                    
                    # Calculate coverage
                    lower = proba_predictions[:, 0]  # 10th percentile
                    upper = proba_predictions[:, -1]  # 90th percentile
                    coverage = np.mean((y_test >= lower) & (y_test <= upper))
                    
                    # Store metrics
                    results['metrics'][model_name]['mae'].append(mae)
                    results['metrics'][model_name]['rmse'].append(rmse)
                    results['metrics'][model_name]['directional_accuracy'].append(directional_acc)
                    results['metrics'][model_name]['coverage'].append(coverage)
                    
                    # Regime-specific metrics
                    if regime_col and regime_col in df.columns:
                        for regime in df.loc[test_mask, regime_col].unique():
                            regime_mask = df.loc[test_mask, regime_col] == regime
                            y_regime = y_test[regime_mask]
                            pred_regime = predictions[regime_mask]
                            
                            if regime not in results['regime_metrics'][model_name]:
                                results['regime_metrics'][model_name][regime] = {
                                    'mae': [],
                                    'rmse': [],
                                    'directional_accuracy': []
                                }
                            
                            results['regime_metrics'][model_name][regime]['mae'].append(
                                np.mean(np.abs(pred_regime - y_regime))
                            )
                            results['regime_metrics'][model_name][regime]['rmse'].append(
                                np.sqrt(np.mean((pred_regime - y_regime) ** 2))
                            )
                            results['regime_metrics'][model_name][regime]['directional_accuracy'].append(
                                np.mean(((pred_regime > 0) == (y_regime > 0)).astype(float))
                            )
                    
                    logger.info(f"  {model_name}: MAE={mae:.6f}, RMSE={rmse:.6f}, "
                              f"DirAcc={directional_acc:.3f}, Coverage={coverage:.3f}")
                    
                except Exception as e:
                    logger.error(f"Error in model {model_name} for window {i+1}: {e}")
                    continue
        
        # Convert lists to arrays
        for model_name in results['predictions']:
            results['predictions'][model_name] = np.array(results['predictions'][model_name])
        
        self.results = results
        logger.info(f"\nWalk-forward validation complete: {self.models_trained} models trained")
        
        return results
    
    def summarize_results(self, results: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        Summarize walk-forward validation results.
        
        Args:
            results: Optional results dictionary (uses stored results if not provided)
        
        Returns:
            DataFrame with summary statistics
        """
        if results is None:
            results = self.results
        
        if not results:
            logger.warning("No results to summarize")
            return pd.DataFrame()
        
        summary_data = []
        
        for model_name in results['metrics']:
            metrics = results['metrics'][model_name]
            
            summary_data.append({
                'Model': model_name,
                'MAE_Mean': np.mean(metrics['mae']),
                'MAE_Std': np.std(metrics['mae']),
                'RMSE_Mean': np.mean(metrics['rmse']),
                'RMSE_Std': np.std(metrics['rmse']),
                'Directional_Acc_Mean': np.mean(metrics['directional_accuracy']),
                'Directional_Acc_Std': np.std(metrics['directional_accuracy']),
                'Coverage_Mean': np.mean(metrics['coverage']),
                'Coverage_Std': np.std(metrics['coverage'])
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('RMSE_Mean')
        
        logger.info("\nWalk-Forward Validation Summary:")
        logger.info(f"\n{summary_df.to_string()}")
        
        return summary_df
    
    def get_regime_summary(self, results: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """
        Get regime-specific performance summary.
        
        Args:
            results: Optional results dictionary
        
        Returns:
            DataFrame with regime-specific statistics
        """
        if results is None:
            results = self.results
        
        if not results or not results.get('regime_metrics'):
            logger.warning("No regime metrics to summarize")
            return pd.DataFrame()
        
        regime_data = []
        
        for model_name, regime_metrics in results['regime_metrics'].items():
            for regime, metrics in regime_metrics.items():
                regime_data.append({
                    'Model': model_name,
                    'Regime': regime,
                    'MAE_Mean': np.mean(metrics['mae']),
                    'RMSE_Mean': np.mean(metrics['rmse']),
                    'Directional_Acc_Mean': np.mean(metrics['directional_accuracy']),
                    'N_Windows': len(metrics['mae'])
                })
        
        regime_df = pd.DataFrame(regime_data)
        
        logger.info("\nRegime-Specific Performance:")
        logger.info(f"\n{regime_df.to_string()}")
        
        return regime_df

def main():
    """Test walk-forward validation."""
    from utils import print_section_header
    
    print_section_header("Walk-Forward Validation")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=5000, freq='1h')
    
    # Generate synthetic features and target
    n_features = 20
    X = np.random.randn(5000, n_features)
    
    # Create some signal in features
    signal = np.sum(X[:, :5], axis=1) * 0.001
    noise = np.random.randn(5000) * 0.02
    y = signal + noise
    
    # Create DataFrame
    feature_cols = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols, index=dates)
    df['target_return'] = y
    df['regime'] = np.random.randint(0, 3, 5000)  # 3 regimes
    
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Define model configurations
    model_configs = {
        'persistence': {},
        'moving_average': {'window': 24},
        'gb_quantile': {'quantiles': [0.1, 0.25, 0.5, 0.75, 0.9]}
    }
    
    # Try to add LSTM if available
    try:
        import tensorflow as tf
        model_configs['lstm'] = {
            'units': 32,
            'layers': 1,
            'dropout': 0.2,
            'sequence_length': 24
        }
        print("\nLSTM model included in validation")
    except ImportError:
        print("\nLSTM model not available (TensorFlow not installed)")
    
    # Create validator
    validator = WalkForwardValidator(
        initial_train_size=1000,
        step_size=168,  # Weekly
        min_train_size=500
    )
    
    # Run validation
    results = validator.validate(
        df=df,
        feature_cols=feature_cols,
        target_col='target_return',
        model_configs=model_configs,
        regime_col='regime'
    )
    
    # Summarize results
    summary_df = validator.summarize_results(results)
    
    # Regime-specific summary
    regime_df = validator.get_regime_summary(results)
    
    print("\n" + "="*80)
    print("KEY FINDINGS:")
    print("="*80)
    print(f"1. Best model (by RMSE): {summary_df.iloc[0]['Model']}")
    print(f"2. Best directional accuracy: {summary_df.loc[summary_df['Directional_Acc_Mean'].idxmax(), 'Model']}")
    print(f"3. Average coverage: {summary_df['Coverage_Mean'].mean():.3f}")
    print(f"4. Total windows validated: {len(results['windows'])}")
    print(f"5. Models trained: {validator.models_trained}")
    
    # Check if any model beats baseline
    baseline_rmse = summary_df[summary_df['Model'] == 'persistence']['RMSE_Mean'].values[0]
    best_rmse = summary_df['RMSE_Mean'].min()
    
    if best_rmse < baseline_rmse:
        improvement = (baseline_rmse - best_rmse) / baseline_rmse * 100
        print(f"\n✓ Best model improves over baseline by {improvement:.2f}%")
    else:
        print(f"\n✗ No model improves over baseline")
    
    return results, summary_df, regime_df

if __name__ == "__main__":
    results, summary_df, regime_df = main()