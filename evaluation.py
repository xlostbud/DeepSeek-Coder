"""
Evaluation module for cryptocurrency prediction system.
Calculates metrics, creates visualizations, and generates reports.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from config import config
from utils import logger, save_to_json

class ModelEvaluator:
    """Evaluate model predictions and generate reports."""
    
    def __init__(self):
        self.metrics = {}
        logger.info("Initialized ModelEvaluator")
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        prediction_interval: float = 0.9
    ) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            y_pred_proba: Probabilistic predictions (quantiles)
            prediction_interval: Prediction interval coverage
        
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Remove NaN values
        valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]
        
        if len(y_true) == 0:
            logger.error("No valid data for metric calculation")
            return metrics
        
        # Point prediction metrics
        metrics['mae'] = np.mean(np.abs(y_true - y_pred))
        metrics['rmse'] = np.sqrt(np.mean((y_true - y_pred) ** 2))
        metrics['mape'] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        metrics['mean_error'] = np.mean(y_pred - y_true)
        
        # Directional accuracy
        metrics['directional_accuracy'] = np.mean(
            ((y_pred > 0) == (y_true > 0)).astype(float)
        )
        
        # Sign test
        metrics['sign_test'] = np.sum((y_pred > 0) != (y_true > 0))
        
        # Probabilistic metrics
        if y_pred_proba is not None:
            # Coverage
            lower_idx = int((1 - prediction_interval) / 2 * y_pred_proba.shape[1])
            upper_idx = int((1 + prediction_interval) / 2 * y_pred_proba.shape[1])
            
            lower = y_pred_proba[:, lower_idx]
            upper = y_pred_proba[:, upper_idx]
            
            coverage = np.mean((y_true >= lower) & (y_true <= upper))
            metrics['coverage'] = coverage
            
            # Interval width (average)
            metrics['interval_width'] = np.mean(upper - lower)
            
            # Sharpness
            metrics['sharpness'] = np.mean(np.abs(upper - lower))
        
        # Additional metrics
        metrics['n_predictions'] = len(y_true)
        
        return metrics
    
    def evaluate_regime_performance(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        regimes: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate performance by regime.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            regimes: Regime labels
            y_pred_proba: Probabilistic predictions
        
        Returns:
            Dictionary of regime-specific metrics
        """
        regime_metrics = {}
        
        for regime in np.unique(regimes):
            regime_mask = regimes == regime
            
            if np.sum(regime_mask) > 0:
                metrics = self.calculate_metrics(
                    y_true[regime_mask],
                    y_pred[regime_mask],
                    y_pred_proba[regime_mask] if y_pred_proba is not None else None
                )
                
                regime_metrics[f'regime_{regime}'] = metrics
                
                logger.info(f"Regime {regime}: MAE={metrics['mae']:.6f}, "
                          f"DirAcc={metrics['directional_accuracy']:.3f}")
        
        return regime_metrics
    
    def calculate_sharpe_ratio(
        self,
        returns: np.ndarray,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 8760  # Hourly data
    ) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Return series
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year
        
        Returns:
            Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / periods_per_year
        
        if len(returns) < 2 or np.std(excess_returns) == 0:
            return 0.0
        
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods_per_year)
        return sharpe
    
    def create_performance_visualization(
        self,
        timestamps: pd.DatetimeIndex,
        y_true: np.ndarray,
        predictions: Dict[str, np.ndarray],
        predictions_proba: Optional[Dict[str, np.ndarray]] = None,
        regime_labels: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        n_points: int = 500
    ) -> None:
        """
        Create comprehensive performance visualization.
        
        Args:
            timestamps: Timestamps for predictions
            y_true: True values
            predictions: Dictionary of model predictions
            predictions_proba: Dictionary of probabilistic predictions
            regime_labels: Optional regime labels
            save_path: Optional path to save figure
            n_points: Number of points to plot (sample if too many)
        """
        # Sample data if too many points
        if len(timestamps) > n_points:
            indices = np.linspace(0, len(timestamps) - 1, n_points, dtype=int)
            timestamps = timestamps[indices]
            y_true = y_true[indices]
            predictions = {name: pred[indices] for name, pred in predictions.items()}
            if predictions_proba:
                predictions_proba = {name: pred[indices] for name, pred in predictions_proba.items()}
            if regime_labels is not None:
                regime_labels = regime_labels[indices]
        
        # Create figure
        n_models = len(predictions)
        n_rows = (n_models + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(18, 6 * n_rows))
        
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        axes = axes.flatten()
        
        # Plot each model
        for idx, (model_name, pred) in enumerate(predictions.items()):
            ax = axes[idx]
            
            # Plot true values
            ax.plot(timestamps, y_true, label='True', color='black', alpha=0.7, linewidth=1)
            
            # Plot predictions
            ax.plot(timestamps, pred, label=f'{model_name} Predicted', 
                   alpha=0.7, linewidth=1)
            
            # Plot prediction intervals if available
            if predictions_proba and model_name in predictions_proba:
                pred_proba = predictions_proba[model_name]
                lower = pred_proba[:, 0]  # 10th percentile
                upper = pred_proba[:, -1]  # 90th percentile
                
                ax.fill_between(timestamps, lower, upper, alpha=0.2, 
                               label='90% Prediction Interval')
            
            # Color by regime if available
            if regime_labels is not None:
                for regime in np.unique(regime_labels):
                    mask = regime_labels == regime
                    color = config.evaluation.plot_regime_colors.get(int(regime), 'gray')
                    ax.scatter(timestamps[mask], y_true[mask], c=color, 
                              alpha=0.3, s=10, label=f'Regime {regime}')
            
            ax.set_title(f'{model_name} Performance', fontsize=12, fontweight='bold')
            ax.set_xlabel('Time')
            ax.set_ylabel('Returns')
            ax.legend(loc='upper left', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        
        # Remove unused subplots
        for idx in range(n_models, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved performance visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_metrics_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create metrics comparison table.
        
        Args:
            results: Dictionary of model results
            save_path: Optional path to save CSV
        
        Returns:
            DataFrame with metrics comparison
        """
        comparison_data = []
        
        for model_name, metrics in results.items():
            comparison_data.append({
                'Model': model_name,
                'MAE': metrics.get('mae', np.nan),
                'RMSE': metrics.get('rmse', np.nan),
                'MAPE (%)': metrics.get('mape', np.nan),
                'Directional_Accuracy': metrics.get('directional_accuracy', np.nan),
                'Coverage': metrics.get('coverage', np.nan),
                'Interval_Width': metrics.get('interval_width', np.nan),
                'N_Predictions': metrics.get('n_predictions', 0)
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('RMSE')
        
        if save_path:
            comparison_df.to_csv(save_path, index=False)
            logger.info(f"Saved metrics comparison to {save_path}")
        
        return comparison_df
    
    def generate_report(
        self,
        results: Dict[str, Any],
        summary_df: pd.DataFrame,
        regime_df: Optional[pd.DataFrame] = None,
        save_path: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            results: Validation results dictionary
            summary_df: Summary DataFrame
            regime_df: Optional regime-specific DataFrame
            save_path: Optional path to save report
        
        Returns:
            Report text
        """
        report = []
        report.append("="*80)
        report.append("CRYPTOCURRENCY PREDICTION SYSTEM - EVALUATION REPORT")
        report.append("="*80)
        report.append(f"\nGenerated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nSystem Configuration:")
        report.append(f"  - Assets: {', '.join(config.data.assets)}")
        report.append(f"  - Timeframe: {config.data.timeframe}")
        report.append(f"  - Prediction Horizon: {config.features.prediction_horizon} hours")
        report.append(f"  - Initial Train Size: {config.models.initial_train_size}")
        report.append(f"  - Step Size: {config.models.step_size}")
        
        # Overall performance
        report.append(f"\n{'='*80}")
        report.append("OVERALL PERFORMANCE")
        report.append(f"{'='*80}")
        
        for _, row in summary_df.iterrows():
            report.append(f"\n{row['Model'].upper()}:")
            report.append(f"  MAE: {row['MAE_Mean']:.6f} ± {row['MAE_Std']:.6f}")
            report.append(f"  RMSE: {row['RMSE_Mean']:.6f} ± {row['RMSE_Std']:.6f}")
            report.append(f"  Directional Accuracy: {row['Directional_Acc_Mean']:.3f} ± {row['Directional_Acc_Std']:.3f}")
            report.append(f"  Prediction Interval Coverage: {row['Coverage_Mean']:.3f} ± {row['Coverage_Std']:.3f}")
        
        # Find best model
        best_model = summary_df.loc[summary_df['RMSE_Mean'].idxmin(), 'Model']
        baseline_model = 'persistence'
        
        report.append(f"\n{'='*80}")
        report.append("KEY FINDINGS")
        report.append(f"{'='*80}")
        
        if baseline_model in summary_df['Model'].values:
            baseline_rmse = summary_df[summary_df['Model'] == baseline_model]['RMSE_Mean'].values[0]
            best_rmse = summary_df['RMSE_Mean'].min()
            improvement = (baseline_rmse - best_rmse) / baseline_rmse * 100
            
            report.append(f"\n1. Best Model: {best_model}")
            report.append(f"   RMSE: {best_rmse:.6f}")
            
            if improvement > 0:
                report.append(f"   ✓ Improves over baseline by {improvement:.2f}%")
            else:
                report.append(f"   ✗ Does not improve over baseline ({improvement:.2f}%)")
        else:
            report.append(f"\n1. Best Model: {best_model}")
            report.append(f"   RMSE: {best_rmse:.6f}")
        
        # Directional accuracy
        best_dir_model = summary_df.loc[summary_df['Directional_Acc_Mean'].idxmax(), 'Model']
        best_dir_acc = summary_df['Directional_Acc_Mean'].max()
        report.append(f"\n2. Best Directional Accuracy: {best_dir_model}")
        report.append(f"   Accuracy: {best_dir_acc:.3f}")
        
        if best_dir_acc > 0.51:
            report.append(f"   ✓ Above random (0.50)")
        else:
            report.append(f"   ✗ Not significantly above random")
        
        # Coverage
        avg_coverage = summary_df['Coverage_Mean'].mean()
        report.append(f"\n3. Average Prediction Interval Coverage: {avg_coverage:.3f}")
        target_coverage = config.models.prediction_interval
        if abs(avg_coverage - target_coverage) < 0.05:
            report.append(f"   ✓ Close to target ({target_coverage:.2f})")
        else:
            report.append(f"   ⚠ Deviates from target ({target_coverage:.2f})")
        
        # Regime-specific performance
        if regime_df is not None and not regime_df.empty:
            report.append(f"\n{'='*80}")
            report.append("REGIME-SPECIFIC PERFORMANCE")
            report.append(f"{'='*80}")
            
            for model in regime_df['Model'].unique():
                model_regime = regime_df[regime_df['Model'] == model]
                report.append(f"\n{model.upper()}:")
                
                for _, row in model_regime.iterrows():
                    report.append(f"  Regime {row['Regime']}:")
                    report.append(f"    RMSE: {row['RMSE_Mean']:.6f}")
                    report.append(f"    Directional Accuracy: {row['Directional_Acc_Mean']:.3f}")
        
        # Limitations and warnings
        report.append(f"\n{'='*80}")
        report.append("LIMITATIONS AND WARNINGS")
        report.append(f"{'='*80}")
        report.append("\n1. NO TRANSACTION COSTS MODELED")
        report.append("   - Real trading involves fees, slippage, and market impact")
        report.append("   - Profitability CANNOT be assessed from these results")
        report.append("\n2. MARKET EFFICIENCY")
        report.append("   - Cryptocurrency markets are highly efficient")
        report.append("   - Consistent alpha is unlikely without information advantage")
        report.append("\n3. NON-STATIONARITY")
        report.append("   - Market conditions change over time")
        report.append("   - Past performance does not guarantee future results")
        report.append("\n4. OVERFITTING RISK")
        report.append("   - Complex models may overfit to historical patterns")
        report.append("   - Out-of-sample performance may be worse")
        report.append("\n5. DATA LIMITATIONS")
        report.append("   - Using public data only (no privileged information)")
        report.append("   - Limited feature set (sentiment, on-chain data excluded)")
        
        # Recommendations
        report.append(f"\n{'='*80}")
        report.append("RECOMMENDATIONS")
        report.append(f"{'='*80}")
        
        if best_model == baseline_model:
            report.append("\n1. SIMPLER IS BETTER")
            report.append("   - Baseline model performs best")
            report.append("   - Consider avoiding complex models")
        else:
            report.append(f"\n1. USE {best_model.upper()}")
            report.append("   - Best performance in validation")
            report.append("   - Still monitor for degradation")
        
        report.append("\n2. RISK MANAGEMENT")
        report.append("   - Always use prediction intervals")
        report.append("   - Never rely on point estimates alone")
        report.append("   - Implement position sizing and stop-losses")
        
        report.append("\n3. CONTINUOUS MONITORING")
        report.append("   - Track regime transitions")
        report.append("   - Monitor model drift")
        report.append("   - Retrain regularly")
        
        report.append("\n4. CONSERVATIVE EXPECTATIONS")
        report.append("   - Do not expect consistent profits")
        report.append("   - Treat predictions as guidance, not guarantees")
        report.append("   - Prepare for periods of poor performance")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Saved evaluation report to {save_path}")
        
        return report_text

def main():
    """Test evaluation module."""
    from utils import print_section_header
    
    print_section_header("Evaluation Module Testing")
    
    # Create sample predictions
    np.random.seed(42)
    n_samples = 500
    
    y_true = np.random.randn(n_samples) * 0.02
    predictions = {
        'model_a': y_true + np.random.randn(n_samples) * 0.01,
        'model_b': y_true + np.random.randn(n_samples) * 0.015
    }
    
    predictions_proba = {
        'model_a': np.column_stack([
            predictions['model_a'] - 0.03,  # 10th percentile
            predictions['model_a'] - 0.015, # 25th percentile
            predictions['model_a'],         # 50th percentile
            predictions['model_a'] + 0.015, # 75th percentile
            predictions['model_a'] + 0.03   # 90th percentile
        ])
    }
    
    timestamps = pd.date_range(start='2024-01-01', periods=n_samples, freq='1h')
    regimes = np.random.randint(0, 3, n_samples)
    
    # Create evaluator
    evaluator = ModelEvaluator()
    
    # Calculate metrics for each model
    print("\nCalculating metrics...")
    results = {}
    for model_name, pred in predictions.items():
        metrics = evaluator.calculate_metrics(
            y_true, 
            pred,
            predictions_proba.get(model_name)
        )
        results[model_name] = metrics
        print(f"\n{model_name}:")
        print(f"  MAE: {metrics['mae']:.6f}")
        print(f"  RMSE: {metrics['rmse']:.6f}")
        print(f"  Directional Accuracy: {metrics['directional_accuracy']:.3f}")
        print(f"  Coverage: {metrics['coverage']:.3f}")
    
    # Create visualization
    print("\nCreating visualization...")
    os.makedirs('results/plots', exist_ok=True)
    evaluator.create_performance_visualization(
        timestamps=timestamps,
        y_true=y_true,
        predictions=predictions,
        predictions_proba=predictions_proba,
        regime_labels=regimes,
        save_path='results/plots/performance_comparison.png',
        n_points=500
    )
    
    # Create metrics comparison
    comparison_df = evaluator.create_metrics_comparison(results)
    print(f"\nMetrics Comparison:")
    print(comparison_df.to_string(index=False))
    
    # Generate report
    report = evaluator.generate_report(
        results=results,
        summary_df=comparison_df
    )
    print(f"\n{report}")
    
    return results, comparison_df

if __name__ == "__main__":
    import os
    results, comparison_df = main()