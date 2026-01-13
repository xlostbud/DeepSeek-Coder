"""
Main pipeline for cryptocurrency prediction system.
Orchestrates all components: data ingestion, feature engineering, regime detection,
model training, walk-forward validation, and evaluation.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from config import config
from utils import logger, print_section_header, save_to_json
from data_ingestion import DataProcessor
from feature_engineering import FeatureEngineer
from regime_detection import RegimeDetector
from walk_forward_validation import WalkForwardValidator
from evaluation import ModelEvaluator
from models import create_model

class CryptoPredictionPipeline:
    """
    Complete cryptocurrency prediction pipeline.
    """
    
    def __init__(self):
        """Initialize pipeline components."""
        self.data_processor = DataProcessor()
        self.feature_engineer = FeatureEngineer()
        self.regime_detector = RegimeDetector()
        self.validator = WalkForwardValidator()
        self.evaluator = ModelEvaluator()
        
        self.raw_data = {}
        self.feature_data = {}
        self.regime_data = {}
        self.validation_results = {}
        
        logger.info("Initialized CryptoPredictionPipeline")
    
    def run(
        self,
        symbols: Optional[List[str]] = None,
        retrain: bool = False,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete pipeline.
        
        Args:
            symbols: List of symbols to process (uses config default if None)
            retrain: Whether to retrain models from scratch
            save_results: Whether to save results to disk
        
        Returns:
            Dictionary with all results
        """
        print_section_header("CRYPTOCURRENCY PREDICTION PIPELINE")
        
        # Use default symbols if not specified
        if symbols is None:
            symbols = config.data.assets
        
        results = {
            'symbols': symbols,
            'timestamp': pd.Timestamp.now().isoformat(),
            'config': {
                'prediction_horizon': config.features.prediction_horizon,
                'initial_train_size': config.models.initial_train_size,
                'step_size': config.models.step_size
            }
        }
        
        # Phase 1: Data Ingestion
        print_section_header("Phase 1: Data Ingestion")
        self.raw_data = self._data_ingestion_phase(symbols, retrain)
        
        if not self.raw_data:
            logger.error("Data ingestion failed. Aborting pipeline.")
            return results
        
        # Process each symbol
        for symbol in symbols:
            if symbol not in self.raw_data:
                logger.warning(f"Skipping {symbol} (no data available)")
                continue
            
            logger.info(f"\n{'='*80}")
            logger.info(f"PROCESSING {symbol}")
            logger.info(f"{'='*80}")
            
            try:
                # Phase 2: Feature Engineering
                print_section_header(f"Phase 2: Feature Engineering - {symbol}")
                feature_data = self._feature_engineering_phase(symbol)
                self.feature_data[symbol] = feature_data
                
                # Phase 3: Regime Detection
                print_section_header(f"Phase 3: Regime Detection - {symbol}")
                regime_data = self._regime_detection_phase(feature_data, symbol)
                self.regime_data[symbol] = regime_data
                
                # Phase 4: Walk-Forward Validation
                print_section_header(f"Phase 4: Walk-Forward Validation - {symbol}")
                validation_results = self._validation_phase(regime_data, symbol)
                self.validation_results[symbol] = validation_results
                
                # Phase 5: Evaluation
                print_section_header(f"Phase 5: Evaluation - {symbol}")
                evaluation_results = self._evaluation_phase(validation_results, symbol)
                
                # Store results
                results[symbol] = {
                    'validation': validation_results,
                    'evaluation': evaluation_results
                }
                
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")
                continue
        
        # Phase 6: Final Report
        print_section_header("Phase 6: Final Report")
        final_report = self._generate_final_report(results)
        
        if save_results:
            self._save_all_results(results)
        
        return results
    
    def _data_ingestion_phase(
        self, 
        symbols: List[str], 
        retrain: bool
    ) -> Dict[str, pd.DataFrame]:
        """Phase 1: Data Ingestion"""
        logger.info("Starting data ingestion...")
        
        data_dict = {}
        
        for symbol in symbols:
            # Try to load from cache if not retraining
            if not retrain:
                data_dict = self.data_processor.load_processed_data(
                    symbols=[symbol],
                    interval=config.data.timeframe,
                    start_date=config.data.start_date,
                    end_date=config.data.end_date
                )
            
            # Fetch if not in cache or retraining
            if symbol not in data_dict:
                logger.info(f"Fetching fresh data for {symbol}")
                data_dict = self.data_processor.fetch_and_process(
                    symbols=[symbol],
                    interval=config.data.timeframe,
                    start_date=config.data.start_date,
                    end_date=config.data.end_date,
                    save_data=True
                )
            
            if symbol in data_dict:
                logger.info(f"Loaded {len(data_dict[symbol])} observations for {symbol}")
                data_dict[symbol] = data_dict[symbol].copy()
        
        return data_dict
    
    def _feature_engineering_phase(
        self, 
        symbol: str
    ) -> pd.DataFrame:
        """Phase 2: Feature Engineering"""
        logger.info("Creating features...")
        
        df = self.raw_data[symbol].copy()
        
        # Create all features
        df_features = self.feature_engineer.create_all_features(df)
        
        # Prepare model data
        X, y, feature_cols = self.feature_engineer.prepare_model_data(df_features)
        
        # Store metadata
        df_features['symbol'] = symbol
        df_features['feature_columns'] = str(feature_cols)
        
        logger.info(f"Feature engineering complete: {len(df_features)} observations, {len(feature_cols)} features")
        
        return df_features
    
    def _regime_detection_phase(
        self, 
        df: pd.DataFrame,
        symbol: str
    ) -> pd.DataFrame:
        """Phase 3: Regime Detection"""
        logger.info("Detecting market regimes...")
        
        # Detect regimes
        df_regimes = self.regime_detector.detect_all_regimes(df)
        
        # Create regime features
        df_regimes = self.regime_detector.create_regime_features(df_regimes)
        
        # Visualize regimes
        regime_plot_path = f"{config.evaluation.plots_dir}/{symbol}_regimes.png"
        self.regime_detector.visualize_regimes(
            df_regimes,
            regime_col='hmm_regime',
            save_path=regime_plot_path
        )
        
        # Get regime statistics
        regime_stats = self.regime_detector.get_regime_statistics(df_regimes)
        
        logger.info("Regime detection complete")
        
        return df_regimes
    
    def _validation_phase(
        self,
        df: pd.DataFrame,
        symbol: str
    ) -> Dict[str, Any]:
        """Phase 4: Walk-Forward Validation"""
        logger.info("Running walk-forward validation...")
        
        # Get feature columns
        feature_cols = self.feature_engineer.get_feature_columns(df)
        
        # Define model configurations
        model_configs = {
            'persistence': {},
            'moving_average': {'window': 24},
            'gb_quantile': {'quantiles': config.models.quantiles}
        }
        
        # Add LSTM if available
        try:
            import tensorflow as tf
            model_configs['lstm'] = {
                'units': config.models.lstm_units,
                'layers': config.models.lstm_layers,
                'dropout': config.models.lstm_dropout,
                'sequence_length': 24
            }
            logger.info("LSTM model included in validation")
        except ImportError:
            logger.info("LSTM model not available (TensorFlow not installed)")
        
        # Run validation
        results = self.validator.validate(
            df=df,
            feature_cols=feature_cols,
            target_col='target_return',
            model_configs=model_configs,
            regime_col='hmm_regime'
        )
        
        # Summarize results
        summary_df = self.validator.summarize_results(results)
        regime_df = self.validator.get_regime_summary(results)
        
        logger.info("Walk-forward validation complete")
        
        return {
            'results': results,
            'summary': summary_df,
            'regime_summary': regime_df
        }
    
    def _evaluation_phase(
        self,
        validation_results: Dict[str, Any],
        symbol: str
    ) -> Dict[str, Any]:
        """Phase 5: Evaluation"""
        logger.info("Evaluating predictions...")
        
        results = validation_results['results']
        summary = validation_results['summary']
        
        # Get predictions and true values
        timestamps = pd.DatetimeIndex(results['timestamps'])
        y_true = df_data = self.regime_data[symbol].loc[timestamps, 'target_return'].values
        
        evaluation_results = {}
        
        for model_name in results['predictions']:
            y_pred = results['predictions'][model_name]
            
            # Note: We don't have full probabilistic predictions stored in walk-forward
            # We'll calculate metrics from point predictions
            metrics = self.evaluator.calculate_metrics(y_true, y_pred)
            evaluation_results[model_name] = metrics
        
        # Create performance visualization
        performance_plot_path = f"{config.evaluation.plots_dir}/{symbol}_performance.png"
        
        # Reconstruct predictions dictionary
        predictions_dict = {name: results['predictions'][name] for name in results['predictions']}
        
        self.evaluator.create_performance_visualization(
            timestamps=timestamps,
            y_true=y_true,
            predictions=predictions_dict,
            regime_labels=self.regime_data[symbol].loc[timestamps, 'hmm_regime'].values,
            save_path=performance_plot_path,
            n_points=config.evaluation.plot_sample_size
        )
        
        # Generate report
        report_path = f"{config.evaluation.output_dir}/{symbol}_report.txt"
        report_text = self.evaluator.generate_report(
            results=evaluation_results,
            summary_df=summary,
            regime_summary=validation_results.get('regime_summary'),
            save_path=report_path
        )
        
        logger.info("Evaluation complete")
        
        return {
            'metrics': evaluation_results,
            'report_path': report_path
        }
    
    def _generate_final_report(self, results: Dict[str, Any]) -> str:
        """Phase 6: Generate Final Report"""
        logger.info("Generating final report...")
        
        report = []
        report.append("="*80)
        report.append("CRYPTOCURRENCY PREDICTION SYSTEM - FINAL REPORT")
        report.append("="*80)
        report.append(f"\nGenerated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nSymbols Processed: {', '.join(results['symbols'])}")
        
        # Aggregate results across symbols
        all_summaries = []
        for symbol in results['symbols']:
            if symbol in results and 'validation' in results[symbol]:
                summary = results[symbol]['validation']['summary']
                summary['Symbol'] = symbol
                all_summaries.append(summary)
        
        if all_summaries:
            combined_summary = pd.concat(all_summaries, ignore_index=True)
            
            report.append(f"\n{'='*80}")
            report.append("AGGREGATE PERFORMANCE ACROSS SYMBOLS")
            report.append(f"{'='*80}")
            report.append(f"\n{combined_summary.to_string(index=False)}")
            
            # Best overall model
            best_model = combined_summary.loc[combined_summary['RMSE_Mean'].idxmin(), 'Model']
            report.append(f"\n\nBest Overall Model: {best_model}")
        
        # Limitations
        report.append(f"\n{'='*80}")
        report.append("SYSTEM LIMITATIONS")
        report.append(f"{'='*80}")
        report.append("\n1. No transaction costs modeled")
        report.append("2. Market efficiency assumed")
        report.append("3. Past performance ≠ future results")
        report.append("4. Overfitting risk with complex models")
        report.append("5. Limited feature set (no sentiment, on-chain data)")
        
        report_text = "\n".join(report)
        print(report_text)
        
        # Save final report
        final_report_path = f"{config.evaluation.output_dir}/final_report.txt"
        with open(final_report_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Final report saved to {final_report_path}")
        
        return report_text
    
    def _save_all_results(self, results: Dict[str, Any]) -> None:
        """Save all results to disk"""
        logger.info("Saving results to disk...")
        
        # Save results as JSON
        results_path = f"{config.evaluation.output_dir}/validation_results.json"
        save_to_json(results, results_path)
        
        logger.info(f"Results saved to {config.evaluation.output_dir}")

def main():
    """Main execution function."""
    print_section_header("CRYPTOCURRENCY PREDICTION SYSTEM")
    
    # Initialize pipeline
    pipeline = CryptoPredictionPipeline()
    
    # Run complete pipeline
    results = pipeline.run(
        symbols=['BTCUSDT'],  # Start with BTC only for faster testing
        retrain=False,
        save_results=True
    )
    
    print_section_header("PIPELINE COMPLETE")
    print("\nAll results saved to:", config.evaluation.output_dir)
    print("Visualizations saved to:", config.evaluation.plots_dir)
    
    return results

if __name__ == "__main__":
    results = main()