"""
Configuration module for cryptocurrency prediction system.
All hyperparameters and system settings are defined here.
"""
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from datetime import datetime

@dataclass
class DataConfig:
    """Data ingestion and storage configuration."""
    # Data source settings
    base_url: str = "https://api.binance.com/api/v3"
    assets: List[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    timeframe: str = "1h"  # 1h, 4h, 1d
    
    # Data range
    start_date: str = "2022-01-01"
    end_date: str = None  # Will default to current date
    
    # Data storage
    data_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    cache_enabled: bool = True
    
    # Data quality checks
    max_missing_pct: float = 0.05  # Max % missing data allowed

@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    # Return calculations
    return_type: str = "log"  # 'log' or 'simple'
    prediction_horizon: int = 4  # Hours ahead
    
    # Rolling windows
    short_window: int = 12   # 12 hours
    medium_window: int = 24  # 24 hours (1 day)
    long_window: int = 168   # 168 hours (1 week)
    
    # Technical indicators
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    
    # Feature selection
    max_lag_order: int = 5
    include_volume: bool = True
    include_volatility: bool = True
    
    # Normalization
    normalization_method: str = "rolling"  # 'rolling', 'global', 'none'
    norm_window: int = 500

@dataclass
class RegimeConfig:
    """Regime detection configuration."""
    # HMM settings
    n_regimes: int = 3  # Number of regimes to detect
    hmm_iterations: int = 100
    hmm_random_state: int = 42
    min_obs_per_regime: int = 50   # Minimum observations per regime
    
    # Trend detection
    trend_window: int = 24  # Hours
    trend_threshold: float = 0.01  # 1% threshold
    
    # Volatility clustering
    vol_window: int = 24
    vol_threshold_high: float = 0.02  # 2% daily vol
    vol_threshold_low: float = 0.005  # 0.5% daily vol
    
    # Regime features
    use_hmm_regimes: bool = True
    use_trend_regimes: bool = True
    use_vol_regimes: bool = True

@dataclass
class ModelConfig:
    """Model configuration."""
    # Training settings
    test_size: float = 0.2
    random_state: int = 42
    
    # Walk-forward validation
    initial_train_size: int = 2000  # Initial training observations
    step_size: int = 168  # Re-train every week (168 hours)
    min_train_size: int = 1000  # Minimum training size after rolling
    
    # Baseline models
    use_persistence: bool = True
    use_ma_model: bool = True
    use_arima: bool = False  # Can be slow, optional
    
    # Tactical model (Gradient Boosting)
    gb_n_estimators: int = 200
    gb_max_depth: int = 5
    gb_learning_rate: float = 0.05
    gb_subsample: float = 0.8
    gb_random_state: int = 42
    
    # Experimental model (LSTM)
    lstm_units: int = 64
    lstm_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    lstm_early_stopping_patience: int = 10
    
    # Probabilistic forecasting
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9])
    prediction_interval: float = 0.9  # 90% prediction interval
    mc_samples: int = 100  # Monte Carlo samples for uncertainty

@dataclass
class EvaluationConfig:
    """Evaluation and reporting configuration."""
    # Metrics
    metrics: List[str] = field(default_factory=lambda: [
        "mae", "rmse", "directional_accuracy", 
        "coverage", "sharp_ratio"
    ])
    
    # Reporting
    output_dir: str = "results"
    plots_dir: str = "results/plots"
    logs_dir: str = "results/logs"
    
    # Visualization
    plot_sample_size: int = 500  # Number of points to plot
    plot_regime_colors: Dict[int, str] = field(default_factory=lambda: {
        0: "green",   # Bull/trending
        1: "red",     # Bear/volatile
        2: "blue"     # Range-bound/low vol
    })
    
    # Performance thresholds
    min_directional_acc: float = 0.51  # Above random
    min_coverage: float = 0.85  # Minimum interval coverage

@dataclass
class SystemConfig:
    """Main system configuration."""
    # System settings
    project_name: str = "crypto_prediction_system"
    version: str = "1.0.0"
    
    # Reproducibility
    random_seed: int = 42
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    regimes: RegimeConfig = field(default_factory=RegimeConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Set default end date to current time
        if self.data.end_date is None:
            self.data.end_date = datetime.now().strftime("%Y-%m-%d")
        
        # Create directories
        os.makedirs(self.data.data_dir, exist_ok=True)
        os.makedirs(self.data.processed_dir, exist_ok=True)
        os.makedirs(self.evaluation.output_dir, exist_ok=True)
        os.makedirs(self.evaluation.plots_dir, exist_ok=True)
        os.makedirs(self.evaluation.logs_dir, exist_ok=True)
        
        # Set random seeds
        import numpy as np
        import random
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

# Global configuration instance
config = SystemConfig()