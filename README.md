# Cryptocurrency Market Prediction System

A comprehensive, statistically-rigorous prototype for cryptocurrency market prediction with regime detection, probabilistic forecasting, and walk-forward validation.

## ⚠️ Critical Disclaimer

**THIS SYSTEM IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

- **NO TRANSACTION COSTS ARE MODELED** - Real trading involves fees, slippage, and market impact
- **PROFITABILITY CANNOT BE ASSESSED** from these results
- **MARKET EFFICIENCY IS ASSUMED** - No guaranteed alpha or consistent profits expected
- **PAST PERFORMANCE ≠ FUTURE RESULTS** - Cryptocurrency markets are highly non-stationary
- **DO NOT USE FOR LIVE TRADING** - This is a research prototype, not a production system

## System Overview

This system implements a complete cryptocurrency prediction pipeline with:

1. **Data Ingestion** - Fetch OHLCV data from Binance public API
2. **Feature Engineering** - Returns, volatility, technical indicators, regime features
3. **Regime Detection** - Hidden Markov Models, trend detection, volatility clustering
4. **Probabilistic Forecasting** - Quantile regression, prediction intervals, uncertainty modeling
5. **Walk-Forward Validation** - Rolling window validation with strict temporal separation
6. **Multiple Model Comparison** - Baseline, tactical ML, and experimental approaches

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Ingestion Layer                      │
│  - Binance API integration                                   │
│  - Data quality validation                                   │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   Feature Engineering Layer                  │
│  - Price & return features                                  │
│  - Volatility & technical indicators                         │
│  - Time-based features                                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Regime Detection Layer                     │
│  - Hidden Markov Model (HMM)                                 │
│  - Trend vs mean-reversion                                   │
│  - Volatility clustering                                     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              Model Training & Prediction Layer                │
│  - Baseline: Persistence, Moving Average                     │
│  - Tactical: Gradient Boosting with Quantiles               │
│  - Experimental: LSTM with MC Dropout                        │
│  - Probabilistic outputs (intervals, distributions)          │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              Walk-Forward Validation Engine                   │
│  - Rolling window training/inference                         │
│  - Strict temporal separation                                │
│  - Regime-specific performance metrics                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Evaluation & Reporting                     │
│  - MAE, RMSE, directional accuracy                          │
│  - Prediction interval coverage                             │
│  - Regime-specific analysis                                 │
│  - Comprehensive reports                                    │
└─────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd crypto_prediction_system
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. For optional LSTM models (requires TensorFlow):
```bash
pip install tensorflow>=2.13.0
```

## Configuration

All system parameters are configured in `config.py`:

```python
# Data settings
config.data.assets = ['BTCUSDT', 'ETHUSDT']
config.data.timeframe = '1h'
config.data.start_date = '2022-01-01'
config.data.end_date = None  # Uses current date

# Prediction settings
config.features.prediction_horizon = 4  # Hours ahead
config.features.return_type = 'log'  # or 'simple'

# Validation settings
config.models.initial_train_size = 2000
config.models.step_size = 168  # Re-train every week
```

## Usage

### Quick Start

Run the complete pipeline:

```bash
python pipeline.py
```

This will:
1. Fetch data from Binance API
2. Create features
3. Detect market regimes
4. Train and validate models
5. Generate reports and visualizations

### Individual Components

Test individual modules:

```bash
# Test data ingestion
python data_ingestion.py

# Test feature engineering
python feature_engineering.py

# Test regime detection
python regime_detection.py

# Test models
python models.py

# Test walk-forward validation
python walk_forward_validation.py

# Test evaluation
python evaluation.py
```

### Custom Usage

```python
from pipeline import CryptoPredictionPipeline

# Initialize pipeline
pipeline = CryptoPredictionPipeline()

# Run with custom symbols
results = pipeline.run(
    symbols=['BTCUSDT', 'ETHUSDT'],
    retrain=False,
    save_results=True
)

# Access results
for symbol, data in results.items():
    if 'validation' in data:
        summary = data['validation']['summary']
        print(f"\n{symbol} Results:")
        print(summary)
```

## Models

### 1. Baseline Models

**Persistence Model**
- Predicts the last observed return
- Establishes a realistic floor for performance
- No training required

**Moving Average Model**
- Predicts the moving average of recent returns
- Smooths out noise
- Configurable window size

### 2. Tactical Model

**Gradient Boosting with Quantile Regression**
- Tree-based ensemble model
- Predicts multiple quantiles (10%, 25%, 50%, 75%, 90%)
- Provides full prediction intervals
- Robust to outliers and non-linear relationships

### 3. Experimental Model

**LSTM with Monte Carlo Dropout**
- Deep learning approach for sequence modeling
- Uses MC Dropout for uncertainty estimation
- Requires TensorFlow
- Higher computational cost

## Regime Detection

### Methods Implemented

1. **Hidden Markov Model (HMM)**
   - Learns latent market states
   - Automatically determines regime characteristics
   - Primary regime detection method

2. **Trend Detection**
   - Identifies bull/bear/neutral regimes
   - Based on rolling return thresholds
   - Simple and interpretable

3. **Volatility Clustering**
   - Detects high/medium/low volatility regimes
   - Based on rolling standard deviation
   - Captures risk clustering

### Regime Features

Regime labels are:
- Logged and visualized
- Used as model inputs (one-hot encoded)
- Analyzed for regime-specific performance

## Validation

### Walk-Forward Framework

**Why Walk-Forward?**
- Strict temporal separation (no look-ahead bias)
- Simulates real-time trading scenario
- Accounts for non-stationarity
- Periodic retraining like production systems

**Window Configuration**
- Initial training: 2000 observations
- Step size: 168 observations (weekly retraining)
- Rolling window: Minimum 1000 training observations

### Evaluation Metrics

- **MAE/RMSE** - Point prediction accuracy
- **Directional Accuracy** - Percentage of correct directional predictions
- **Coverage** - How often true values fall within prediction intervals
- **Interval Width** - Width of prediction intervals (sharpness)
- **Regime-Specific Metrics** - Performance by market regime

## Results

### Output Files

```
results/
├── raw/                    # Raw OHLCV data
├── processed/              # Processed features
├── plots/                  # Visualizations
│   ├── BTCUSDT_regimes.png
│   └── BTCUSDT_performance.png
├── logs/                   # System logs
└── output/                 # Reports and results
    ├── BTCUSDT_report.txt
    └── final_report.txt
```

### Interpreting Results

1. **RMSE** - Lower is better. Compare to baseline.
2. **Directional Accuracy** - Above 0.50 = better than random.
3. **Coverage** - Should be close to 0.90 for 90% intervals.
4. **Regime Performance** - Check if model works in all regimes.

## Limitations

### Known Limitations

1. **No Transaction Costs**
   - Real trading has fees (0.1-0.5% per trade)
   - Slippage can be significant in volatile markets
   - Market impact affects larger orders
   - **Profitability cannot be assessed**

2. **Market Efficiency**
   - Cryptocurrency markets are highly efficient
   - Public data is quickly incorporated into prices
   - No information advantage
   - **No guaranteed alpha expected**

3. **Non-Stationarity**
   - Market conditions change over time
   - Historical patterns may not repeat
   - Model performance degrades over time
   - **Requires continuous monitoring and retraining**

4. **Overfitting Risk**
   - Complex models may overfit historical data
   - Out-of-sample performance typically worse
   - Need to balance complexity and generalization
   - **Use simpler models when possible**

5. **Data Limitations**
   - Only using public OHLCV data
   - No sentiment analysis
   - No on-chain data
   - No macroeconomic indicators
   - **Missing potentially valuable features**

### Failure Modes

1. **Regime Shifts**
   - Sudden market structure changes
   - Model performs poorly in new regimes
   - Requires regime detection and adaptation

2. **Extreme Events**
   - Black swan events
   - Flash crashes
   - Prediction intervals may be too narrow

3. **Data Quality Issues**
   - Missing data
   - API failures
   - Incorrect timestamps

4. **Computational Limitations**
   - Large datasets require significant memory
   - LSTM training can be slow
   - Walk-forward validation is computationally expensive

## Assumptions

### Documented Assumptions

1. **Data Source**: Binance public API (free, no authentication)
2. **Assets**: BTC/USDT (primary), ETH/USDT (secondary)
3. **Timeframe**: 1-hour candles
4. **Prediction Target**: 4-hour forward returns
5. **Horizon**: Medium-term (4 hours to 1 day)
6. **Return Type**: Log returns
7. **Normalization**: Rolling normalization (500-period window)
8. **Regime Detection**: 3 regimes (HMM)
9. **Validation**: Walk-forward with weekly retraining

### Unknowns

1. **Optimal prediction horizon** - Determined empirically
2. **Best model type** - Will vary by asset and market conditions
3. **Optimal hyperparameters** - Requires tuning
4. **Regime persistence** - Regimes may shift unpredictably
5. **Feature importance** - Varies by asset and time

## Clarifying Questions

To improve results, please clarify:

1. **Prediction Horizon**
   - Is 4 hours optimal, or should we test other horizons (1h, 24h)?
   - Are you targeting short-term (intraday) or medium-term (multi-day)?

2. **Model Complexity**
   - Should we prioritize interpretability (simpler models) or performance (complex models)?
   - Are computational resources a constraint?

3. **Regime Detection**
   - Should we use HMM, trend detection, or both?
   - What number of regimes is appropriate (2, 3, 4)?

4. **Feature Set**
   - Should we include external features (sentiment, on-chain, macro)?
   - What technical indicators are most important?

5. **Evaluation Criteria**
   - What's the minimum acceptable directional accuracy?
   - How important is prediction interval sharpness vs coverage?

6. **Deployment Considerations**
   - What's the target inference latency?
   - How often should models be retrained in production?

## Next Steps

### Immediate Actions

1. **Run the pipeline** - Execute `python pipeline.py`
2. **Review results** - Check evaluation reports
3. **Analyze regime performance** - Identify regime-specific issues
4. **Compare models** - Determine best approach

### Iterative Improvements

1. **Hyperparameter Tuning**
   - Grid search for optimal parameters
   - Cross-validation within training windows
   - Feature selection

2. **Feature Engineering**
   - Add more technical indicators
   - Incorporate external data sources
   - Experiment with feature interactions

3. **Model Improvements**
   - Ensemble methods
   - Hybrid models
   - Adaptive model selection

4. **Validation Enhancement**
   - Different window sizes
   - Bootstrap confidence intervals
   - Statistical significance testing

5. **Deployment Preparation**
   - Model monitoring
   - Automated retraining
   - Alert systems for performance degradation

## Citation

If you use this system in your research, please cite:

```
@software{crypto_prediction_system,
  title={Cryptocurrency Market Prediction System},
  author={SuperNinja},
  year={2025},
  note={Research prototype - Not for live trading}
}
```

## License

MIT License - See LICENSE file for details

## Contact

For questions, issues, or contributions, please open an issue on the repository.

---

**Remember: This is a research prototype. No claims about profitability or trading success should be made. Always use proper risk management and never risk more than you can afford to lose.**