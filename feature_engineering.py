"""
Feature engineering module for cryptocurrency prediction.
Creates features from OHLCV data including returns, volatility, technical indicators,
and regime-related features.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from config import config
from utils import logger, calculate_returns, calculate_volatility, normalize_rolling

class FeatureEngineer:
    """Engineer features for cryptocurrency prediction."""
    
    def __init__(self, feature_config=None):
        self.config = feature_config or config.features
        logger.info("Initialized FeatureEngineer")
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features for prediction.
        
        Args:
            df: DataFrame with OHLCV data (indexed by timestamp)
        
        Returns:
            DataFrame with all features
        """
        df = df.copy()
        logger.info(f"Creating features for {len(df)} observations")
        
        # 1. Basic price features
        df = self._create_price_features(df)
        
        # 2. Return features
        df = self._create_return_features(df)
        
        # 3. Volatility features
        df = self._create_volatility_features(df)
        
        # 4. Technical indicators
        df = self._create_technical_indicators(df)
        
        # 5. Volume features
        if self.config.include_volume:
            df = self._create_volume_features(df)
        
        # 6. Lagged features
        df = self._create_lagged_features(df)
        
        # 7. Time features
        df = self._create_time_features(df)
        
        # 8. Normalization
        df = self._normalize_features(df)
        
        # Remove NaN values created by lagged features and target
        initial_len = len(df)
        
        # Only drop rows where target is NaN (not feature NaNs to preserve data)
        df = df.dropna(subset=['target_return'])
        final_len = len(df)
        
        logger.info(f"Features created: {df.shape[1]} columns, {final_len} observations (removed {initial_len - final_len} with target NaN)")
        
        return df
    
    def _create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create basic price-based features."""
        df = df.copy()
        
        # Price momentum
        for window in [self.config.short_window, self.config.medium_window, self.config.long_window]:
            df[f'close_ma_{window}'] = df['close'].rolling(window=window).mean()
            df[f'close_std_{window}'] = df['close'].rolling(window=window).std()
            df[f'price_momentum_{window}'] = df['close'] / df[f'close_ma_{window}'] - 1
        
        # High-Low spread (intraday volatility)
        df['hl_spread'] = (df['high'] - df['low']) / df['close']
        df['hl_spread_ma'] = df['hl_spread'].rolling(window=self.config.short_window).mean()
        
        # Close-to-open gap
        df['co_gap'] = (df['close'].shift(1) - df['open']) / df['open']
        
        return df
    
    def _create_return_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create return-based features."""
        df = df.copy()
        
        # Calculate returns for different horizons
        for horizon in [1, self.config.short_window, self.config.medium_window]:
            if self.config.return_type == 'log':
                df[f'return_{horizon}h'] = np.log(df['close'] / df['close'].shift(horizon))
            else:
                df[f'return_{horizon}h'] = (df['close'] - df['close'].shift(horizon)) / df['close'].shift(horizon)
        
        # Target variable: future returns
        target_horizon = self.config.prediction_horizon
        if self.config.return_type == 'log':
            df['target_return'] = np.log(df['close'].shift(-target_horizon) / df['close'])
        else:
            df['target_return'] = (df['close'].shift(-target_horizon) - df['close']) / df['close']
        
        # Directional target
        df['target_direction'] = (df['target_return'] > 0).astype(int)
        
        # Cumulative returns
        df['cum_return_24h'] = df['return_1h'].rolling(window=24).sum()
        df['cum_return_168h'] = df['return_1h'].rolling(window=168).sum()
        
        return df
    
    def _create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create volatility-based features."""
        df = df.copy()
        
        if not self.config.include_volatility:
            return df
        
        # Rolling volatility
        for window in [self.config.short_window, self.config.medium_window, self.config.long_window]:
            df[f'volatility_{window}'] = df['return_1h'].rolling(window=window).std()
        
        # Volatility regimes (high/low)
        df['vol_regime'] = pd.qcut(
            df[f'volatility_{self.config.medium_window}'],
            q=3,
            labels=['low', 'medium', 'high']
        )
        
        # Realized volatility (squared returns)
        df['realized_vol'] = df['return_1h'] ** 2
        df['realized_vol_ma'] = df['realized_vol'].rolling(window=self.config.medium_window).mean()
        
        return df
    
    def _create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicators."""
        df = df.copy()
        
        # RSI (Relative Strength Index)
        df['rsi'] = self._calculate_rsi(df['close'], period=self.config.rsi_period)
        df['rsi_ma'] = df['rsi'].rolling(window=self.config.short_window).mean()
        
        # MACD (Moving Average Convergence Divergence)
        df['macd'], df['macd_signal'], df['macd_hist'] = self._calculate_macd(
            df['close'],
            fast=self.config.macd_fast,
            slow=self.config.macd_slow,
            signal=self.config.macd_signal
        )
        
        # Bollinger Bands
        df['bb_middle'], df['bb_upper'], df['bb_lower'], df['bb_width'], df['bb_position'] = self._calculate_bollinger_bands(
            df['close'],
            period=self.config.bollinger_period,
            std_dev=self.config.bollinger_std
        )
        
        # Average True Range (ATR)
        df['atr'] = self._calculate_atr(df, period=self.config.medium_window)
        df['atr_ratio'] = df['atr'] / df['close']
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _calculate_macd(
        self, 
        prices: pd.Series, 
        fast: int = 12, 
        slow: int = 26, 
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD indicator."""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal
        
        return macd, macd_signal, macd_hist
    
    def _calculate_bollinger_bands(
        self, 
        prices: pd.Series, 
        period: int = 20, 
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        width = (upper - lower) / middle
        position = (prices - lower) / (upper - lower)
        
        return middle, upper, lower, width, position
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr
    
    def _create_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create volume-based features."""
        df = df.copy()
        
        # Volume moving averages
        for window in [self.config.short_window, self.config.medium_window]:
            df[f'volume_ma_{window}'] = df['volume'].rolling(window=window).mean()
            df[f'volume_ratio_{window}'] = df['volume'] / df[f'volume_ma_{window}']
        
        # Volume-price relationship
        df['vwap'] = (df['close'] * df['volume']).rolling(window=self.config.short_window).sum() / \
                     df['volume'].rolling(window=self.config.short_window).sum()
        
        df['price_volume_trend'] = (df['close'] - df['vwap']) / df['vwap']
        
        return df
    
    def _create_lagged_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lagged features."""
        df = df.copy()
        
        # Columns to create lags for
        lag_cols = [
            'return_1h', 'volatility_24', 'rsi', 'macd_hist',
            'bb_position', 'atr_ratio'
        ]
        
        # Create lags
        for col in lag_cols:
            if col in df.columns:
                for lag in range(1, self.config.max_lag_order + 1):
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def _create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features."""
        df = df.copy()
        
        # Extract time components from index
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize features using specified method."""
        df = df.copy()
        
        if self.config.normalization_method == 'rolling':
            # Rolling normalization
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            exclude_cols = ['target_return', 'target_direction', 'vol_regime', 'hour', 'day_of_week', 'day_of_month', 'month']
            
            norm_cols = [col for col in numeric_cols if col not in exclude_cols]
            
            for col in norm_cols:
                df[f'{col}_norm'] = normalize_rolling(df[col], window=self.config.norm_window)
        
        elif self.config.normalization_method == 'global':
            # Global normalization (z-score)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            exclude_cols = ['target_return', 'target_direction', 'vol_regime', 'hour', 'day_of_week', 'day_of_month', 'month']
            
            norm_cols = [col for col in numeric_cols if col not in exclude_cols]
            
            for col in norm_cols:
                mean = df[col].mean()
                std = df[col].std()
                df[f'{col}_norm'] = (df[col] - mean) / std
        
        return df
    
    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature columns (excluding targets and metadata).
        
        Args:
            df: DataFrame with features
        
        Returns:
            List of feature column names
        """
        exclude_cols = [
            'target_return', 'target_direction', 'symbol', 'interval',
            'vol_regime', 'hour', 'day_of_week', 'day_of_month', 'month'
        ]
        
        # Get all numeric columns except targets and metadata
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols 
                       and df[col].dtype in [np.float64, np.int64]]
        
        logger.info(f"Using {len(feature_cols)} features")
        return feature_cols
    
    def prepare_model_data(
        self, 
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Prepare data for model training.
        
        Args:
            df: DataFrame with features
            feature_cols: Optional list of feature columns to use
        
        Returns:
            Tuple of (features DataFrame, target series, feature column names)
        """
        df = df.copy()
        
        # Get feature columns
        if feature_cols is None:
            feature_cols = self.get_feature_columns(df)
        
        # Remove rows with NaN in features or target
        valid_idx = df[feature_cols + ['target_return']].notna().all(axis=1)
        df_clean = df[valid_idx].copy()
        
        logger.info(f"Prepared data: {len(df_clean)} observations, {len(feature_cols)} features")
        
        return df_clean[feature_cols], df_clean['target_return'], feature_cols

def main():
    """Test feature engineering."""
    from utils import print_section_header
    
    print_section_header("Feature Engineering")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=5000, freq='1h')
    
    # Generate synthetic price data (random walk with drift)
    returns = np.random.normal(0.0001, 0.02, 5000)
    prices = 100 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': np.random.uniform(1000, 5000, 5000)
    })
    df = df.set_index('timestamp')
    
    # Create features
    engineer = FeatureEngineer()
    df_features = engineer.create_all_features(df)
    
    print(f"\nFeature DataFrame shape: {df_features.shape}")
    print(f"\nFeature columns:")
    feature_cols = engineer.get_feature_columns(df_features)
    print(f"Total features: {len(feature_cols)}")
    print(f"\nFirst 20 features: {feature_cols[:20]}")
    
    print(f"\nTarget statistics:")
    print(df_features['target_return'].describe())
    
    print(f"\nDirectional balance:")
    print(df_features['target_direction'].value_counts(normalize=True))
    
    # Display sample features
    print(f"\nSample features (last 5 rows):")
    sample_cols = feature_cols[:10] + ['target_return', 'target_direction']
    print(df_features[sample_cols].tail())
    
    return df_features

if __name__ == "__main__":
    df_features = main()