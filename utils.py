"""
Utility functions for the cryptocurrency prediction system.
Includes logging, data validation, and helper functions.
"""
import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def setup_logger(name: str, log_file: Optional[str] = None, level: str = "INFO") -> logging.Logger:
    """Set up a logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file is specified)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Create main logger
logger = setup_logger("crypto_system")

def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate that DataFrame has required columns and no missing values."""
    # Check required columns
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False
    
    # Check for missing values
    missing_pct = df[required_columns].isnull().mean()
    if missing_pct.max() > 0:
        logger.warning(f"Missing values detected:\n{missing_pct[missing_pct > 0]}")
    
    # Check for infinite values
    inf_cols = np.isinf(df.select_dtypes(include=[np.number])).any()
    if inf_cols.any():
        logger.warning(f"Infinite values detected in columns: {inf_cols[inf_cols].index.tolist()}")
    
    return True

def check_lookahead_bias(df: pd.DataFrame, target_col: str, feature_cols: List[str]) -> bool:
    """
    Check for potential lookahead bias in features.
    Returns True if no obvious bias detected.
    """
    logger.info("Checking for lookahead bias...")
    
    # Check if features use future information
    suspicious_cols = []
    for col in feature_cols:
        if 'future' in col.lower() or 'next' in col.lower():
            suspicious_cols.append(col)
            logger.warning(f"Suspicious column name detected: {col}")
    
    if suspicious_cols:
        logger.error(f"Potential lookahead bias in columns: {suspicious_cols}")
        return False
    
    # Check correlation with future target (should be non-zero for features)
    # This is a basic check - not foolproof
    if target_col in df.columns:
        for col in feature_cols:
            if col != target_col and col in df.columns:
                corr = df[col].corr(df[target_col])
                if abs(corr) > 0.95:  # Extremely high correlation suspicious
                    logger.warning(f"Very high correlation ({corr:.3f}) between {col} and {target_col}")
    
    logger.info("Lookahead bias check completed")
    return True

def save_to_pickle(obj: Any, filepath: str) -> None:
    """Save object to pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    logger.info(f"Saved object to {filepath}")

def load_from_pickle(filepath: str) -> Any:
    """Load object from pickle file."""
    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        return None
    
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    logger.info(f"Loaded object from {filepath}")
    return obj

def save_to_json(data: Dict[str, Any], filepath: str) -> None:
    """Save dictionary to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON to {filepath}")

def load_from_json(filepath: str) -> Optional[Dict[str, Any]]:
    """Load dictionary from JSON file."""
    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        return None
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {filepath}")
    return data

def calculate_returns(prices: pd.Series, method: str = "log", periods: int = 1) -> pd.Series:
    """
    Calculate returns from prices.
    
    Args:
        prices: Price series
        method: 'log' for log returns, 'simple' for simple returns
        periods: Number of periods ahead
    
    Returns:
        Returns series
    """
    if method == "log":
        returns = np.log(prices / prices.shift(periods))
    elif method == "simple":
        returns = (prices - prices.shift(periods)) / prices.shift(periods)
    else:
        raise ValueError(f"Unknown return method: {method}")
    
    return returns

def calculate_volatility(returns: pd.Series, window: int) -> pd.Series:
    """
    Calculate rolling volatility (standard deviation of returns).
    
    Args:
        returns: Return series
        window: Rolling window size
    
    Returns:
        Volatility series
    """
    return returns.rolling(window=window).std()

def normalize_rolling(series: pd.Series, window: int) -> pd.Series:
    """
    Normalize series using rolling statistics.
    
    Args:
        series: Input series
        window: Rolling window size
    
    Returns:
        Normalized series
    """
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    
    # Avoid division by zero
    rolling_std = rolling_std.replace(0, 1)
    
    normalized = (series - rolling_mean) / rolling_std
    return normalized

def create_time_features(df: pd.DataFrame, datetime_col: str = 'timestamp') -> pd.DataFrame:
    """
    Create time-based features from datetime column.
    
    Args:
        df: Input DataFrame
        datetime_col: Name of datetime column
    
    Returns:
        DataFrame with added time features
    """
    df = df.copy()
    
    # Ensure datetime column is datetime type
    if datetime_col in df.columns:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        
        # Extract time components
        df['hour'] = df[datetime_col].dt.hour
        df['day_of_week'] = df[datetime_col].dt.dayofweek
        df['day_of_month'] = df[datetime_col].dt.day
        df['month'] = df[datetime_col].dt.month
        
        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df

def train_test_split_temporal(
    df: pd.DataFrame, 
    test_size: float = 0.2,
    min_train_size: Optional[int] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally (no shuffling).
    
    Args:
        df: Input DataFrame
        test_size: Fraction of data for testing
        min_train_size: Minimum training size
    
    Returns:
        Train and test DataFrames
    """
    n_samples = len(df)
    train_size = max(int(n_samples * (1 - test_size)), min_train_size or 0)
    
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    logger.info(f"Temporal split: Train={len(train_df)}, Test={len(test_df)}")
    return train_df, test_df

def format_number(n: float, decimals: int = 4) -> str:
    """Format number with specified decimals."""
    return f"{n:.{decimals}f}"

def print_section_header(title: str, char: str = "=", length: int = 80) -> None:
    """Print a formatted section header."""
    print(f"\n{char * length}")
    print(f"{title.center(length)}")
    print(f"{char * length}\n")

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers."""
    if denominator == 0:
        return default
    return numerator / denominator

def clip_outliers(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """
    Clip outliers to specified percentiles.
    
    Args:
        series: Input series
        lower: Lower percentile
        upper: Upper percentile
    
    Returns:
        Series with clipped outliers
    """
    lower_bound = series.quantile(lower)
    upper_bound = series.quantile(upper)
    return series.clip(lower_bound, upper_bound)