"""
Data ingestion module for cryptocurrency market data.
Fetches data from Binance public API, handles missing data, and ensures data quality.
"""
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Tuple
import time
from config import config
from utils import logger, save_to_pickle, load_from_pickle, validate_dataframe

class BinanceDataFetcher:
    """Fetch cryptocurrency data from Binance public API."""
    
    BASE_URL = "https://api.binance.com/api/v3"
    
    def __init__(self):
        self.base_url = config.data.base_url
        
    def fetch_klines(
        self, 
        symbol: str, 
        interval: str, 
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch k-line (candlestick) data from Binance.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Time interval (e.g., '1h', '4h', '1d')
            start_time: Start datetime
            end_time: End datetime
            limit: Number of candles per request (max 1000)
        
        Returns:
            DataFrame with OHLCV data
        """
        # Convert datetime to milliseconds timestamp
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        if start_time:
            params['startTime'] = int(start_time.timestamp() * 1000)
        if end_time:
            params['endTime'] = int(end_time.timestamp() * 1000)
        
        try:
            response = requests.get(f"{self.base_url}/klines", params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # Parse response
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])
            
            # Convert types
            numeric_cols = ['open', 'high', 'low', 'close', 'volume', 
                          'quote_volume', 'taker_buy_base', 'taker_buy_quote']
            df[numeric_cols] = df[numeric_cols].astype(float)
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
            
            logger.info(f"Fetched {len(df)} candles for {symbol} ({interval})")
            return df
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_historical_data(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        max_retries: int = 3
    ) -> pd.DataFrame:
        """
        Fetch historical data in chunks to cover entire date range.
        
        Args:
            symbol: Trading pair symbol
            interval: Time interval
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)
            max_retries: Maximum retry attempts
        
        Returns:
            Complete historical DataFrame
        """
        logger.info(f"Fetching historical data for {symbol} from {start_date} to {end_date}")
        
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        all_data = []
        current_start = start_dt
        
        # Calculate chunk size based on interval
        interval_hours = {
            '1m': 1/60, '3m': 3/60, '5m': 5/60, '15m': 15/60, '30m': 30/60,
            '1h': 1, '2h': 2, '4h': 4, '6h': 6, '8h': 8, '12h': 12,
            '1d': 24, '3d': 72, '1w': 168
        }.get(interval, 1)
        
        # Binance API limit: 1000 candles per request
        chunk_hours = 1000 * interval_hours
        
        retry_count = 0
        while current_start < end_dt and retry_count < max_retries:
            current_end = min(current_start + timedelta(hours=chunk_hours), end_dt)
            
            df = self.fetch_klines(symbol, interval, current_start, current_end)
            
            if df.empty:
                retry_count += 1
                logger.warning(f"Retry {retry_count}/{max_retries} for {symbol}")
                time.sleep(2)  # Wait before retry
                continue
            
            all_data.append(df)
            current_start = df['timestamp'].iloc[-1] + timedelta(hours=interval_hours)
            retry_count = 0  # Reset retry count on success
            
            # Rate limiting
            time.sleep(0.1)
        
        if not all_data:
            logger.error(f"Failed to fetch any data for {symbol}")
            return pd.DataFrame()
        
        # Combine all chunks
        full_df = pd.concat(all_data, ignore_index=True)
        
        # Remove duplicates (can happen at chunk boundaries)
        full_df = full_df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)
        
        # Sort by timestamp
        full_df = full_df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Successfully fetched {len(full_df)} total candles for {symbol}")
        return full_df
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality and return quality metrics.
        
        Args:
            df: Input DataFrame
        
        Returns:
            Dictionary of quality metrics
        """
        metrics = {}
        
        if df.empty:
            metrics['valid'] = False
            return metrics
        
        # Check for missing values
        missing_pct = df.isnull().mean()
        metrics['missing_pct'] = missing_pct.to_dict()
        
        # Check for duplicates
        duplicates = df.duplicated(subset=['timestamp']).sum()
        metrics['duplicate_timestamps'] = int(duplicates)
        
        # Check timestamp continuity
        if len(df) > 1:
            time_diffs = df['timestamp'].diff().dropna()
            expected_diff = pd.Timedelta(hours=1)  # Assuming 1h candles
            irregular_gaps = (time_diffs != expected_diff).sum()
            metrics['irregular_time_gaps'] = int(irregular_gaps)
        
        # Check price validity (must be positive)
        invalid_prices = (df[['open', 'high', 'low', 'close']] <= 0).any().any()
        metrics['invalid_prices'] = bool(invalid_prices)
        
        # Check high/low consistency
        invalid_hl = (df['high'] < df['low']).sum()
        metrics['invalid_high_low'] = int(invalid_hl)
        
        # Check close within high/low range
        invalid_close = ((df['close'] > df['high']) | (df['close'] < df['low'])).sum()
        metrics['invalid_close'] = int(invalid_close)
        
        metrics['valid'] = (
            missing_pct.max() < config.data.max_missing_pct and
            duplicates == 0 and
            not invalid_prices and
            invalid_hl == 0 and
            invalid_close == 0
        )
        
        return metrics

class DataProcessor:
    """Process and clean cryptocurrency market data."""
    
    def __init__(self):
        self.fetcher = BinanceDataFetcher()
    
    def fetch_and_process(
        self,
        symbols: List[str],
        interval: str,
        start_date: str,
        end_date: str,
        save_data: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch and process data for multiple symbols.
        
        Args:
            symbols: List of trading pair symbols
            interval: Time interval
            start_date: Start date string
            end_date: End date string
            save_data: Whether to save processed data
        
        Returns:
            Dictionary mapping symbols to processed DataFrames
        """
        data_dict = {}
        
        for symbol in symbols:
            logger.info(f"Processing {symbol}...")
            
            # Fetch raw data
            raw_data = self.fetcher.fetch_historical_data(
                symbol, interval, start_date, end_date
            )
            
            if raw_data.empty:
                logger.error(f"No data fetched for {symbol}")
                continue
            
            # Validate data quality
            quality_metrics = self.fetcher.validate_data_quality(raw_data)
            
            if not quality_metrics['valid']:
                logger.warning(f"Data quality issues for {symbol}: {quality_metrics}")
            
            # Clean data
            cleaned_data = self.clean_data(raw_data)
            
            # Add metadata
            cleaned_data['symbol'] = symbol
            cleaned_data['interval'] = interval
            
            data_dict[symbol] = cleaned_data
            
            # Save if requested
            if save_data:
                filename = f"{symbol}_{interval}_{start_date}_{end_date}.pkl"
                filepath = f"{config.data.data_dir}/{filename}"
                save_to_pickle(cleaned_data, filepath)
        
        logger.info(f"Successfully processed {len(data_dict)} symbols")
        return data_dict
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess raw data.
        
        Args:
            df: Raw DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Keep only essential columns
        essential_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        df = df[essential_cols].copy()
        
        # Forward fill missing values (if any)
        df = df.ffill()
        
        # Backward fill remaining NaNs (at the beginning)
        df = df.bfill()
        
        # Ensure datetime is set as index
        df = df.set_index('timestamp')
        
        # Sort by timestamp
        df = df.sort_index()
        
        logger.info(f"Cleaned data: {len(df)} observations")
        return df
    
    def load_processed_data(
        self,
        symbols: List[str],
        interval: str,
        start_date: str,
        end_date: str
    ) -> Dict[str, pd.DataFrame]:
        """
        Load previously processed data from disk.
        
        Args:
            symbols: List of trading pair symbols
            interval: Time interval
            start_date: Start date string
            end_date: End date string
        
        Returns:
            Dictionary mapping symbols to DataFrames
        """
        data_dict = {}
        
        for symbol in symbols:
            filename = f"{symbol}_{interval}_{start_date}_{end_date}.pkl"
            filepath = f"{config.data.data_dir}/{filename}"
            
            data = load_from_pickle(filepath)
            if data is not None:
                data_dict[symbol] = data
                logger.info(f"Loaded {len(data)} observations for {symbol}")
        
        return data_dict

def main():
    """Main function to test data ingestion."""
    print_section_header("Cryptocurrency Data Ingestion")
    
    processor = DataProcessor()
    
    # Fetch data for BTC and ETH
    symbols = config.data.assets
    interval = config.data.timeframe
    start_date = config.data.start_date
    end_date = config.data.end_date
    
    logger.info(f"Fetching data for {symbols} from {start_date} to {end_date}")
    
    data_dict = processor.fetch_and_process(
        symbols=symbols,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        save_data=True
    )
    
    # Display summary statistics
    for symbol, df in data_dict.items():
        print(f"\n{'=' * 60}")
        print(f"Summary for {symbol}")
        print(f"{'=' * 60}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        print(f"Number of observations: {len(df)}")
        print(f"\nPrice statistics:")
        print(df[['open', 'high', 'low', 'close', 'volume']].describe())
    
    return data_dict

if __name__ == "__main__":
    from utils import print_section_header
    data_dict = main()