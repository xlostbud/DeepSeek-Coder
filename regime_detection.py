"""
Regime detection module for cryptocurrency markets.
Implements multiple regime detection methods including Hidden Markov Models,
trend detection, and volatility clustering.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from hmmlearn import hmm
from sklearn.cluster import KMeans
from scipy import stats
import matplotlib.pyplot as plt
from config import config
from utils import logger, save_to_pickle, load_from_pickle

class RegimeDetector:
    """Detect market regimes using multiple methods."""
    
    def __init__(self, regime_config=None):
        self.config = regime_config or config.regimes
        self.regime_models = {}
        logger.info("Initialized RegimeDetector")
    
    def detect_all_regimes(
        self, 
        df: pd.DataFrame,
        return_col: str = 'return_1h'
    ) -> pd.DataFrame:
        """
        Detect regimes using all configured methods.
        
        Args:
            df: DataFrame with price/return data
            return_col: Column name for returns
        
        Returns:
            DataFrame with added regime columns
        """
        df = df.copy()
        logger.info("Detecting market regimes...")
        
        # 1. Hidden Markov Model regimes
        if self.config.use_hmm_regimes:
            df = self._detect_hmm_regimes(df, return_col)
        
        # 2. Trend-based regimes
        if self.config.use_trend_regimes:
            df = self._detect_trend_regimes(df, return_col)
        
        # 3. Volatility-based regimes
        if self.config.use_vol_regimes:
            df = self._detect_volatility_regimes(df, return_col)
        
        logger.info(f"Regime detection complete. Added {len([col for col in df.columns if 'regime' in col])} regime columns")
        
        return df
    
    def _detect_hmm_regimes(
        self, 
        df: pd.DataFrame, 
        return_col: str = 'return_1h'
    ) -> pd.DataFrame:
        """
        Detect regimes using Hidden Markov Model.
        
        Args:
            df: DataFrame with returns
            return_col: Column name for returns
        
        Returns:
            DataFrame with HMM regime labels
        """
        df = df.copy()
        
        # Prepare data for HMM
        returns = df[return_col].values.reshape(-1, 1)
        
        # Handle NaN values
        valid_idx = ~np.isnan(returns).flatten()
        returns_clean = returns[valid_idx]
        
        if len(returns_clean) < self.config.min_obs_per_regime:
            logger.warning(f"Insufficient data for HMM: {len(returns_clean)} observations")
            return df
        
        try:
            # Fit HMM
            model = hmm.GaussianHMM(
                n_components=self.config.n_regimes,
                covariance_type="full",
                n_iter=self.config.hmm_iterations,
                random_state=self.config.hmm_random_state
            )
            
            model.fit(returns_clean)
            
            # Predict regimes
            regimes = model.predict(returns_clean)
            
            # Create full regime series (including NaN positions)
            full_regimes = np.nan
            full_regimes[valid_idx] = regimes
            
            df['hmm_regime'] = full_regimes
            
            # Store model
            self.regime_models['hmm'] = model
            
            # Analyze regimes
            self._analyze_hmm_regimes(df, return_col, 'hmm_regime')
            
            logger.info("HMM regime detection completed")
            
        except Exception as e:
            logger.error(f"Error in HMM regime detection: {e}")
            df['hmm_regime'] = 0  # Default regime
        
        return df
    
    def _detect_trend_regimes(
        self, 
        df: pd.DataFrame, 
        return_col: str = 'return_1h'
    ) -> pd.DataFrame:
        """
        Detect trend vs mean-reversion regimes.
        
        Args:
            df: DataFrame with returns
            return_col: Column name for returns
        
        Returns:
            DataFrame with trend regime labels
        """
        df = df.copy()
        
        # Calculate rolling returns over trend window
        rolling_return = df[return_col].rolling(window=self.config.trend_window).sum()
        
        # Determine regime based on threshold
        conditions = [
            rolling_return > self.config.trend_threshold,  # Strong uptrend
            rolling_return < -self.config.trend_threshold,  # Strong downtrend
        ]
        
        choices = ['bull', 'bear']
        df['trend_regime'] = np.select(conditions, choices, default='neutral')
        
        # Encode as integers
        regime_map = {'bull': 2, 'neutral': 1, 'bear': 0}
        df['trend_regime_encoded'] = df['trend_regime'].map(regime_map)
        
        logger.info("Trend regime detection completed")
        return df
    
    def _detect_volatility_regimes(
        self, 
        df: pd.DataFrame, 
        return_col: str = 'return_1h'
    ) -> pd.DataFrame:
        """
        Detect volatility regimes (clustering).
        
        Args:
            df: DataFrame with returns
            return_col: Column name for returns
        
        Returns:
            DataFrame with volatility regime labels
        """
        df = df.copy()
        
        # Calculate rolling volatility
        volatility = df[return_col].rolling(window=self.config.vol_window).std()
        
        # Determine regime based on thresholds
        conditions = [
            volatility > self.config.vol_threshold_high,  # High volatility
            volatility < self.config.vol_threshold_low,   # Low volatility
        ]
        
        choices = ['high', 'low']
        df['vol_regime'] = np.select(conditions, choices, default='medium')
        
        # Encode as integers
        regime_map = {'high': 2, 'medium': 1, 'low': 0}
        df['vol_regime_encoded'] = df['vol_regime'].map(regime_map)
        
        logger.info("Volatility regime detection completed")
        return df
    
    def _analyze_hmm_regimes(
        self, 
        df: pd.DataFrame, 
        return_col: str, 
        regime_col: str
    ) -> None:
        """
        Analyze HMM regime characteristics.
        
        Args:
            df: DataFrame with regimes
            return_col: Return column name
            regime_col: Regime column name
        """
        logger.info("\nHMM Regime Analysis:")
        
        for regime in sorted(df[regime_col].dropna().unique()):
            regime_data = df[df[regime_col] == regime]
            
            mean_return = regime_data[return_col].mean()
            std_return = regime_data[return_col].std()
            count = len(regime_data)
            
            logger.info(f"  Regime {regime}:")
            logger.info(f"    Count: {count} ({count/len(df)*100:.1f}%)")
            logger.info(f"    Mean Return: {mean_return:.6f}")
            logger.info(f"    Std Return: {std_return:.6f}")
    
    def create_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create regime-based features for model input.
        
        Args:
            df: DataFrame with regime columns
        
        Returns:
            DataFrame with regime features
        """
        df = df.copy()
        
        regime_cols = [col for col in df.columns if 'regime' in col and 'encoded' in col]
        
        for col in regime_cols:
            # One-hot encoding for regimes
            regime_dummies = pd.get_dummies(df[col], prefix=col)
            df = pd.concat([df, regime_dummies], axis=1)
            
            # Regime transition features
            df[f'{col}_changed'] = df[col].diff().fillna(0).astype(bool).astype(int)
        
        logger.info(f"Created regime features from {len(regime_cols)} regime columns")
        return df
    
    def visualize_regimes(
        self, 
        df: pd.DataFrame, 
        price_col: str = 'close',
        regime_col: str = 'hmm_regime',
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize regimes over time.
        
        Args:
            df: DataFrame with price and regime data
            price_col: Price column name
            regime_col: Regime column name
            save_path: Optional path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        # Plot prices with regime coloring
        for regime in sorted(df[regime_col].dropna().unique()):
            mask = df[regime_col] == regime
            color = config.evaluation.plot_regime_colors.get(int(regime), 'gray')
            ax1.scatter(df.index[mask], df.loc[mask, price_col], 
                       c=color, label=f'Regime {regime}', alpha=0.6, s=1)
        
        ax1.set_ylabel('Price')
        ax1.set_title(f'{price_col} with {regime_col}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot returns colored by regime
        return_col = 'return_1h'
        if return_col in df.columns:
            for regime in sorted(df[regime_col].dropna().unique()):
                mask = df[regime_col] == regime
                color = config.evaluation.plot_regime_colors.get(int(regime), 'gray')
                ax2.scatter(df.index[mask], df.loc[mask, return_col], 
                           c=color, alpha=0.6, s=1)
            
            ax2.set_ylabel('Returns')
            ax2.set_title(f'{return_col} with {regime_col}')
            ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax2.grid(True, alpha=0.3)
        
        plt.xlabel('Time')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved regime visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def get_regime_statistics(
        self, 
        df: pd.DataFrame,
        return_col: str = 'return_1h'
    ) -> Dict[str, Dict]:
        """
        Calculate statistics for each regime.
        
        Args:
            df: DataFrame with regimes
            return_col: Return column name
        
        Returns:
            Dictionary of regime statistics
        """
        regime_stats = {}
        regime_cols = [col for col in df.columns if 'regime' in col and 'encoded' in col]
        
        for regime_col in regime_cols:
            stats_dict = {}
            
            for regime in sorted(df[regime_col].dropna().unique()):
                regime_data = df[df[regime_col] == regime]
                
                stats_dict[f'regime_{regime}'] = {
                    'count': len(regime_data),
                    'percentage': len(regime_data) / len(df) * 100,
                    'mean_return': regime_data[return_col].mean(),
                    'std_return': regime_data[return_col].std(),
                    'median_return': regime_data[return_col].median(),
                    'skewness': regime_data[return_col].skew(),
                    'kurtosis': regime_data[return_col].kurtosis()
                }
            
            regime_stats[regime_col] = stats_dict
        
        return regime_stats

def main():
    """Test regime detection."""
    from utils import print_section_header
    
    print_section_header("Regime Detection")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=5000, freq='1h')
    
    # Generate synthetic returns with regime switching
    returns = np.zeros(5000)
    regime = 0
    
    for i in range(1, 5000):
        # Random regime switches
        if np.random.random() < 0.01:  # 1% chance of regime switch
            regime = np.random.randint(0, 3)
        
        # Different distributions for each regime
        if regime == 0:
            returns[i] = np.random.normal(0.0005, 0.01)  # Bull regime
        elif regime == 1:
            returns[i] = np.random.normal(-0.0005, 0.02)  # Bear regime
        else:
            returns[i] = np.random.normal(0.0, 0.005)  # Range-bound regime
    
    prices = 100 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'timestamp': dates,
        'close': prices,
        'return_1h': returns
    })
    df = df.set_index('timestamp')
    
    # Detect regimes
    detector = RegimeDetector()
    df_regimes = detector.detect_all_regimes(df)
    
    # Display regime statistics
    print(f"\nRegime Statistics:")
    stats = detector.get_regime_statistics(df_regimes)
    
    for regime_type, regimes in stats.items():
        print(f"\n{regime_type}:")
        for regime_name, regime_stats in regimes.items():
            print(f"  {regime_name}:")
            print(f"    Count: {regime_stats['count']:.0f} ({regime_stats['percentage']:.1f}%)")
            print(f"    Mean Return: {regime_stats['mean_return']:.6f}")
            print(f"    Std Return: {regime_stats['std_return']:.6f}")
    
    # Visualize regimes
    print(f"\nVisualizing regimes...")
    os.makedirs('results/plots', exist_ok=True)
    detector.visualize_regimes(
        df_regimes, 
        regime_col='hmm_regime',
        save_path='results/plots/regime_detection.png'
    )
    
    print(f"\nRegime distribution:")
    print(df_regimes['hmm_regime'].value_counts().sort_index())
    
    return df_regimes

if __name__ == "__main__":
    import os
    df_regimes = main()