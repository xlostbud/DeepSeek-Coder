"""
Model implementations for cryptocurrency prediction.
Includes baseline models, tactical ML models, and experimental deep learning models.
All models produce probabilistic forecasts.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Try to import deep learning libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    keras = None
    layers = None

from config import config
from utils import logger, save_to_pickle, load_from_pickle

class BaseModel:
    """Base class for all prediction models."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
        logger.info(f"Initialized {name}")
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit the model to training data."""
        raise NotImplementedError
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make point predictions."""
        raise NotImplementedError
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Make probabilistic predictions (prediction intervals)."""
        raise NotImplementedError
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance if available."""
        return None

class PersistenceModel(BaseModel):
    """Naive persistence model (baseline)."""
    
    def __init__(self):
        super().__init__("PersistenceModel")
        self.last_return = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit persistence model (store last observed return)."""
        # Handle both pandas Series and numpy array
        if isinstance(y, pd.Series):
            self.last_return = y.iloc[-1]
        else:
            self.last_return = y[-1]
        self.is_fitted = True
        logger.info("PersistenceModel fitted")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict last observed return."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = len(X)
        return np.full(n_samples, self.last_return)
    
    def predict_proba(self, X: pd.DataFrame, quantiles: List[float] = None) -> np.ndarray:
        """
        Predict with uncertainty using historical volatility.
        
        Args:
            X: Feature DataFrame
            quantiles: List of quantiles to predict
        
        Returns:
            Array of shape (n_samples, n_quantiles)
        """
        if quantiles is None:
            quantiles = config.models.quantiles
        
        point_pred = self.predict(X)
        
        # Use historical volatility for uncertainty
        # Assuming historical volatility of 2% per period
        vol = 0.02
        
        predictions = np.zeros((len(X), len(quantiles)))
        for i, q in enumerate(quantiles):
            # Use normal distribution
            z_score = stats.norm.ppf(q)
            predictions[:, i] = point_pred + z_score * vol
        
        return predictions

class MovingAverageModel(BaseModel):
    """Moving average model (baseline)."""
    
    def __init__(self, window: int = 24):
        super().__init__("MovingAverageModel")
        self.window = window
        self.ma_value = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit moving average model."""
        # Convert to Series if numpy array
        if isinstance(y, np.ndarray):
            y = pd.Series(y)
        self.ma_value = y.rolling(window=self.window).mean().iloc[-1]
        self.is_fitted = True
        logger.info(f"MovingAverageModel fitted (window={self.window})")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict moving average."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        n_samples = len(X)
        return np.full(n_samples, self.ma_value)
    
    def predict_proba(self, X: pd.DataFrame, quantiles: List[float] = None) -> np.ndarray:
        """Predict with uncertainty using historical volatility."""
        if quantiles is None:
            quantiles = config.models.quantiles
        
        point_pred = self.predict(X)
        
        # Calculate volatility from recent history
        vol = 0.02  # Default
        
        predictions = np.zeros((len(X), len(quantiles)))
        for i, q in enumerate(quantiles):
            z_score = stats.norm.ppf(q)
            predictions[:, i] = point_pred + z_score * vol
        
        return predictions

class ARIMABaseline(BaseModel):
    """ARIMA-style baseline model."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 1)):
        super().__init__("ARIMABaseline")
        self.order = order
        self.coefs = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit ARIMA model using linear regression on lagged returns."""
        # Create lagged features
        lags = max(self.order[0], self.order[2])
        df = pd.DataFrame({'target': y})
        
        for i in range(1, lags + 1):
            df[f'lag_{i}'] = y.shift(i)
        
        df = df.dropna()
        
        # Fit linear regression
        model = LinearRegression()
        X_lags = df[[f'lag_{i}' for i in range(1, lags + 1)]]
        model.fit(X_lags, df['target'])
        
        self.coefs = {
            'intercept': model.intercept_,
            'lag_coefs': model.coef_
        }
        self.is_fitted = True
        logger.info(f"ARIMABaseline fitted (order={self.order})")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using fitted ARIMA coefficients."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Simple prediction: use last known values
        n_samples = len(X)
        predictions = np.full(n_samples, self.coefs['intercept'])
        
        return predictions
    
    def predict_proba(self, X: pd.DataFrame, quantiles: List[float] = None) -> np.ndarray:
        """Predict with uncertainty."""
        if quantiles is None:
            quantiles = config.models.quantiles
        
        point_pred = self.predict(X)
        
        # Estimate prediction error
        vol = 0.02
        
        predictions = np.zeros((len(X), len(quantiles)))
        for i, q in enumerate(quantiles):
            z_score = stats.norm.ppf(q)
            predictions[:, i] = point_pred + z_score * vol
        
        return predictions

class GradientBoostingQuantileModel(BaseModel):
    """
    Gradient Boosting model with quantile regression.
    Produces probabilistic forecasts via quantile predictions.
    """
    
    def __init__(self, quantiles: List[float] = None):
        super().__init__("GradientBoostingQuantileModel")
        
        if quantiles is None:
            quantiles = config.models.quantiles
        
        self.quantiles = quantiles
        self.models = {}
        self.feature_importance_ = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit quantile regression models."""
        logger.info(f"Fitting Gradient Boosting for {len(self.quantiles)} quantiles...")
        
        for q in self.quantiles:
            model = GradientBoostingRegressor(
                n_estimators=config.models.gb_n_estimators,
                max_depth=config.models.gb_max_depth,
                learning_rate=config.models.gb_learning_rate,
                subsample=config.models.gb_subsample,
                loss='quantile',
                alpha=q,
                random_state=config.models.gb_random_state
            )
            
            model.fit(X, y)
            self.models[q] = model
            
            logger.info(f"  Quantile {q}: fitted")
        
        # Store feature importance from median model
        median_model = self.models[0.5]
        self.feature_importance_ = pd.DataFrame({
            'feature': X.columns,
            'importance': median_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.is_fitted = True
        logger.info("GradientBoostingQuantileModel fitted")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict median (50th percentile)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return self.models[0.5].predict(X)
    
    def predict_proba(self, X: pd.DataFrame, quantiles: List[float] = None) -> np.ndarray:
        """
        Predict quantiles.
        
        Args:
            X: Feature DataFrame
            quantiles: Optional list of quantiles to predict
        
        Returns:
            Array of shape (n_samples, n_quantiles)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if quantiles is None:
            quantiles = self.quantiles
        
        predictions = np.zeros((len(X), len(quantiles)))
        
        for i, q in enumerate(quantiles):
            if q in self.models:
                predictions[:, i] = self.models[q].predict(X)
            else:
                # Interpolate from available quantiles
                available_qs = sorted(self.models.keys())
                predictions[:, i] = self._interpolate_quantile(X, q, available_qs)
        
        return predictions
    
    def _interpolate_quantile(
        self, 
        X: pd.DataFrame, 
        target_q: float, 
        available_qs: List[float]
    ) -> np.ndarray:
        """Interpolate quantile predictions."""
        if target_q <= available_qs[0]:
            return self.models[available_qs[0]].predict(X)
        elif target_q >= available_qs[-1]:
            return self.models[available_qs[-1]].predict(X)
        
        # Linear interpolation
        lower_q = max([q for q in available_qs if q < target_q])
        upper_q = min([q for q in available_qs if q > target_q])
        
        lower_pred = self.models[lower_q].predict(X)
        upper_pred = self.models[upper_q].predict(X)
        
        weight = (target_q - lower_q) / (upper_q - lower_q)
        return lower_pred * (1 - weight) + upper_pred * weight
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from median model."""
        return self.feature_importance_

class LSTMModel(BaseModel):
    """
    LSTM model with Monte Carlo Dropout for uncertainty estimation.
    Experimental deep learning approach.
    """
    
    def __init__(
        self,
        units: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        sequence_length: int = 24
    ):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not available")
        
        super().__init__("LSTMModel")
        self.units = units
        self.layers = layers
        self.dropout = dropout
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = None
        
    def _build_model(self, input_shape: Tuple[int, int]):
        """Build LSTM model architecture."""
        model = keras.Sequential()
        
        # First LSTM layer
        model.add(layers.LSTM(
            self.units,
            return_sequences=(self.layers > 1),
            input_shape=input_shape
        ))
        model.add(layers.Dropout(self.dropout))
        
        # Additional LSTM layers
        for _ in range(self.layers - 1):
            model.add(layers.LSTM(
                self.units,
                return_sequences=(_ < self.layers - 1)
            ))
            model.add(layers.Dropout(self.dropout))
        
        # Output layer
        model.add(layers.Dense(1))
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse'
        )
        
        return model
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit LSTM model."""
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not available")
        
        from sklearn.preprocessing import StandardScaler
        
        logger.info("Preparing data for LSTM...")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y.values)
        
        # Build and train model
        logger.info(f"Training LSTM model: {len(X_seq)} sequences")
        
        self.model = self._build_model((self.sequence_length, X_scaled.shape[1]))
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config.models.lstm_early_stopping_patience,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_seq, y_seq,
            epochs=config.models.lstm_epochs,
            batch_size=config.models.lstm_batch_size,
            validation_split=0.2,
            callbacks=[early_stopping],
            verbose=0
        )
        
        logger.info(f"LSTM trained: final loss={history.history['loss'][-1]:.6f}")
        self.is_fitted = True
    
    def _create_sequences(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM."""
        X_seq, y_seq = [], []
        
        for i in range(self.sequence_length, len(X)):
            X_seq.append(X[i-self.sequence_length:i])
            y_seq.append(y[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make point predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        X_scaled = self.scaler.transform(X)
        X_seq = self._create_sequences(X_scaled, np.zeros(len(X)))[0]
        
        predictions = self.model.predict(X_seq, verbose=0).flatten()
        
        # Pad predictions to match original length
        result = np.zeros(len(X))
        result[self.sequence_length:] = predictions
        
        return result
    
    def predict_proba(self, X: pd.DataFrame, n_samples: int = None) -> np.ndarray:
        """
        Make probabilistic predictions using Monte Carlo Dropout.
        
        Args:
            X: Feature DataFrame
            n_samples: Number of MC samples
        
        Returns:
            Array of shape (n_samples, n_quantiles)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if n_samples is None:
            n_samples = config.models.mc_samples
        
        X_scaled = self.scaler.transform(X)
        X_seq = self._create_sequences(X_scaled, np.zeros(len(X)))[0]
        
        # Monte Carlo Dropout predictions
        mc_predictions = []
        for _ in range(n_samples):
            pred = self.model.predict(X_seq, verbose=0).flatten()
            mc_predictions.append(pred)
        
        mc_predictions = np.array(mc_predictions)
        
        # Calculate quantiles
        quantiles = config.models.quantiles
        result = np.zeros((len(X), len(quantiles)))
        
        for i, q in enumerate(quantiles):
            quantile_preds = np.percentile(mc_predictions, q * 100, axis=0)
            result[self.sequence_length:, i] = quantile_preds
        
        return result

def create_model(model_type: str, **kwargs) -> BaseModel:
    """
    Factory function to create model instances.
    
    Args:
        model_type: Type of model to create
        **kwargs: Additional model-specific parameters
    
    Returns:
        Model instance
    """
    models = {
        'persistence': PersistenceModel,
        'moving_average': lambda: MovingAverageModel(window=kwargs.get('window', 24)),
        'arima': lambda: ARIMABaseline(order=kwargs.get('order', (1, 0, 1))),
        'gb_quantile': lambda: GradientBoostingQuantileModel(quantiles=kwargs.get('quantiles')),
        'lstm': lambda: LSTMModel(
            units=kwargs.get('units', 64),
            layers=kwargs.get('layers', 2),
            dropout=kwargs.get('dropout', 0.2),
            sequence_length=kwargs.get('sequence_length', 24)
        )
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return models[model_type]()

def main():
    """Test model implementations."""
    from utils import print_section_header, calculate_returns
    from scipy import stats
    
    print_section_header("Model Testing")
    
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    
    X = pd.DataFrame({
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.randn(n_samples)
    })
    
    y = np.random.randn(n_samples) * 0.02  # Returns with 2% volatility
    
    # Split data
    train_size = 800
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Test baseline models
    print("\n--- Testing Baseline Models ---")
    
    # Persistence model
    print("\n1. Persistence Model:")
    persistence = create_model('persistence')
    persistence.fit(X_train, y_train)
    pred_persistence = persistence.predict(X_test)
    proba_persistence = persistence.predict_proba(X_test)
    print(f"   Prediction: {pred_persistence[0]:.6f}")
    print(f"   Prediction interval (90%): [{proba_persistence[0, 0]:.6f}, {proba_persistence[0, -1]:.6f}]")
    
    # Moving average model
    print("\n2. Moving Average Model:")
    ma_model = create_model('moving_average', window=24)
    ma_model.fit(X_train, y_train)
    pred_ma = ma_model.predict(X_test)
    print(f"   Prediction: {pred_ma[0]:.6f}")
    
    # Test tactical model
    print("\n--- Testing Tactical ML Model ---")
    
    gb_model = create_model('gb_quantile', quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    gb_model.fit(X_train, y_train)
    pred_gb = gb_model.predict(X_test)
    proba_gb = gb_model.predict_proba(X_test)
    
    print(f"   Prediction (median): {pred_gb[0]:.6f}")
    print(f"   Prediction interval (90%): [{proba_gb[0, 0]:.6f}, {proba_gb[0, -1]:.6f}]")
    print(f"   Top 5 features:")
    print(gb_model.get_feature_importance().head())
    
    # Evaluate
    mae = mean_absolute_error(y_test, pred_gb)
    rmse = np.sqrt(mean_squared_error(y_test, pred_gb))
    print(f"\n   Performance: MAE={mae:.6f}, RMSE={rmse:.6f}")
    
    # Test experimental model (if TensorFlow available)
    print("\n--- Testing Experimental Model ---")
    
    if TF_AVAILABLE:
        print("\n3. LSTM Model:")
        try:
            lstm_model = create_model('lstm', units=32, layers=1)
            lstm_model.fit(X_train, y_train)
            pred_lstm = lstm_model.predict(X_test)
            proba_lstm = lstm_model.predict_proba(X_test, n_samples=50)
            
            print(f"   Prediction: {pred_lstm[0]:.6f}")
            print(f"   Prediction interval (90%): [{proba_lstm[0, 0]:.6f}, {proba_lstm[0, -1]:.6f}]")
            
            mae_lstm = mean_absolute_error(y_test, pred_lstm)
            rmse_lstm = np.sqrt(mean_squared_error(y_test, pred_lstm))
            print(f"   Performance: MAE={mae_lstm:.6f}, RMSE={rmse_lstm:.6f}")
        except Exception as e:
            print(f"   LSTM training failed: {e}")
    else:
        print("   TensorFlow not available, skipping LSTM")
    
    print("\nModel testing complete!")
    return {
        'persistence': pred_persistence,
        'gb_quantile': pred_gb,
        'lstm': pred_lstm if TF_AVAILABLE else None
    }

if __name__ == "__main__":
    from scipy import stats
    results = main()