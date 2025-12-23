"""GPU-accelerated signal generation using AMD ROCm/HIP."""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class Signal:
    """Trading signal output."""

    symbol: str
    direction: int  # 1 = long, -1 = short, 0 = neutral
    strength: float  # 0 to 1
    features: Dict[str, float]
    timestamp: int


class SignalEngine:
    """High-throughput signal generation on AMD GPUs.

    Processes market data through GPU-accelerated feature
    computation and model inference pipelines.
    """

    def __init__(
        self,
        device_id: int = 0,
        batch_size: int = 1024,
        precision: str = "float32"
    ):
        """Initialize signal engine.

        Args:
            device_id: ROCm device ID
            batch_size: Processing batch size
            precision: Compute precision (float32, float16)
        """
        self.device_id = device_id
        self.batch_size = batch_size
        self.precision = precision
        self._models = {}
        self._feature_buffer = None

    def _to_gpu(self, data: np.ndarray) -> np.ndarray:
        """Transfer data to GPU memory.

        Args:
            data: NumPy array

        Returns:
            GPU array (simulated as NumPy for portability)
        """
        # In production, this would use HIP/ROCm memory transfer
        return data.astype(np.float32 if self.precision == "float32" else np.float16)

    def _from_gpu(self, data: np.ndarray) -> np.ndarray:
        """Transfer data from GPU memory.

        Args:
            data: GPU array

        Returns:
            NumPy array
        """
        return np.asarray(data, dtype=np.float64)

    def compute_features(
        self,
        prices: np.ndarray,
        volumes: np.ndarray,
        timestamps: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute trading features on GPU.

        Args:
            prices: OHLCV price data [n_bars, 4]
            volumes: Volume data [n_bars]
            timestamps: Timestamp data [n_bars]

        Returns:
            Dictionary of feature arrays
        """
        prices_gpu = self._to_gpu(prices)
        volumes_gpu = self._to_gpu(volumes)

        close = prices_gpu[:, 3]
        high = prices_gpu[:, 1]
        low = prices_gpu[:, 2]

        features = {}

        # Returns at multiple horizons
        for horizon in [1, 5, 10, 20, 60]:
            if len(close) > horizon:
                ret = (close[horizon:] - close[:-horizon]) / close[:-horizon]
                features[f'return_{horizon}'] = self._from_gpu(
                    np.pad(ret, (horizon, 0), mode='constant')
                )

        # Volatility
        for window in [10, 20, 60]:
            if len(close) > window:
                vol = np.array([
                    np.std(close[max(0, i-window):i])
                    for i in range(1, len(close) + 1)
                ])
                features[f'volatility_{window}'] = vol

        # Volume features
        vol_ma = np.convolve(volumes_gpu, np.ones(20)/20, mode='same')
        features['volume_ratio'] = self._from_gpu(volumes_gpu / (vol_ma + 1e-10))

        # Price range
        features['range'] = self._from_gpu((high - low) / (close + 1e-10))

        # RSI
        delta = np.diff(close, prepend=close[0])
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        avg_gain = np.convolve(gains, np.ones(14)/14, mode='same')
        avg_loss = np.convolve(losses, np.ones(14)/14, mode='same')

        rs = avg_gain / (avg_loss + 1e-10)
        features['rsi'] = self._from_gpu(100 - 100 / (1 + rs))

        return features

    def generate_signals(
        self,
        symbols: List[str],
        market_data: Dict[str, Dict[str, np.ndarray]]
    ) -> List[Signal]:
        """Generate trading signals for multiple symbols.

        Args:
            symbols: List of symbol identifiers
            market_data: Dictionary of symbol -> {prices, volumes, timestamps}

        Returns:
            List of Signal objects
        """
        signals = []

        for symbol in symbols:
            data = market_data.get(symbol)
            if data is None:
                continue

            features = self.compute_features(
                data['prices'],
                data['volumes'],
                data['timestamps']
            )

            # Combine features into signal
            latest_features = {
                k: float(v[-1]) for k, v in features.items()
            }

            # Simple momentum + mean reversion signal
            momentum = latest_features.get('return_20', 0)
            rsi = latest_features.get('rsi', 50)
            vol_ratio = latest_features.get('volume_ratio', 1)

            # Signal logic
            if momentum > 0.02 and rsi < 70 and vol_ratio > 1.2:
                direction = 1
                strength = min(momentum * 10, 1.0)
            elif momentum < -0.02 and rsi > 30 and vol_ratio > 1.2:
                direction = -1
                strength = min(abs(momentum) * 10, 1.0)
            else:
                direction = 0
                strength = 0.0

            signals.append(Signal(
                symbol=symbol,
                direction=direction,
                strength=strength,
                features=latest_features,
                timestamp=int(data['timestamps'][-1])
            ))

        return signals

    def load_model(
        self,
        name: str,
        model_path: str
    ) -> None:
        """Load ML model for inference.

        Args:
            name: Model identifier
            model_path: Path to serialized model
        """
        # In production, load ONNX or custom model format
        self._models[name] = {'path': model_path, 'loaded': True}

    def predict(
        self,
        model_name: str,
        features: np.ndarray
    ) -> np.ndarray:
        """Run model inference on GPU.

        Args:
            model_name: Model identifier
            features: Feature matrix [n_samples, n_features]

        Returns:
            Model predictions
        """
        if model_name not in self._models:
            raise ValueError(f"Model {model_name} not loaded")

        features_gpu = self._to_gpu(features)

        # Placeholder for actual inference
        predictions = np.random.randn(len(features_gpu))

        return self._from_gpu(predictions)
