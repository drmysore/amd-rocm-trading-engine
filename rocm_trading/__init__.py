"""AMD ROCm Trading Engine - High-performance GPU trading on AMD hardware."""

__version__ = "0.1.0"
__author__ = "Dr. Supreeth Mysore"

from .signal_engine import SignalEngine
from .portfolio_optimizer import ROCmOptimizer
from .risk_manager import RealTimeRisk
from .execution import ExecutionEngine

__all__ = [
    "SignalEngine",
    "ROCmOptimizer",
    "RealTimeRisk",
    "ExecutionEngine",
]
