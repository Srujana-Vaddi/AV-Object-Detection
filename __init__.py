"""
Chameleon: Adaptive Multisensor Decoupling Module
Implements Chameleon Steps A, B, and C as specified on Slide 43 & Slide 46.
"""

from .entropy_uncertainty import calculate_sensor_entropies, SensorUncertainty
from .shapley_weighting import compute_environmental_shapley_weights
from .moe_router import ChameleonMoERouter, SensorRoutingDecision

__all__ = [
    "calculate_sensor_entropies",
    "SensorUncertainty",
    "compute_environmental_shapley_weights",
    "ChameleonMoERouter",
    "SensorRoutingDecision"
]
