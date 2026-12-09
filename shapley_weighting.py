"""
Chameleon Step B: Shapley-Value Weighting
Assesses environmental influence (Day, Night, Rain) and calculates
the cooperative marginal contribution (Shapley value) of each sensor modality
as specified in Slide 43 (Step B) and Slide 46.
"""

from typing import Dict, Tuple
import numpy as np


def detect_environmental_context(scene_description: str, mean_pixel_intensity: float) -> str:
    """
    Classifies environmental condition into 'day', 'night', or 'rain'
    using scene metadata tags and optical verification.
    """
    desc = scene_description.lower()
    if "rain" in desc or "wet" in desc:
        return "rain"
    elif "night" in desc or mean_pixel_intensity < 40.0:
        return "night"
    else:
        return "day"


def compute_environmental_shapley_weights(
    env_context: str,
    sensor_reliabilities: Dict[str, float]
) -> Dict[str, float]:
    """
    Calculates Shapley values phi_i for sensors in N = {camera, lidar, radar}.
    
    Formula:
      phi_i = sum_{S subseteq N \\ {i}} [ |S|!(|N|-|S|-1)! / |N|! ] * [ v(S U {i}) - v(S) ]
    
    Args:
        env_context: 'day', 'night', or 'rain'
        sensor_reliabilities: dict with keys 'cam', 'lidar', 'radar' in [0, 1]
    Returns:
        shapley_weights: dict with normalized weights summing to 1.0
    """
    # Base environmental utility priors
    if env_context == "night":
        base_utility = {"cam": 0.20, "lidar": 0.55, "radar": 0.25}
    elif env_context == "rain":
        base_utility = {"cam": 0.25, "lidar": 0.35, "radar": 0.40}
    else:  # day
        base_utility = {"cam": 0.50, "lidar": 0.35, "radar": 0.15}

    # Modulate base environmental utilities by current frame reliabilities
    u_cam = base_utility["cam"] * sensor_reliabilities.get("cam", 1.0)
    u_lidar = base_utility["lidar"] * sensor_reliabilities.get("lidar", 1.0)
    u_radar = base_utility["radar"] * sensor_reliabilities.get("radar", 1.0)

    # Coalition value function v(S) with submodular synergy
    # Non-linear diminishing returns / complementary sensor synergy
    def v(coalition: set) -> float:
        if not coalition:
            return 0.0
        val = 0.0
        if "cam" in coalition:
            val += u_cam
        if "lidar" in coalition:
            val += u_lidar
        if "radar" in coalition:
            val += u_radar
        
        # Synergy bonus for multi-modal complementary sensors
        if "cam" in coalition and "lidar" in coalition:
            val += 0.10 * min(u_cam, u_lidar)  # Spatial-visual complement
        if "lidar" in coalition and "radar" in coalition:
            val += 0.08 * min(u_lidar, u_radar)  # Geometric-velocity complement
        return val

    sensors = ["cam", "lidar", "radar"]
    N = len(sensors)
    fact = [1, 1, 2, 6]  # Factorials 0!, 1!, 2!, 3!

    shapley_values = {}
    for i in sensors:
        other_sensors = [s for s in sensors if s != i]
        phi_i = 0.0
        # Iterate over all subsets of other_sensors
        for subset_mask in range(1 << len(other_sensors)):
            subset = {other_sensors[j] for j in range(len(other_sensors)) if (subset_mask & (1 << j))}
            cardinality = len(subset)
            weight = (fact[cardinality] * fact[N - cardinality - 1]) / float(fact[N])
            marginal_contribution = v(subset | {i}) - v(subset)
            phi_i += weight * marginal_contribution

        shapley_values[i] = max(1e-4, phi_i)

    # Normalize Shapley weights so sum == 1.0
    total = sum(shapley_values.values())
    normalized_weights = {k: v / total for k, v in shapley_values.items()}

    return normalized_weights
