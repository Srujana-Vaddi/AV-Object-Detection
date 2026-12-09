"""
Chameleon Step C: Mixture-of-Experts (MoE) Sensor Router
Dynamically routes sensor modalities based on entropy-derived uncertainties,
environmental context, and Shapley cooperative values as specified in Slide 43 & Slide 46.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import numpy as np

from .entropy_uncertainty import SensorUncertainty
from .shapley_weighting import compute_environmental_shapley_weights, detect_environmental_context


@dataclass
class SensorRoutingDecision:
    """Encapsulates the MoE sensor routing decision for a multi-sensor frame."""
    selected_combination: str               # "CAM_ONLY", "CAM_LIDAR", "CAM_RADAR", "CAM_LIDAR_RADAR"
    gating_probabilities: Dict[str, float]  # Softmax routing probability per expert
    sensor_weights: Dict[str, float]        # Modulated active weights: {'cam': float, 'lidar': float, 'radar': float}
    active_sensors: List[str]               # e.g. ["camera", "lidar", "radar"]
    uncertainties: SensorUncertainty        # Frame-level sensor uncertainty metrics
    environmental_context: str              # "day", "night", or "rain"
    routing_rationale: str                  # Diagnostic explanation of the routing selection


class ChameleonMoERouter:
    """
    Mixture-of-Experts Router for adaptive sensor decoupling and dynamic modal weighting.
    Selects between CAM_ONLY, CAM_LIDAR, CAM_RADAR, and CAM_LIDAR_RADAR experts.
    """

    CANDIDATE_COMBINATIONS = [
        "CAM_ONLY",
        "CAM_LIDAR",
        "CAM_RADAR",
        "CAM_LIDAR_RADAR"
    ]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        moe_cfg = self.config.get("chameleon", {}).get("moe_gating", {})
        self.combinations = moe_cfg.get("combinations", self.CANDIDATE_COMBINATIONS)
        self.temperature = float(moe_cfg.get("temperature", 1.0))

    def route(
        self,
        uncertainty: SensorUncertainty,
        environmental_context: str,
        shapley_weights: Optional[Dict[str, float]] = None
    ) -> SensorRoutingDecision:
        """
        Computes routing probabilities across candidate sensor experts and outputs
        the optimal sensor combination and modulated weights.
        """
        reliabilities = {
            "cam": uncertainty.cam_reliability,
            "lidar": uncertainty.lidar_reliability,
            "radar": uncertainty.radar_reliability
        }

        # If Shapley weights are not provided, compute them on the fly
        if shapley_weights is None:
            shapley_weights = compute_environmental_shapley_weights(
                environmental_context,
                reliabilities
            )

        w_cam = shapley_weights.get("cam", 0.33)
        w_lidar = shapley_weights.get("lidar", 0.33)
        w_radar = shapley_weights.get("radar", 0.33)

        r_cam = reliabilities["cam"]
        r_lidar = reliabilities["lidar"]
        r_radar = reliabilities["radar"]

        # Calculate expert affinity / utility scores based on cooperative values
        # 1. CAM_ONLY: purely optical; penalize if camera reliability is low
        s_cam_only = w_cam * r_cam - 0.25 * (1.0 - r_cam)

        # 2. CAM_LIDAR: visual-spatial fusion
        s_cam_lidar = (
            w_cam * r_cam +
            w_lidar * r_lidar +
            0.15 * min(r_cam, r_lidar)  # synergy
        )

        # 3. CAM_RADAR: visual-kinematic fusion (useful in rain / long distance)
        s_cam_radar = (
            w_cam * r_cam +
            w_radar * r_radar +
            0.10 * min(r_cam, r_radar)
        )

        # 4. CAM_LIDAR_RADAR: full trimodal fusion
        s_all = (
            w_cam * r_cam +
            w_lidar * r_lidar +
            w_radar * r_radar +
            0.15 * min(r_cam, r_lidar) +
            0.10 * min(r_lidar, r_radar)
        )

        scores_map = {
            "CAM_ONLY": s_cam_only,
            "CAM_LIDAR": s_cam_lidar,
            "CAM_RADAR": s_cam_radar,
            "CAM_LIDAR_RADAR": s_all
        }

        # Compute softmax over candidate combinations
        expert_scores = np.array([scores_map[c] for c in self.combinations], dtype=np.float32)
        # Numerical stability shift
        scaled_scores = expert_scores / max(1e-3, self.temperature)
        exp_scores = np.exp(scaled_scores - np.max(scaled_scores))
        probs = exp_scores / np.sum(exp_scores)

        gating_probs = {c: float(p) for c, p in zip(self.combinations, probs)}

        # Hard gating / highest probability selection
        selected_expert = max(gating_probs, key=gating_probs.get)

        # Determine active sensor modalities and modulate weights
        if selected_expert == "CAM_ONLY":
            active = ["camera"]
            modulated_weights = {"cam": 1.0, "lidar": 0.0, "radar": 0.0}
            rationale = (
                f"CAM_ONLY chosen: camera reliability={r_cam:.2f}, "
                f"LiDAR={r_lidar:.2f}, Radar={r_radar:.2f}. "
                f"Auxiliary sensor contributions below gating threshold."
            )
        elif selected_expert == "CAM_LIDAR":
            active = ["camera", "lidar"]
            raw_w = {"cam": w_cam * r_cam, "lidar": w_lidar * r_lidar}
            norm = sum(raw_w.values()) or 1.0
            modulated_weights = {
                "cam": raw_w["cam"] / norm,
                "lidar": raw_w["lidar"] / norm,
                "radar": 0.0
            }
            rationale = (
                f"CAM_LIDAR chosen: visual-spatial fusion dominant under {environmental_context} context. "
                f"Camera={r_cam:.2f}, LiDAR={r_lidar:.2f}."
            )
        elif selected_expert == "CAM_RADAR":
            active = ["camera", "radar"]
            raw_w = {"cam": w_cam * r_cam, "radar": w_radar * r_radar}
            norm = sum(raw_w.values()) or 1.0
            modulated_weights = {
                "cam": raw_w["cam"] / norm,
                "lidar": 0.0,
                "radar": raw_w["radar"] / norm
            }
            rationale = (
                f"CAM_RADAR chosen: Doppler radar prioritized under {environmental_context} conditions "
                f"(Camera={r_cam:.2f}, Radar={r_radar:.2f})."
            )
        else:  # CAM_LIDAR_RADAR
            active = ["camera", "lidar", "radar"]
            raw_w = {
                "cam": w_cam * r_cam,
                "lidar": w_lidar * r_lidar,
                "radar": w_radar * r_radar
            }
            norm = sum(raw_w.values()) or 1.0
            modulated_weights = {
                "cam": raw_w["cam"] / norm,
                "lidar": raw_w["lidar"] / norm,
                "radar": raw_w["radar"] / norm
            }
            rationale = (
                f"CAM_LIDAR_RADAR chosen: Tri-modal complementary synergy engaged. "
                f"Context={environmental_context}, Cam={r_cam:.2f}, LiDAR={r_lidar:.2f}, Radar={r_radar:.2f}."
            )

        return SensorRoutingDecision(
            selected_combination=selected_expert,
            gating_probabilities=gating_probs,
            sensor_weights=modulated_weights,
            active_sensors=active,
            uncertainties=uncertainty,
            environmental_context=environmental_context,
            routing_rationale=rationale
        )
