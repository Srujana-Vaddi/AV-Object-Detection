"""
Chameleon Step A: Entropy-based Perception Uncertainty Estimation
Estimates the reliability and perception uncertainty of Camera, LiDAR, and Radar
as specified in Slide 43 (Step A) and Slide 46.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SensorUncertainty:
    """Perception uncertainty and reliability metrics for each sensor modality."""
    # Camera metrics
    cam_entropy: float        # Normalized Shannon entropy [0, 1]
    cam_contrast: float       # Standard deviation of luminance
    cam_reliability: float    # Computed reliability score [0, 1]
    cam_uncertainty: float    # 1 - cam_reliability
    # LiDAR metrics
    lidar_entropy: float      # Spatial depth dispersion entropy [0, 1]
    lidar_point_count: int
    lidar_reliability: float  # [0, 1]
    lidar_uncertainty: float  # 1 - lidar_reliability
    # Radar metrics
    radar_entropy: float      # Velocity / RCS distribution entropy [0, 1]
    radar_point_count: int
    radar_reliability: float  # [0, 1]
    radar_uncertainty: float  # 1 - radar_reliability


def calculate_sensor_entropies(
    camera_image: np.ndarray,
    lidar_points: np.ndarray,
    radar_points: np.ndarray
) -> SensorUncertainty:
    """
    Computes perception entropy and reliability for each sensor in the current frame.
    """
    # ---------------- 1. CAMERA ENTROPY & RELIABILITY ----------------
    gray = cv2.cvtColor(camera_image, cv2.COLOR_BGR2GRAY)
    hist, _ = np.histogram(gray, bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    # Maximum entropy for 256 bins is log2(256) = 8.0
    cam_shannon = -np.sum(hist * np.log2(hist)) / 8.0
    cam_contrast = float(np.std(gray))
    mean_val = float(np.mean(gray))

    # Reliability penalizes extreme darkness (<30) or extreme blowout (>230)
    exposure_penalty = 1.0
    if mean_val < 30:
        exposure_penalty = max(0.2, mean_val / 30.0)
    elif mean_val > 230:
        exposure_penalty = max(0.3, (255.0 - mean_val) / 25.0)

    contrast_factor = min(1.0, cam_contrast / 45.0)
    cam_rel = float(np.clip(0.6 * cam_shannon + 0.4 * contrast_factor, 0.05, 1.0) * exposure_penalty)
    cam_unc = 1.0 - cam_rel

    # ---------------- 2. LIDAR ENTROPY & RELIABILITY ----------------
    lidar_n = len(lidar_points)
    if lidar_n > 0:
        depths = np.linalg.norm(lidar_points[:, :3], axis=1)
        depth_hist, _ = np.histogram(depths, bins=50, range=(1.0, 80.0), density=True)
        depth_hist = depth_hist[depth_hist > 0]
        max_lidar_ent = np.log2(50.0)
        lidar_ent = float(-np.sum(depth_hist * np.log2(depth_hist)) / max_lidar_ent)
        
        # Point count health (healthy frame on nuScenes ~30,000 points)
        density_factor = float(np.clip(lidar_n / 15000.0, 0.1, 1.0))
        lidar_rel = float(np.clip(0.5 * lidar_ent + 0.5 * density_factor, 0.05, 1.0))
    else:
        lidar_ent = 0.0
        lidar_rel = 0.05
    lidar_unc = 1.0 - lidar_rel

    # ---------------- 3. RADAR ENTROPY & RELIABILITY ----------------
    radar_n = len(radar_points)
    if radar_n > 0:
        # Radar returns radial velocity [vx, vy]
        speeds = np.linalg.norm(radar_points[:, 3:5], axis=1) if radar_points.shape[1] >= 5 else np.zeros(radar_n)
        speed_hist, _ = np.histogram(speeds, bins=20, range=(0.0, 30.0), density=True)
        speed_hist = speed_hist[speed_hist > 0]
        max_radar_ent = np.log2(20.0) if len(speed_hist) > 0 else 1.0
        radar_ent = float(-np.sum(speed_hist * np.log2(speed_hist)) / max_radar_ent) if len(speed_hist) > 0 else 0.5
        
        radar_density = float(np.clip(radar_n / 40.0, 0.2, 1.0))
        radar_rel = float(np.clip(0.4 * radar_ent + 0.6 * radar_density, 0.1, 1.0))
    else:
        radar_ent = 0.0
        radar_rel = 0.1
    radar_unc = 1.0 - radar_rel

    return SensorUncertainty(
        cam_entropy=float(cam_shannon),
        cam_contrast=float(cam_contrast),
        cam_reliability=float(cam_rel),
        cam_uncertainty=float(cam_unc),
        lidar_entropy=float(lidar_ent),
        lidar_point_count=int(lidar_n),
        lidar_reliability=float(lidar_rel),
        lidar_uncertainty=float(lidar_unc),
        radar_entropy=float(radar_ent),
        radar_point_count=int(radar_n),
        radar_reliability=float(radar_rel),
        radar_uncertainty=float(radar_unc)
    )
