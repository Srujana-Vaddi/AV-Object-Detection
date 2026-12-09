"""
Multimodal Fusion Module (Slide 43 Methodology)
Combines visual 2D detections from the YOLO ensemble with routed
LiDAR spatial point clouds and Radar Doppler velocity signals.
Produces final 3D bounding boxes (x, y, z, l, w, h, θ), class, and velocity (vx, vy).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from geometry_utils import (
    quaternion_to_rotation_matrix,
    transform_points,
    filter_points_in_2d_box
)
from yolo_ensemble import EnsembledDetection
from chameleon.moe_router import SensorRoutingDecision
from data_loader import MultiSensorFrame


# Empirical 3D bounding box prior dimensions (length, width, height in meters)
# Derived from nuScenes dataset benchmark distributions
NUSCENES_CLASS_PRIORS: Dict[str, Dict[str, float]] = {
    "car": {"length": 4.62, "width": 1.92, "height": 1.69},
    "truck": {"length": 6.50, "width": 2.35, "height": 2.62},
    "bus": {"length": 11.46, "width": 2.95, "height": 3.80},
    "person": {"length": 0.73, "width": 0.68, "height": 1.76},
    "pedestrian": {"length": 0.73, "width": 0.68, "height": 1.76},
    "bicycle": {"length": 1.82, "width": 0.64, "height": 1.39},
    "motorcycle": {"length": 1.95, "width": 0.68, "height": 1.47},
    "traffic light": {"length": 0.50, "width": 0.50, "height": 1.20},
    "stop sign": {"length": 0.45, "width": 0.45, "height": 1.00},
}

DEFAULT_OBJECT_PRIOR = {"length": 3.0, "width": 1.5, "height": 1.5}


@dataclass
class FusedObject3D:
    """
    Final 3D Object Detection Output as mandated by Slide 43.
    Contains (x, y, z, l, w, h, θ), class, and velocity (vx, vy).
    Coordinates are defined in the canonical Ego-vehicle coordinate frame
    (x: right, y: forward, z: up).
    """
    # 3D bounding box in Ego vehicle frame: (x, y, z, length, width, height, yaw_theta)
    box_3d: Tuple[float, float, float, float, float, float, float]
    # 3D bounding box in Camera frame (x: right, y: down, z: forward)
    box_cam_3d: Tuple[float, float, float, float, float, float, float]
    # Class labels
    class_name: str
    class_id: int
    # Kinematic velocity vector (vx, vy) in m/s in Ego vehicle frame
    velocity: Tuple[float, float]
    # Multimodal confidence score modulated by Chameleon weights [0, 1]
    confidence: float
    # Originating 2D visual bounding box (x1, y1, x2, y2) in pixels
    box_2d: Tuple[float, float, float, float]
    # Diagnostic modality metadata
    active_sensors: List[str]
    lidar_point_count: int
    radar_point_count: int
    depth_source: str       # 'lidar_spatial' or 'camera_prior'
    velocity_source: str    # 'radar_doppler' or 'unobserved'


class MultimodalFusionModule:
    """
    Multimodal Fusion engine implementing Stage 7 of the Slide 43 Methodology.
    Associates LiDAR spatial points with YOLO 2D bounding boxes using actual
    nuScenes calibration, and extracts Radar Doppler velocity when Radar is active.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        fusion_cfg = self.config.get("fusion", {})

        self.frustum_expand_ratio = float(fusion_cfg.get("frustum_expand_ratio", 0.15))
        self.min_lidar_points = int(fusion_cfg.get("min_lidar_points_per_box", 3))
        self.radar_association_radius = float(fusion_cfg.get("radar_association_radius_m", 3.5))

    def _get_class_prior(self, class_name: str) -> Dict[str, float]:
        name_lower = class_name.lower()
        for k, v in NUSCENES_CLASS_PRIORS.items():
            if k in name_lower or name_lower in k:
                return v
        return DEFAULT_OBJECT_PRIOR

    def _estimate_heading(
        self,
        cluster_pts_ego: np.ndarray,
        velocity_ego: Tuple[float, float],
        center_ego: np.ndarray
    ) -> float:
        """
        Estimates object yaw orientation θ in the horizontal ground plane (Ego frame).
        Uses kinematic velocity heading when moving, 2D PCA when points are sufficient,
        or radial line-of-sight ray as fallback.
        """
        vx, vy = velocity_ego
        speed = np.hypot(vx, vy)
        
        # 1. If Doppler velocity indicates movement (> 0.5 m/s), orientation follows velocity
        if speed > 0.5:
            return float(np.arctan2(vy, vx))

        # 2. If sufficient LiDAR points exist (>= 10), use horizontal 2D PCA
        if len(cluster_pts_ego) >= 10:
            xy = cluster_pts_ego[:, :2] - np.mean(cluster_pts_ego[:, :2], axis=0)
            cov = np.cov(xy, rowvar=False)
            if cov.shape == (2, 2) and not np.isnan(cov).any():
                eigenvals, eigenvecs = np.linalg.eigh(cov)
                # Principal axis corresponds to largest eigenvalue
                max_vec = eigenvecs[:, np.argmax(eigenvals)]
                theta = float(np.arctan2(max_vec[1], max_vec[0]))
                return theta

        # 3. Default to radial line-of-sight angle from sensor to object
        x, y = center_ego[0], center_ego[1]
        theta_ray = float(np.arctan2(y, x) - np.pi / 2.0)
        return theta_ray

    def fuse(
        self,
        ensembled_detections: List[EnsembledDetection],
        routing_decision: SensorRoutingDecision,
        frame: MultiSensorFrame
    ) -> List[FusedObject3D]:
        """
        Executes multimodal fusion combining 2D YOLO detections, routed LiDAR spatial data,
        and Radar Doppler kinematic signals into final 3D bounding boxes.
        
        Args:
            ensembled_detections: 2D object detections from YOLO ensemble (v9 + v10 + 11)
            routing_decision: Chameleon MoE decision with active sensor modalities
            frame: Synchronized nuScenes multi-sensor frame with calibrations
        Returns:
            fused_objects_3d: list of FusedObject3D records
        """
        if not ensembled_detections:
            return []

        active_sensors = routing_decision.active_sensors
        is_lidar_active = "lidar" in active_sensors and len(frame.lidar_points) > 0
        is_radar_active = "radar" in active_sensors and len(frame.radar_points) > 0

        sensor_weights = routing_decision.sensor_weights
        w_cam = sensor_weights.get("cam", 0.5)
        w_lidar = sensor_weights.get("lidar", 0.35)
        w_radar = sensor_weights.get("radar", 0.15)

        # ---------------- 1. LIDAR CALIBRATION TRANSFORMATION ----------------
        # Transform LiDAR points into Camera coordinate frame using nuScenes calibration
        pts_lidar_cam = np.empty((0, 3), dtype=np.float32)
        if is_lidar_active:
            pts_lidar_cam = transform_points(
                frame.lidar_points[:, :3],
                trans_src=frame.lidar_trans,
                rot_src=frame.lidar_rot,
                trans_dst=frame.cam_trans,
                rot_dst=frame.cam_rot
            )

        # ---------------- 2. RADAR CALIBRATION & VELOCITY PREPARATION ----------------
        # Transform Radar points and compensated velocities into Ego vehicle frame
        pts_radar_ego = np.empty((0, 3), dtype=np.float32)
        vel_radar_ego = np.empty((0, 2), dtype=np.float32)
        if is_radar_active:
            # Radar positions -> Ego frame
            pts_radar_ego = transform_points(
                frame.radar_points[:, :3],
                trans_src=frame.radar_trans,
                rot_src=frame.radar_rot,
                trans_dst=[0.0, 0.0, 0.0],
                rot_dst=[1.0, 0.0, 0.0, 0.0]
            )
            # Radar velocities -> Ego frame via rotation matrix
            R_radar = quaternion_to_rotation_matrix(frame.radar_rot)
            # frame.radar_points columns 3 & 4 are vx_comp, vy_comp
            raw_vel_3d = np.stack([
                frame.radar_points[:, 3],
                frame.radar_points[:, 4],
                np.zeros(len(frame.radar_points), dtype=np.float32)
            ], axis=0)
            vel_ego_3d = (R_radar @ raw_vel_3d).T
            vel_radar_ego = vel_ego_3d[:, :2]

        fx = frame.camera_intrinsic[0, 0]
        fy = frame.camera_intrinsic[1, 1]
        cx = frame.camera_intrinsic[0, 2]
        cy = frame.camera_intrinsic[1, 2]

        fused_results: List[FusedObject3D] = []

        # ---------------- 3. PER-DETECTION MULTIMODAL ASSOCIATION ----------------
        for det in ensembled_detections:
            x1, y1, x2, y2 = det.box_2d
            box_w_px = max(1.0, x2 - x1)
            box_h_px = max(1.0, y2 - y1)
            u_center = (x1 + x2) / 2.0
            v_center = (y1 + y2) / 2.0

            prior = self._get_class_prior(det.class_name)
            prior_l = prior["length"]
            prior_w = prior["width"]
            prior_h = prior["height"]

            # --- A. Spatial LiDAR Association & Depth Estimation ---
            cluster_cam = np.empty((0, 3), dtype=np.float32)
            depth_source = "camera_prior"

            if is_lidar_active and len(pts_lidar_cam) > 0:
                # Capture LiDAR points within frustum of the 2D bounding box
                pts_frustum, _ = filter_points_in_2d_box(
                    pts_lidar_cam,
                    det.box_2d,
                    frame.camera_intrinsic,
                    expand_ratio=self.frustum_expand_ratio
                )

                if len(pts_frustum) >= self.min_lidar_points:
                    # Statistical foreground depth clustering (discard background clutter)
                    z_pts = pts_frustum[:, 2]
                    z_min = float(np.percentile(z_pts, 8))
                    # Retain points within the expected vehicle/object length window
                    depth_window = max(3.0, prior_l + 1.0)
                    foreground_mask = (z_pts >= max(0.5, z_min - 0.5)) & (z_pts <= z_min + depth_window)
                    cluster_candidates = pts_frustum[foreground_mask]

                    if len(cluster_candidates) >= self.min_lidar_points:
                        cluster_cam = cluster_candidates
                        depth_source = "lidar_spatial"

            # Compute 3D center and dimensions in Camera Frame
            if depth_source == "lidar_spatial":
                x_cam = float(np.median(cluster_cam[:, 0]))
                y_cam = float(np.median(cluster_cam[:, 1]))
                z_cam = float(np.median(cluster_cam[:, 2]))
                lidar_pts_count = len(cluster_cam)

                # Refine dimensions if sufficient points exist, bounded by prior envelope
                if lidar_pts_count >= 15:
                    spread_x = float(np.ptp(cluster_cam[:, 0]))
                    spread_y = float(np.ptp(cluster_cam[:, 1]))
                    spread_z = float(np.ptp(cluster_cam[:, 2]))
                    w_3d = float(np.clip(spread_x, prior_w * 0.7, prior_w * 1.4))
                    h_3d = float(np.clip(spread_y, prior_h * 0.7, prior_h * 1.4))
                    l_3d = float(np.clip(spread_z, prior_l * 0.7, prior_l * 1.4))
                else:
                    l_3d, w_3d, h_3d = prior_l, prior_w, prior_h
            else:
                # Monocular pinhole geometric depth projection using class height prior
                z_cam = float((fy * prior_h) / box_h_px)
                x_cam = float(((u_center - cx) * z_cam) / fx)
                y_cam = float(((v_center - cy) * z_cam) / fy)
                l_3d, w_3d, h_3d = prior_l, prior_w, prior_h
                lidar_pts_count = 0

            # Transform 3D center from Camera Frame to Ego Vehicle Frame
            center_cam_arr = np.array([[x_cam, y_cam, z_cam]], dtype=np.float32)
            center_ego_arr = transform_points(
                center_cam_arr,
                trans_src=frame.cam_trans,
                rot_src=frame.cam_rot,
                trans_dst=[0.0, 0.0, 0.0],
                rot_dst=[1.0, 0.0, 0.0, 0.0]
            )
            x_ego = float(center_ego_arr[0, 0])
            y_ego = float(center_ego_arr[0, 1])
            z_ego = float(center_ego_arr[0, 2])

            # Transform LiDAR cluster to Ego Frame for heading estimation if available
            cluster_ego = np.empty((0, 3), dtype=np.float32)
            if len(cluster_cam) > 0:
                cluster_ego = transform_points(
                    cluster_cam,
                    trans_src=frame.cam_trans,
                    rot_src=frame.cam_rot,
                    trans_dst=[0.0, 0.0, 0.0],
                    rot_dst=[1.0, 0.0, 0.0, 0.0]
                )

            # --- B. Radar Doppler Association & Velocity Estimation ---
            vx_ego = 0.0
            vy_ego = 0.0
            radar_pts_count = 0
            velocity_source = "unobserved"

            if is_radar_active and len(pts_radar_ego) > 0:
                # Query Radar returns within association radius in the horizontal plane (Ego frame)
                dx = pts_radar_ego[:, 0] - x_ego
                dy = pts_radar_ego[:, 1] - y_ego
                dist_xy = np.hypot(dx, dy)
                matched_indices = np.where(dist_xy <= self.radar_association_radius)[0]

                if len(matched_indices) > 0:
                    vx_ego = float(np.median(vel_radar_ego[matched_indices, 0]))
                    vy_ego = float(np.median(vel_radar_ego[matched_indices, 1]))
                    radar_pts_count = len(matched_indices)
                    velocity_source = "radar_doppler"

            # --- C. Orientation Yaw θ Estimation ---
            theta_ego = self._estimate_heading(
                cluster_ego,
                (vx_ego, vy_ego),
                np.array([x_ego, y_ego, z_ego])
            )
            # Camera frame yaw
            theta_cam = float(np.arctan2(x_cam, z_cam))

            # --- D. Multimodal Confidence Modulation ---
            s_cam = det.confidence
            s_lidar = min(1.0, lidar_pts_count / 15.0) if is_lidar_active else 0.0
            s_radar = 1.0 if velocity_source == "radar_doppler" else (0.5 if is_radar_active else 0.0)

            if depth_source == "lidar_spatial":
                fused_conf = w_cam * s_cam + w_lidar * s_lidar + w_radar * s_radar
            else:
                # Modest penalty when relying solely on monocular depth projection
                fused_conf = (w_cam * s_cam + w_radar * s_radar) * 0.85

            fused_conf = float(np.clip(fused_conf, 0.05, 1.0))

            fused_results.append(
                FusedObject3D(
                    box_3d=(x_ego, y_ego, z_ego, l_3d, w_3d, h_3d, theta_ego),
                    box_cam_3d=(x_cam, y_cam, z_cam, l_3d, w_3d, h_3d, theta_cam),
                    class_name=det.class_name,
                    class_id=det.class_id,
                    velocity=(vx_ego, vy_ego),
                    confidence=fused_conf,
                    box_2d=det.box_2d,
                    active_sensors=active_sensors,
                    lidar_point_count=lidar_pts_count,
                    radar_point_count=radar_pts_count,
                    depth_source=depth_source,
                    velocity_source=velocity_source
                )
            )

        # Sort detections descending by fused confidence score
        fused_results.sort(key=lambda o: o.confidence, reverse=True)
        return fused_results
