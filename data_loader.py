"""
Synchronized Multi-Sensor Data Loader for nuScenes v1.0-mini
Reads synchronized Camera RGB, LiDAR point clouds, and Radar signals
as mandated by Stage 1 & 2 of the Slide 43 Methodology.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np


@dataclass
class MultiSensorFrame:
    """Represents a synchronized multi-sensor frame from an autonomous vehicle."""
    sample_token: str
    scene_name: str
    scene_description: str
    timestamp: int
    # Camera data
    camera_image: np.ndarray             # (H, W, 3) BGR image
    camera_path: str
    camera_intrinsic: np.ndarray         # (3, 3) intrinsic matrix
    cam_trans: List[float]               # [tx, ty, tz]
    cam_rot: List[float]                 # [w, x, y, z] quaternion
    # LiDAR data
    lidar_points: np.ndarray             # (N, 4) [x, y, z, intensity] in LiDAR frame
    lidar_trans: List[float]
    lidar_rot: List[float]
    # Radar data
    radar_points: np.ndarray             # (M, 5) [x, y, z, vx, vy] in Radar frame
    radar_trans: List[float]
    radar_rot: List[float]
    # Ground truth annotations
    ground_truth_boxes: List[Dict[str, Any]]


class NuScenesMiniLoader:
    """
    Parses and synchronizes raw nuScenes v1.0-mini data without external binary devkit overhead.
    """

    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        self.meta_dir = os.path.join(dataset_root, "v1.0-mini")
        
        if not os.path.exists(self.meta_dir):
            raise FileNotFoundError(f"nuScenes metadata not found at {self.meta_dir}")

        self._load_tables()
        self._build_indices()

    def _load_json(self, name: str) -> List[Dict[str, Any]]:
        path = os.path.join(self.meta_dir, f"{name}.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_tables(self):
        self.scenes = self._load_json("scene")
        self.samples = self._load_json("sample")
        self.sample_data = self._load_json("sample_data")
        self.sample_annotations = self._load_json("sample_annotation")
        self.calibrated_sensors = self._load_json("calibrated_sensor")
        self.sensors = self._load_json("sensor")

    def _build_indices(self):
        # Quick token-based lookup maps
        self.calibrated_sensor_map = {cs["token"]: cs for cs in self.calibrated_sensors}
        self.sensor_map = {s["token"]: s for s in self.sensors}
        self.scene_map = {sc["token"]: sc for sc in self.scenes}

        # Map sample_token -> annotations
        self.sample_to_annotations: Dict[str, List[Dict[str, Any]]] = {}
        for ann in self.sample_annotations:
            st = ann["sample_token"]
            self.sample_to_annotations.setdefault(st, []).append(ann)

        # Map sample_token -> {channel_name: sample_data_record}
        self.sample_to_channels: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for sd in self.sample_data:
            if sd["is_key_frame"]:
                st = sd["sample_token"]
                cs = self.calibrated_sensor_map[sd["calibrated_sensor_token"]]
                s = self.sensor_map[cs["sensor_token"]]
                channel = s["channel"]
                self.sample_to_channels.setdefault(st, {})[channel] = sd

        # Chronologically ordered samples per scene
        self.scene_samples: Dict[str, List[Dict[str, Any]]] = {}
        for s in sorted(self.samples, key=lambda x: x["timestamp"]):
            self.scene_samples.setdefault(s["scene_token"], []).append(s)

    def get_scenes(self) -> List[Dict[str, Any]]:
        return self.scenes

    def load_lidar_points(self, rel_path: str) -> np.ndarray:
        """Loads nuScenes LiDAR binary file (.pcd.bin)."""
        full_path = os.path.join(self.dataset_root, rel_path)
        if not os.path.exists(full_path):
            return np.empty((0, 4), dtype=np.float32)
        scan = np.fromfile(full_path, dtype=np.float32).reshape(-1, 5)
        # Returns [x, y, z, intensity]
        return scan[:, :4]

    def load_radar_points(self, rel_path: str) -> np.ndarray:
        """Loads nuScenes Radar PCD binary file."""
        full_path = os.path.join(self.dataset_root, rel_path)
        if not os.path.exists(full_path):
            return np.empty((0, 5), dtype=np.float32)

        with open(full_path, "rb") as f:
            header = []
            while True:
                line = f.readline().decode("ascii", errors="ignore").strip()
                header.append(line)
                if line.startswith("DATA binary"):
                    break

            num_points = int([l.split()[1] for l in header if l.startswith("POINTS")][0])
            dt = np.dtype([
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("dyn_prop", "u1"), ("id", "<u2"), ("rcs", "<f4"),
                ("vx", "<f4"), ("vy", "<f4"), ("vx_comp", "<f4"), ("vy_comp", "<f4"),
                ("is_quality_valid", "u1"), ("ambig_state", "u1"),
                ("x_rms", "u1"), ("y_rms", "u1"), ("invalid_state", "u1"),
                ("pdh0", "u1"), ("vx_rms", "u1"), ("vy_rms", "u1")
            ])
            data = np.frombuffer(f.read(), dtype=dt, count=num_points)
            if len(data) == 0:
                return np.empty((0, 5), dtype=np.float32)

            pts = np.stack([
                data["x"], data["y"], data["z"],
                data["vx_comp"], data["vy_comp"]
            ], axis=-1).astype(np.float32)
            return pts

    def get_frame(self, sample_token: str) -> Optional[MultiSensorFrame]:
        """Loads a synchronized multi-sensor frame for a sample token."""
        channels = self.sample_to_channels.get(sample_token)
        if not channels:
            return None

        # Require front camera, LiDAR, and front radar
        if "CAM_FRONT" not in channels or "LIDAR_TOP" not in channels:
            return None

        cam_sd = channels["CAM_FRONT"]
        cam_cs = self.calibrated_sensor_map[cam_sd["calibrated_sensor_token"]]
        cam_path = os.path.join(self.dataset_root, cam_sd["filename"])
        cam_img = cv2.imread(cam_path)
        if cam_img is None:
            return None

        lidar_sd = channels["LIDAR_TOP"]
        lidar_cs = self.calibrated_sensor_map[lidar_sd["calibrated_sensor_token"]]
        lidar_pts = self.load_lidar_points(lidar_sd["filename"])

        radar_sd = channels.get("RADAR_FRONT")
        if radar_sd:
            radar_cs = self.calibrated_sensor_map[radar_sd["calibrated_sensor_token"]]
            radar_pts = self.load_radar_points(radar_sd["filename"])
        else:
            radar_cs = cam_cs
            radar_pts = np.empty((0, 5), dtype=np.float32)

        sample = next(s for s in self.samples if s["token"] == sample_token)
        scene = self.scene_map[sample["scene_token"]]

        return MultiSensorFrame(
            sample_token=sample_token,
            scene_name=scene["name"],
            scene_description=scene["description"],
            timestamp=sample["timestamp"],
            camera_image=cam_img,
            camera_path=cam_path,
            camera_intrinsic=np.array(cam_cs["camera_intrinsic"], dtype=np.float32),
            cam_trans=cam_cs["translation"],
            cam_rot=cam_cs["rotation"],
            lidar_points=lidar_pts,
            lidar_trans=lidar_cs["translation"],
            lidar_rot=lidar_cs["rotation"],
            radar_points=radar_pts,
            radar_trans=radar_cs["translation"],
            radar_rot=radar_cs["rotation"],
            ground_truth_boxes=self.sample_to_annotations.get(sample_token, [])
        )
