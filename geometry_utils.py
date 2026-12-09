"""
Geometry and Coordinate Transformation Utilities
Handles conversions between Sensor frames (LiDAR, Radar), Ego-vehicle frame,
Camera frame, and 2D Image plane.
"""

from typing import Tuple, List, Optional
import numpy as np


def quaternion_to_rotation_matrix(q: List[float]) -> np.ndarray:
    """
    Converts a quaternion [w, x, y, z] to a 3x3 rotation matrix.
    """
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y**2 + z**2), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x**2 + z**2), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x**2 + y**2)]
    ], dtype=np.float32)


def transform_points(
    points: np.ndarray,
    trans_src: List[float],
    rot_src: List[float],
    trans_dst: List[float],
    rot_dst: List[float]
) -> np.ndarray:
    """
    Transforms 3D points from Source Sensor frame to Destination Sensor frame via Ego frame.
    P_ego = R_src * P_src + T_src
    P_dst = R_dst^T * (P_ego - T_dst)
    
    Args:
        points: (N, 3) float array of (x, y, z)
        trans_src: [tx, ty, tz] of source sensor in ego frame
        rot_src: [w, x, y, z] quaternion of source sensor in ego frame
        trans_dst: [tx, ty, tz] of destination sensor in ego frame
        rot_dst: [w, x, y, z] quaternion of destination sensor in ego frame
    Returns:
        transformed_points: (N, 3) in destination frame
    """
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float32)

    pts = points[:, :3].astype(np.float32)

    # 1. Source -> Ego
    R_src = quaternion_to_rotation_matrix(rot_src)
    T_src = np.array(trans_src, dtype=np.float32)
    pts_ego = (R_src @ pts.T).T + T_src

    # 2. Ego -> Destination
    R_dst = quaternion_to_rotation_matrix(rot_dst)
    T_dst = np.array(trans_dst, dtype=np.float32)
    pts_dst = (R_dst.T @ (pts_ego - T_dst).T).T

    return pts_dst


def project_points_to_image(
    points_cam: np.ndarray,
    camera_intrinsic: np.ndarray,
    image_shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects 3D points in camera coordinates to 2D image pixels.
    [u, v, 1]^T = (1/z) * K * [x, y, z]^T

    Args:
        points_cam: (N, 3) points in camera frame (x: right, y: down, z: forward)
        camera_intrinsic: (3, 3) intrinsic calibration matrix K
        image_shape: (height, width)
    Returns:
        coords_2d: (M, 2) pixel coordinates (u, v) for points in front of camera
        valid_mask: (N,) boolean mask of points that project within image bounds and z > 0.5m
    """
    if len(points_cam) == 0:
        return np.empty((0, 2), dtype=np.float32), np.zeros(0, dtype=bool)

    z = points_cam[:, 2]
    valid_depth = z > 0.5

    K = np.array(camera_intrinsic, dtype=np.float32)
    proj = (K @ points_cam.T).T

    u = proj[:, 0] / np.maximum(proj[:, 2], 1e-5)
    v = proj[:, 1] / np.maximum(proj[:, 2], 1e-5)

    h, w = image_shape
    in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    valid_mask = valid_depth & in_bounds

    coords_2d = np.stack([u[valid_mask], v[valid_mask]], axis=-1)
    return coords_2d, valid_mask


def filter_points_in_2d_box(
    points_cam: np.ndarray,
    box_2d: Tuple[float, float, float, float],
    camera_intrinsic: np.ndarray,
    expand_ratio: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identifies 3D points in camera frame that project inside a given 2D bounding box.
    
    Args:
        points_cam: (N, 3) points in camera coordinate frame
        box_2d: (x1, y1, x2, y2) pixel bounding box
        camera_intrinsic: (3, 3) matrix
        expand_ratio: fraction by which to slightly expand the 2D bounding box
    Returns:
        points_inside: (M, 3) subset of points inside the frustum
        indices: indices of valid points in original array
    """
    if len(points_cam) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=int)

    x1, y1, x2, y2 = box_2d
    bw = x2 - x1
    bh = y2 - y1
    x1_exp = x1 - expand_ratio * bw
    x2_exp = x2 + expand_ratio * bw
    y1_exp = y1 - expand_ratio * bh
    y2_exp = y2 + expand_ratio * bh

    z = points_cam[:, 2]
    valid_z = z > 0.5

    K = np.array(camera_intrinsic, dtype=np.float32)
    proj = (K @ points_cam.T).T
    u = proj[:, 0] / np.maximum(proj[:, 2], 1e-5)
    v = proj[:, 1] / np.maximum(proj[:, 2], 1e-5)

    in_box = valid_z & (u >= x1_exp) & (u <= x2_exp) & (v >= y1_exp) & (v <= y2_exp)
    indices = np.where(in_box)[0]
    return points_cam[indices], indices
