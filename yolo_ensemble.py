"""
Multi-YOLO Object Detection Ensemble (YOLOv9 + YOLOv10 + YOLO11)
Implements unified object detection and Weighted Boxes Fusion (WBF)
corresponding to the Slide 43 Methodology.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
from ultralytics import YOLO


COCO_CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign"
}


@dataclass
class SingleModelDetection:
    """Detection from an individual YOLO model."""
    box_2d: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str
    model_name: str


@dataclass
class EnsembledDetection:
    """Ensembled detection after Weighted Boxes Fusion across YOLOv9, YOLOv10, and YOLO11."""
    box_2d: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    confidence: float                          # Ensembled confidence score [0, 1]
    class_id: int
    class_name: str
    model_votes: int                           # Number of distinct models agreeing (1, 2, or 3)
    contributing_models: List[str]             # e.g. ["yolov9", "yolov10", "yolo11"]
    model_confidences: Dict[str, float]        # Confidences from each contributing model


def calculate_iou_2d(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    """Calculates Intersection over Union (IoU) between two 2D bounding boxes."""
    x1_a, y1_a, x2_a, y2_a = box1
    x1_b, y1_b, x2_b, y2_b = box2

    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, x2_a - x1_a) * max(0.0, y2_a - y1_a)
    area_b = max(0.0, x2_b - x1_b) * max(0.0, y2_b - y1_b)
    union_area = area_a + area_b - inter_area

    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area


def weighted_boxes_fusion(
    detections: List[SingleModelDetection],
    iou_thresh: float = 0.50,
    total_models: int = 3,
    consensus_boost: float = 0.15
) -> List[EnsembledDetection]:
    """
    Fuses multi-model candidate bounding boxes using Weighted Boxes Fusion.
    
    Formula for box coordinates:
      B_fused = sum(c_i * B_i) / sum(c_i)
    
    Formula for consensus score:
      C_fused = min(1.0, (sum(c_i) / total_models) * (1.0 + consensus_boost * (votes - 1)))
    """
    if not detections:
        return []

    # Group detections by class_id
    by_class: Dict[int, List[SingleModelDetection]] = {}
    for d in detections:
        by_class.setdefault(d.class_id, []).append(d)

    fused_results: List[EnsembledDetection] = []

    for cls_id, class_dets in by_class.items():
        # Sort descending by confidence
        sorted_dets = sorted(class_dets, key=lambda x: x.confidence, reverse=True)
        used = [False] * len(sorted_dets)

        for i, lead_det in enumerate(sorted_dets):
            if used[i]:
                continue

            cluster: List[SingleModelDetection] = [lead_det]
            used[i] = True

            for j in range(i + 1, len(sorted_dets)):
                if used[j]:
                    continue
                other_det = sorted_dets[j]
                iou = calculate_iou_2d(lead_det.box_2d, other_det.box_2d)
                if iou >= iou_thresh:
                    cluster.append(other_det)
                    used[j] = True

            # Fuse cluster
            sum_conf = sum(d.confidence for d in cluster)
            weights = [d.confidence / sum_conf for d in cluster]

            fused_x1 = sum(w * d.box_2d[0] for w, d in zip(weights, cluster))
            fused_y1 = sum(w * d.box_2d[1] for w, d in zip(weights, cluster))
            fused_x2 = sum(w * d.box_2d[2] for w, d in zip(weights, cluster))
            fused_y2 = sum(w * d.box_2d[3] for w, d in zip(weights, cluster))

            unique_models = {d.model_name for d in cluster}
            votes = len(unique_models)
            model_conf_map = {d.model_name: d.confidence for d in cluster}

            # Multi-model consensus score
            avg_conf = sum_conf / float(total_models)
            boosted_conf = float(np.clip(avg_conf * (1.0 + consensus_boost * (votes - 1)), 0.05, 1.0))

            cls_name = COCO_CLASS_NAMES.get(cls_id, lead_det.class_name)

            fused_results.append(
                EnsembledDetection(
                    box_2d=(float(fused_x1), float(fused_y1), float(fused_x2), float(fused_y2)),
                    confidence=boosted_conf,
                    class_id=cls_id,
                    class_name=cls_name,
                    model_votes=votes,
                    contributing_models=sorted(list(unique_models)),
                    model_confidences=model_conf_map
                )
            )

    # Sort final fused detections by confidence descending
    fused_results.sort(key=lambda x: x.confidence, reverse=True)
    return fused_results


class YOLOEnsembleDetector:
    """
    Multi-model detector orchestrating YOLOv9, YOLOv10, and YOLO11.
    Performs inference and combines predictions with Weighted Boxes Fusion.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        yolo_cfg = self.config.get("yolo", {})
        
        models_cfg = yolo_cfg.get("models", {})
        self.v9_path = models_cfg.get("yolov9", "yolov9c.pt")
        self.v10_path = models_cfg.get("yolov10", "yolov10s.pt")
        self.v11_path = models_cfg.get("yolo11", "yolo11s.pt")

        self.conf_threshold = float(yolo_cfg.get("confidence_threshold", 0.25))
        self.iou_threshold = float(yolo_cfg.get("iou_threshold", 0.45))
        self.target_classes = yolo_cfg.get("target_classes", list(COCO_CLASS_NAMES.keys()))

        print("Initializing YOLO Ensemble Detector...")
        print(f"  Loading YOLOv9 ({self.v9_path})...")
        self.model_v9 = YOLO(self.v9_path)
        print(f"  Loading YOLOv10 ({self.v10_path})...")
        self.model_v10 = YOLO(self.v10_path)
        print(f"  Loading YOLO11 ({self.v11_path})...")
        self.model_v11 = YOLO(self.v11_path)
        print("YOLO Ensemble Detector ready.")

    def _predict_single_model(
        self,
        model: YOLO,
        model_name: str,
        image_bgr: np.ndarray
    ) -> List[SingleModelDetection]:
        """Runs prediction for a single model and filters for target classes."""
        results = model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            verbose=False
        )
        detections: List[SingleModelDetection] = []
        if not results:
            return detections

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return detections

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cid in zip(boxes_xyxy, confs, cls_ids):
            cname = COCO_CLASS_NAMES.get(cid, str(cid))
            detections.append(
                SingleModelDetection(
                    box_2d=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(conf),
                    class_id=int(cid),
                    class_name=cname,
                    model_name=model_name
                )
            )
        return detections

    def detect(
        self,
        image_bgr: np.ndarray,
        active_models: Optional[List[str]] = None
    ) -> Tuple[List[EnsembledDetection], Dict[str, List[SingleModelDetection]]]:
        """
        Executes multi-model inference and fuses results with WBF.
        
        Args:
            image_bgr: (H, W, 3) BGR input image
            active_models: optional subset of models to run (defaults to all three)
        Returns:
            fused_detections: list of EnsembledDetection
            raw_model_detections: dict of model_name -> list of SingleModelDetection
        """
        if active_models is None:
            active_models = ["yolov9", "yolov10", "yolo11"]

        raw_detections: Dict[str, List[SingleModelDetection]] = {}
        all_candidate_dets: List[SingleModelDetection] = []

        if "yolov9" in active_models:
            dets_v9 = self._predict_single_model(self.model_v9, "yolov9", image_bgr)
            raw_detections["yolov9"] = dets_v9
            all_candidate_dets.extend(dets_v9)

        if "yolov10" in active_models:
            dets_v10 = self._predict_single_model(self.model_v10, "yolov10", image_bgr)
            raw_detections["yolov10"] = dets_v10
            all_candidate_dets.extend(dets_v10)

        if "yolo11" in active_models:
            dets_v11 = self._predict_single_model(self.model_v11, "yolo11", image_bgr)
            raw_detections["yolo11"] = dets_v11
            all_candidate_dets.extend(dets_v11)

        fused = weighted_boxes_fusion(
            all_candidate_dets,
            iou_thresh=self.iou_threshold,
            total_models=len(active_models),
            consensus_boost=0.15
        )

        return fused, raw_detections
