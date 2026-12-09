import sys
import yaml
import cv2

sys.path.append("src")

from data_loader import NuScenesMiniLoader
from chameleon import calculate_sensor_entropies, ChameleonMoERouter
from chameleon.shapley_weighting import detect_environmental_context
from yolo_ensemble import YOLOEnsembleDetector
from multimodal_fusion import MultimodalFusionModule


# --------------------------------------------------
# 1. Load configuration and dataset
# --------------------------------------------------

cfg = yaml.safe_load(
    open("config/pipeline_config.yaml")
)

loader = NuScenesMiniLoader("data/nuscenes")

scenes = loader.get_scenes()

frame = loader.get_frame(
    scenes[0]["first_sample_token"]
)

image = frame.camera_image.copy()


# --------------------------------------------------
# 2. Chameleon adaptive routing
# --------------------------------------------------

uncertainty = calculate_sensor_entropies(
    frame.camera_image,
    frame.lidar_points,
    frame.radar_points
)

environment = detect_environmental_context(
    frame.scene_description,
    float(frame.camera_image.mean())
)

router = ChameleonMoERouter(cfg)

routing_decision = router.route(
    uncertainty,
    environment
)


# --------------------------------------------------
# 3. YOLOv9 + YOLOv10 + YOLO11 ensemble
# --------------------------------------------------

print("Running YOLO ensemble...")

detector = YOLOEnsembleDetector(cfg)

detections_2d, raw_detections = detector.detect(
    frame.camera_image
)


# --------------------------------------------------
# 4. Multimodal fusion
# --------------------------------------------------

print("Running multimodal fusion...")

fusion = MultimodalFusionModule(cfg)

results = fusion.fuse(
    detections_2d,
    routing_decision,
    frame
)


# --------------------------------------------------
# 5. Draw 2D detection boxes
# --------------------------------------------------

for det in detections_2d:

    x1, y1, x2, y2 = map(
        int,
        det.box_2d
    )

    label = (
        f"{det.class_name} "
        f"{det.confidence:.2f}"
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )


# --------------------------------------------------
# 6. Add pipeline information
# --------------------------------------------------

info = [
    f"Environment: {environment}",
    f"Active sensors: {', '.join(routing_decision.active_sensors)}",
    f"2D detections: {len(detections_2d)}",
    f"3D objects: {len(results)}"
]

y = 30

for text in info:

    cv2.putText(
        image,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    y += 30


# --------------------------------------------------
# 7. Save visualization
# --------------------------------------------------

output_path = "visualization_frame_01.jpg"

cv2.imwrite(
    output_path,
    image
)

print()
print("========================================")
print("VISUALIZATION COMPLETE")
print("========================================")
print(f"Environment      : {environment}")
print(f"Active sensors   : {routing_decision.active_sensors}")
print(f"2D detections    : {len(detections_2d)}")
print(f"3D fused objects : {len(results)}")
print(f"Saved image      : {output_path}")
print("========================================")