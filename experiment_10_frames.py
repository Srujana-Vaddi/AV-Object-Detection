import sys
import yaml
import csv
import time

sys.path.append("src")

from data_loader import NuScenesMiniLoader
from chameleon import calculate_sensor_entropies, ChameleonMoERouter
from chameleon.shapley_weighting import detect_environmental_context
from yolo_ensemble import YOLOEnsembleDetector
from multimodal_fusion import MultimodalFusionModule


# ============================================================
# 1. LOAD CONFIGURATION
# ============================================================

with open("config/pipeline_config.yaml", "r") as f:
    cfg = yaml.safe_load(f)


# ============================================================
# 2. LOAD nuScenes MINI DATASET
# ============================================================

loader = NuScenesMiniLoader("data/nuscenes")

scenes = loader.get_scenes()

print("=" * 80)
print("10-FRAME MULTIMODAL OBJECT DETECTION EXPERIMENT")
print("=" * 80)

print(f"Total scenes available: {len(scenes)}")


# ============================================================
# 3. INITIALIZE MODELS ONCE
# ============================================================

print("\nInitializing Chameleon Router...")
router = ChameleonMoERouter(cfg)

print("Initializing YOLO Ensemble...")
detector = YOLOEnsembleDetector(cfg)

print("Initializing Multimodal Fusion...")
fusion = MultimodalFusionModule(cfg)


# ============================================================
# 4. COLLECT FIRST 10 SYNCHRONIZED FRAMES
# ============================================================

frames = []

for scene in scenes:
    token = scene["first_sample_token"]

    frame = loader.get_frame(token)

    if frame is not None:
        frames.append(frame)

    if len(frames) >= 10:
        break


print(f"\nFrames selected for experiment: {len(frames)}")


# ============================================================
# 5. RUN COMPLETE PIPELINE
# ============================================================

experiment_results = []


for i, frame in enumerate(frames, start=1):

    print("\n" + "=" * 80)
    print(f"FRAME {i} / {len(frames)}")
    print("=" * 80)

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # Chameleon: Entropy
    # --------------------------------------------------------

    unc = calculate_sensor_entropies(
        frame.camera_image,
        frame.lidar_points,
        frame.radar_points
    )

    # --------------------------------------------------------
    # Chameleon: Environmental Context
    # --------------------------------------------------------

    env = detect_environmental_context(
        frame.scene_description,
        float(frame.camera_image.mean())
    )

    # --------------------------------------------------------
    # Chameleon: MoE Routing
    # --------------------------------------------------------

    decision = router.route(unc, env)

    print(f"Environment : {env}")
    print(f"Selected sensors : {decision.active_sensors}")

    # --------------------------------------------------------
    # YOLO Ensemble
    # --------------------------------------------------------

    detections_2d, _ = detector.detect(frame.camera_image)

    print(f"2D ensemble detections : {len(detections_2d)}")


    # --------------------------------------------------------
    # Multimodal Fusion
    # --------------------------------------------------------

    results = fusion.fuse(
        detections_2d,
        decision,
        frame
    )

    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    print(f"Final 3D objects : {len(results)}")
    print(f"Frame latency    : {latency_ms:.2f} ms")


    # --------------------------------------------------------
    # Display detected objects
    # --------------------------------------------------------

    for obj in results[:5]:

        print(
            f"  {obj.class_name:10s} "
            f"conf={obj.confidence:.2f} "
            f"velocity={obj.velocity}"
        )


    # --------------------------------------------------------
    # Store experiment result
    # --------------------------------------------------------

    experiment_results.append({
        "frame": i,
        "environment": env,
        "active_sensors": ",".join(decision.active_sensors),
        "objects_3d": len(results),
        "latency_ms": round(latency_ms, 2)
    })


# ============================================================
# 6. SAVE RESULTS
# ============================================================

output_file = "results_10_frames.csv"

with open(output_file, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "frame",
            "environment",
            "active_sensors",
            "objects_3d",
            "latency_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(experiment_results)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

total_objects = sum(
    r["objects_3d"]
    for r in experiment_results
)

average_objects = (
    total_objects / len(experiment_results)
    if experiment_results
    else 0
)

average_latency = (
    sum(r["latency_ms"] for r in experiment_results)
    / len(experiment_results)
    if experiment_results
    else 0
)


print("\n" + "=" * 80)
print("10-FRAME EXPERIMENT COMPLETE")
print("=" * 80)

print(f"Frames processed       : {len(experiment_results)}")
print(f"Total 3D objects       : {total_objects}")
print(f"Average objects/frame  : {average_objects:.2f}")
print(f"Average latency/frame  : {average_latency:.2f} ms")

print(f"\nResults saved to: {output_file}")

print("=" * 80)