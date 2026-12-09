import sys
import yaml
import cv2

sys.path.append('src')
from yolo_ensemble import YOLOEnsembleDetector

cfg = yaml.safe_load(open('config/pipeline_config.yaml'))
detector = YOLOEnsembleDetector(cfg)

# Test on a real nuScenes CAM_FRONT image
img_path = 'data/nuscenes/samples/CAM_FRONT/n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402927612460.jpg'
img = cv2.imread(img_path)
print(f"Loaded image {img_path}, shape: {img.shape}")

fused, raw = detector.detect(img)
print(f"\nDetection Summary:")
for k, v in raw.items():
    print(f"  {k}: {len(v)} detections")
print(f"  Ensembled (WBF): {len(fused)} detections")

print("\nTop 5 Ensembled Detections:")
for d in fused[:5]:
    print(f"  {d.class_name} ({d.confidence:.2f}): Box={[round(x, 1) for x in d.box_2d]}, Votes={d.model_votes}, Models={d.contributing_models}")
