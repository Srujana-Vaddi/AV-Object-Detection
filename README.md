# Intelligent Object Detection in Autonomous Vehicles: Recent Advances and Future Directions

A multimodal 3D object perception pipeline for autonomous vehicles combining an **Adaptive Chameleon Multisensor Decoupling & Mixture-of-Experts (MoE) Router**, a **Multi-YOLO 2D Detection Ensemble (YOLOv9c + YOLOv10s + YOLO11s)** with **Weighted Boxes Fusion (WBF)**, and **Camera–LiDAR–Radar Spatial-Kinematic 3D Fusion** evaluated on the **nuScenes `v1.0-mini`** dataset.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture & Workflow](#system-architecture--workflow)
- [Methodology](#methodology)
  - [1. Synchronized Multi-Sensor Input & Calibration (`nuScenes v1.0-mini`)](#1-synchronized-multi-sensor-input--calibration-nuscenes-v10-mini)
  - [2. Chameleon Adaptive Multisensor Decoupling](#2-chameleon-adaptive-multisensor-decoupling)
  - [3. Multi-YOLO 2D Detection Ensemble & Weighted Boxes Fusion](#3-multi-yolo-2d-detection-ensemble--weighted-boxes-fusion)
  - [4. Multimodal Spatial-Kinematic 3D Fusion](#4-multimodal-spatial-kinematic-3d-fusion)
- [Technologies & Dependencies](#technologies--dependencies)
- [Project Folder Structure](#project-folder-structure)
- [Dataset Setup (`nuScenes v1.0-mini`)](#dataset-setup-nuscenes-v10-mini)
- [Installation](#installation)
- [Step-by-Step Execution](#step-by-step-execution)
- [Experimental Results & Observations](#experimental-results--observations)
- [Visualizations](#visualizations)
- [Limitations & Future Enhancements](#limitations--future-enhancements)
- [Acknowledgements & References](#acknowledgements--references)

---

## Overview

Autonomous vehicle perception degrades under challenging environmental conditions such as low-light night driving and rain/wet roads when relying on a single sensor modality or fixed static fusion weights. This project implements a 7-stage multimodal perception pipeline (`av_detection_project`) that:

1. Synchronizes front-view RGB imagery (`CAM_FRONT`), 32-beam 3D LiDAR scans (`LIDAR_TOP`), and 77 GHz mmWave Radar detections (`RADAR_FRONT`) directly from raw `nuScenes v1.0-mini` files without requiring `nuscenes-devkit`.
2. Dynamically assesses frame-level sensor reliability via **Shannon entropy** and **cooperative Shapley values**, then routes active sensor modalities (`CAM_ONLY`, `CAM_LIDAR`, `CAM_RADAR`, or `CAM_LIDAR_RADAR`) using a **Mixture-of-Experts (MoE)** softmax gate (**Chameleon module**).
3. Performs 2D visual object detection across an ensemble of three modern detectors—**YOLOv9c**, **YOLOv10s**, and **YOLO11s**—and reconciles candidate bounding boxes via **Weighted Boxes Fusion (WBF)** with multi-model consensus boosting.
4. Lifts 2D detections into calibrated 3D oriented bounding boxes `(x, y, z, l, w, h, θ)` and horizontal velocity vectors `(vx, vy)` in the canonical Ego-vehicle coordinate frame using frustum-constrained LiDAR clustering (with monocular pinhole prior fallback) and Radar Doppler velocity association.

---

## System Architecture & Workflow

![System Architecture](final_documentation/figures/system_architecture.png)

### End-to-End Pipeline Flow

```text
nuScenes v1.0-mini (CAM_FRONT + LIDAR_TOP + RADAR_FRONT + Calibrations)
   │
   ▼
[Stage 1 & 2] NuScenesMiniLoader + geometry_utils
   │  Synchronized MultiSensorFrame (RGB image, LiDAR [x,y,z,I], Radar [x,y,z,vx,vy])
   ▼
[Stage 3 & 4] Chameleon Adaptive Multisensor Decoupling
   ├─ Step A: Entropy & Reliability Estimation (Camera luminance, LiDAR depth, Radar speed)
   ├─ Step B: Environmental Context ('day' / 'night' / 'rain') + Shapley Value Weighting
   └─ Step C: MoE Softmax Router -> Active Sensors & Modulated Weights
   │
   ├─────────────────────────────────────────────┐
   ▼                                             │
[Stage 5 & 6] Multi-YOLO Ensemble + WBF          │
   ├─ YOLOv9c  (yolov9c.pt)                      │
   ├─ YOLOv10s (yolov10s.pt)                     │
   ├─ YOLO11s  (yolo11s.pt)                      │
   └─ Weighted Boxes Fusion (IoU & Consensus)    │
   │                                             │
   ▼                                             ▼
[Stage 7] MultimodalFusionModule ◄───────────────┘
   ├─ LiDAR -> Camera Frustum Filtering + 8th-Percentile Foreground Depth Clustering
   ├─ Monocular Pinhole Geometric Fallback (when LiDAR < 3 pts or inactive)
   ├─ Radar -> Ego Transform + 3.5 m Horizontal Doppler Velocity Association
   ├─ Heading θ Estimation (Doppler velocity -> 2D LiDAR PCA -> radial ray)
   └─ Chameleon-Weighted Multimodal Confidence -> FusedObject3D list
```

---

## Methodology

### 1. Synchronized Multi-Sensor Input & Calibration (`nuScenes v1.0-mini`)

Implemented in [`src/data_loader.py`](src/data_loader.py) and [`src/geometry_utils.py`](src/geometry_utils.py):

- **Direct JSON & Binary Parsing:** `NuScenesMiniLoader` parses `scene.json`, `sample.json`, `sample_data.json`, `sample_annotation.json`, `calibrated_sensor.json`, and `sensor.json` from `data/nuscenes/v1.0-mini/`.
- **Synchronized Keyframes (`MultiSensorFrame`):**
  - **`CAM_FRONT`:** BGR image loaded via OpenCV along with the $3 \times 3$ `camera_intrinsic` matrix $K$ and sensor extrinsics (`translation`, quaternion `rotation`).
  - **`LIDAR_TOP`:** Binary `.pcd.bin` scan reshaped to `(-1, 5)` and sliced to `(N, 4)` `[x, y, z, intensity]` in the LiDAR frame.
  - **`RADAR_FRONT`:** Binary `.pcd` file parsed dynamically past the `DATA binary` header to extract `(M, 5)` `[x, y, z, vx_comp, vy_comp]` (ego-motion-compensated radial velocity components).
  - **Ground-Truth Annotations:** `sample_annotation` records are loaded into `MultiSensorFrame.ground_truth_boxes` for frame metadata inspection.
- **Coordinate Transformations (`geometry_utils.py`):** Converts 3D points between sensor frames, the Ego-vehicle frame, and the Camera frame using quaternion-derived $3 \times 3$ rotation matrices ($P_{\text{ego}} = R_{\text{src}} P_{\text{src}} + T_{\text{src}}$, $P_{\text{dst}} = R_{\text{dst}}^T (P_{\text{ego}} - T_{\text{dst}})$) and projects 3D camera points onto the 2D image plane via pinhole projection.

### 2. Chameleon Adaptive Multisensor Decoupling

Implemented in [`src/chameleon/`](src/chameleon/):

- **Step A — Entropy-Based Perception Uncertainty (`entropy_uncertainty.py`):**
  - **Camera:** Computes 256-bin grayscale Shannon entropy normalized by $\log_2(256) = 8.0$, luminance standard deviation (`cam_contrast`), and exposure penalties for extreme darkness (`mean < 30`) or blowout (`mean > 230`) to yield `cam_reliability` and `cam_uncertainty = 1 - cam_reliability`.
  - **LiDAR:** Computes 50-bin radial depth entropy over $1.0\text{–}80.0\text{ m}$ normalized by $\log_2(50)$ and combines it equally with a point-density factor $\text{clip}(N / 15000, 0.1, 1.0)$.
  - **Radar:** Computes 20-bin compensated speed entropy over $0.0\text{–}30.0\text{ m/s}$ normalized by $\log_2(20)$ and combines it with a density factor $\text{clip}(M / 40, 0.2, 1.0)$ (`0.4 * entropy + 0.6 * density`).
- **Step B — Environmental Context & Shapley Weighting (`shapley_weighting.py`):**
  - `detect_environmental_context` classifies each frame into `rain` (`"rain"` or `"wet"` in `scene_description`), `night` (`"night"` in `scene_description` or mean pixel intensity $< 40.0$), or `day`.
  - `compute_environmental_shapley_weights` modulates environmental base utility priors (`day`: `{cam: 0.50, lidar: 0.35, radar: 0.15}`; `night`: `{cam: 0.20, lidar: 0.55, radar: 0.25}`; `rain`: `{cam: 0.25, lidar: 0.35, radar: 0.40}`) by current-frame sensor reliabilities, evaluates coalition utility $v(S)$ including cross-modal synergy terms (`0.10 * min(u_cam, u_lidar)` and `0.08 * min(u_lidar, u_radar)`), and computes exact normalized Shapley values $\phi_i$ across all subsets $S \subseteq N \setminus \{i\}$.
- **Step C — Mixture-of-Experts (MoE) Router (`moe_router.py`):**
  - `ChameleonMoERouter` evaluates utility scores for four candidate experts—`CAM_ONLY`, `CAM_LIDAR`, `CAM_RADAR`, and `CAM_LIDAR_RADAR`—applies temperature-scaled softmax gating (`temperature: 1.0` in `config/pipeline_config.yaml`), selects the highest-probability expert, and outputs normalized active sensor weights and a diagnostic rationale.

### 3. Multi-YOLO 2D Detection Ensemble & Weighted Boxes Fusion

Implemented in [`src/yolo_ensemble.py`](src/yolo_ensemble.py) and configured in [`config/pipeline_config.yaml`](config/pipeline_config.yaml):

- **Detectors:** Runs Ultralytics `YOLO` inference across three models:
  - **YOLOv9c** (`yolov9c.pt`)
  - **YOLOv10s** (`yolov10s.pt`)
  - **YOLO11s** (`yolo11s.pt`)
- **Inference Settings:** `confidence_threshold: 0.25`, `iou_threshold: 0.45`, filtered to 8 COCO autonomous-driving target classes: `person` (0), `bicycle` (1), `car` (2), `motorcycle` (3), `bus` (5), `truck` (7), `traffic light` (9), and `stop sign` (11).
- **Weighted Boxes Fusion (WBF):** Groups class-matched candidate boxes greedily by IoU threshold (`0.45` from config) and fuses coordinates and confidence via:
  - $B_{\text{fused}} = \frac{\sum c_i B_i}{\sum c_i}$
  - $C_{\text{fused}} = \text{clip}\!\left(\frac{\sum c_i}{M_{\text{active}}} \cdot (1 + 0.15 \cdot (\text{votes} - 1)),\, 0.05,\, 1.0\right)$

### 4. Multimodal Spatial-Kinematic 3D Fusion

Implemented in [`src/multimodal_fusion.py`](src/multimodal_fusion.py):

- **LiDAR Spatial Depth & Dimensions:** When `lidar` is active, LiDAR points are transformed to the camera frame and filtered inside each 2D box frustum (`frustum_expand_ratio: 0.15`). Foreground clustering selects points within $[z_{\min} - 0.5,\; z_{\min} + \max(3.0, \text{prior\_l} + 1.0)]$ where $z_{\min}$ is the 8th percentile depth. If at least `min_lidar_points_per_box: 3` points remain, median $(x, y, z)$ sets the 3D center (`depth_source: "lidar_spatial"`); with $\ge 15$ points, $(l, w, h)$ are refined from point spread bounded to $[0.7\times, 1.4\times]$ of `NUSCENES_CLASS_PRIORS`. Otherwise, depth falls back to monocular pinhole projection $z_{\text{cam}} = (f_y \cdot h_{\text{prior}}) / h_{\text{px}}$ (`depth_source: "camera_prior"`).
- **Radar Doppler Velocity:** When `radar` is active, Radar points and compensated velocities `(vx_comp, vy_comp)` are rotated into the Ego frame. Points within `radar_association_radius_m: 3.5` m of the object's Ego `(x, y)` center provide median `(vx, vy)` (`velocity_source: "radar_doppler"`; otherwise `(0.0, 0.0)` marked `"unobserved"`).
- **Orientation (Yaw $\theta$) Estimation:** Uses velocity heading $\operatorname{atan2}(v_y, v_x)$ when speed $> 0.5\text{ m/s}$, horizontal 2D PCA when $\ge 10$ LiDAR points are present, or the radial line-of-sight angle as fallback.
- **Confidence Modulation:** Modulates visual, LiDAR ($N / 15.0$ capped at `1.0`), and Radar scores by Chameleon's routed `sensor_weights` (applying a `0.85` penalty factor for `camera_prior` detections).

---

## Technologies & Dependencies

Defined in [`requirements.txt`](requirements.txt) (plus `pandas` used by [`analyze_results.py`](analyze_results.py)):

| Package | Version Constraint | Role in Project |
| :--- | :--- | :--- |
| `ultralytics` | `>=8.3.0` | YOLOv9c, YOLOv10s, and YOLO11s model loading and 2D inference |
| `torch` | `>=2.0.0` | Deep learning backend for Ultralytics YOLO models |
| `torchvision` | `>=0.15.0` | Vision utilities required by PyTorch / Ultralytics |
| `opencv-python` | `>=4.8.0` | Image loading, grayscale entropy conversion, and bounding-box visualization |
| `numpy` | `>=1.23.0` | Point cloud transformations, histograms, PCA, and fusion math |
| `pyyaml` | `>=6.0` | Loading `config/pipeline_config.yaml` |
| `matplotlib` | `>=3.7.0` | Plotting experiment charts (`analyze_results.py`) |
| `scipy` | `>=1.10.0` | Listed in `requirements.txt` for scientific computation support |
| `pandas` | *(used in `analyze_results.py`)* | Reading `results_10_frames.csv` and computing environment summaries |

---

## Project Folder Structure

```text
av_detection_project/
├── config/
│   └── pipeline_config.yaml          # Sensor channels, Chameleon priors/MoE, YOLO & fusion params
├── data/
│   └── nuscenes/                     # Extracted nuScenes v1.0-mini dataset
│       ├── maps/
│       ├── samples/                  # Keyframe sensor files (CAM_FRONT, LIDAR_TOP, RADAR_FRONT, etc.)
│       ├── sweeps/
│       ├── v1.0-mini/                # Metadata JSON tables (scene.json, sample.json, etc.)
│       └── LICENSE
├── final_documentation/
│   └── figures/                      # Architecture diagram and survey/result figures
│       ├── environment_objects.png
│       ├── latency_per_frame.png
│       ├── literature_survey_distribution.png
│       ├── objects_per_frame.png
│       ├── system_architecture.png
│       └── visualization_frame_01.jpg
├── src/
│   ├── chameleon/
│   │   ├── __init__.py
│   │   ├── entropy_uncertainty.py    # Chameleon Step A: Shannon entropy & reliability
│   │   ├── shapley_weighting.py      # Chameleon Step B: Environmental context & Shapley values
│   │   └── moe_router.py             # Chameleon Step C: Softmax MoE sensor gating
│   ├── data_loader.py                # NuScenesMiniLoader & MultiSensorFrame dataclass
│   ├── geometry_utils.py             # Quaternion transforms, 3D->2D projection, frustum filtering
│   ├── yolo_ensemble.py              # YOLOEnsembleDetector (v9c + v10s + 11s) & WBF
│   └── multimodal_fusion.py          # MultimodalFusionModule & FusedObject3D output
├── verify_multimodal_fusion.py       # End-to-end 7-stage verification across all 4 MoE scenarios
├── experiment_10_frames.py           # Runs pipeline on 1st keyframe of all 10 scenes -> CSV
├── analyze_results.py                # Computes summary metrics & generates PNG plots from CSV
├── visualize_detection.py            # Renders 2D detections + Chameleon overlay on frame 1
├── scratch_test_ensemble.py          # Quick standalone YOLO ensemble test on a single CAM_FRONT image
├── results_10_frames.csv             # Recorded 10-frame experimental results
├── objects_per_frame.png             # Generated chart: fused 3D objects per frame
├── latency_per_frame.png             # Generated chart: pipeline latency per frame
├── environment_objects.png           # Generated chart: average 3D objects by environment
├── visualization_frame_01.jpg        # Output from visualize_detection.py (Frame 1)
├── visualization_day.jpg             # Day scene visualization (scene-0061)
├── visualization_night.jpg           # Night scene visualization (scene-1077)
├── visualization_rain.jpg            # Rain scene visualization (scene-1094)
├── yolov9c.pt                        # YOLOv9c weights
├── yolov10s.pt                       # YOLOv10s weights
├── yolo11s.pt                        # YOLO11s weights
├── yolo11n.pt                        # Additional YOLO11n weights present in workspace
└── requirements.txt                  # Python dependencies
```

---

## Dataset Setup (`nuScenes v1.0-mini`)

1. Download the **nuScenes `v1.0-mini`** archive (`v1.0-mini.tgz`) from the official [nuScenes Download Portal](https://www.nuscenes.org/download) (requires free registration and license acceptance).
2. Extract `v1.0-mini.tgz` into `data/nuscenes/` inside `av_detection_project/` so that the directory matches:
   ```text
   av_detection_project/
   └── data/
       └── nuscenes/
           ├── maps/
           ├── samples/
           │   ├── CAM_FRONT/
           │   ├── LIDAR_TOP/
           │   └── RADAR_FRONT/
           ├── sweeps/
           └── v1.0-mini/
               ├── calibrated_sensor.json
               ├── sample.json
               ├── sample_annotation.json
               ├── sample_data.json
               ├── scene.json
               └── sensor.json
   ```
   > **Note:** `NuScenesMiniLoader` reads the JSON tables and binary sensor files directly, so `nuscenes-devkit` is not required. The `v1.0-mini` split contains **10 scenes** and **404 synchronized keyframe samples**.

---

## Installation

1. Navigate to the project root directory:
   ```bash
   cd av_detection_project
   ```
2. Create and activate a Python virtual environment (Python 3.10+ recommended; verified with Python 3.13 bytecode in `__pycache__`):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pandas
   ```
   *(Note: `pandas` is imported by `analyze_results.py` and should be installed alongside `requirements.txt`.)*
4. Ensure model weights (`yolov9c.pt`, `yolov10s.pt`, `yolo11s.pt`) are present in `av_detection_project/` (or let Ultralytics auto-download them on first run if online).

---

## Step-by-Step Execution

Run all scripts from inside `av_detection_project/` so relative paths (`config/pipeline_config.yaml`, `data/nuscenes`, `src`) resolve properly:

1. **Test the Multi-YOLO 2D Ensemble (Quick Check):**
   ```bash
   python scratch_test_ensemble.py
   ```
   Runs `YOLOv9c + YOLOv10s + YOLO11s` + WBF on a single sample `CAM_FRONT` image and prints per-model and fused detection counts.

2. **Verify the Complete 7-Stage Pipeline & All 4 Chameleon Routing Scenarios:**
   ```bash
   python verify_multimodal_fusion.py
   ```
   Loads the first sample frame, executes Chameleon Steps A–C, runs the YOLO ensemble, fuses 3D boxes, prints `(x, y, z, l, w, h, θ)` and `(vx, vy)`, and tests `CAM_LIDAR_RADAR`, `CAM_LIDAR`, `CAM_RADAR`, and `CAM_ONLY` modes.

3. **Run the 10-Frame Multi-Scene Experiment:**
   ```bash
   python experiment_10_frames.py
   ```
   Processes the first keyframe (`first_sample_token`) from each of the 10 scenes in `nuScenes v1.0-mini` and writes per-frame results to `results_10_frames.csv`.

4. **Analyze Results & Generate Summary Charts:**
   ```bash
   python analyze_results.py
   ```
   Reads `results_10_frames.csv`, prints overall, steady-state (excluding Frame 1 warm-up), and per-environment statistics, and saves `objects_per_frame.png`, `latency_per_frame.png`, and `environment_objects.png`.

5. **Generate Annotated Detection Visualization:**
   ```bash
   python visualize_detection.py
   ```
   Runs the full pipeline on Scene 1's first frame and saves `visualization_frame_01.jpg` with 2D boxes and Chameleon routing metadata overlaid.

---

## Experimental Results & Observations

The results below are directly recorded from [`results_10_frames.csv`](results_10_frames.csv) generated by [`experiment_10_frames.py`](experiment_10_frames.py) across the first keyframe of each of the 10 `nuScenes v1.0-mini` scenes.

### Per-Frame Results (`results_10_frames.csv`)

| Frame | Scene (`v1.0-mini`) | Detected Environment | Active Sensors Routed | Fused 3D Objects | Latency (ms) |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | `scene-0061` | `day` | `camera,lidar,radar` | 8 | 2134.95 *(warm-up)* |
| 2 | `scene-0103` | `day` | `camera,lidar,radar` | 23 | 479.82 |
| 3 | `scene-0553` | `day` | `camera,lidar,radar` | 10 | 452.52 |
| 4 | `scene-0655` | `day` | `camera,lidar,radar` | 24 | 455.40 |
| 5 | `scene-0757` | `day` | `camera,lidar,radar` | 6 | 460.34 |
| 6 | `scene-0796` | `day` | `camera,lidar,radar` | 8 | 461.56 |
| 7 | `scene-0916` | `day` | `camera,lidar,radar` | 6 | 457.62 |
| 8 | `scene-1077` | `night` | `camera,lidar,radar` | 4 | 457.53 |
| 9 | `scene-1094` | `rain` *(night, after rain)* | `camera,lidar,radar` | 13 | 474.78 |
| 10 | `scene-1100` | `night` | `camera,lidar,radar` | 12 | 552.42 |

### Summary Metrics

- **Frames Processed:** `10` (7 `day`, 2 `night`, 1 `rain`)
- **Total Fused 3D Objects:** `114`
- **Average Objects / Frame:** `11.40` (range: `4` to `24`)
- **Average Pipeline Latency (All 10 Frames, incl. Frame 1 warm-up):** `638.69 ms`
- **Average Steady-State Latency (Frames 2–10, excl. Frame 1 warm-up):** `472.44 ms` (range: `452.52 ms` to `552.42 ms`)

### Per-Environment Breakdown

| Environment | Frames | Avg. Fused 3D Objects | Avg. Latency (ms) |
| :--- | :---: | :---: | :---: |
| `day` | 7 | 12.14 | 700.32 *(461.21 ms excl. Frame 1)* |
| `night` | 2 | 8.00 | 504.97 |
| `rain` | 1 | 13.00 | 474.78 |

### Key Observations

1. **Cold-Start vs. Steady-State Latency:** Frame 1 takes `2134.95 ms` due to initial PyTorch/YOLO model warm-up, after which steady-state execution stabilizes at `452.52–552.42 ms` per frame (`472.44 ms` average) across all three sequential YOLO detectors plus Chameleon routing and 3D fusion.
2. **Tri-Modal Routing Dominance:** Because all three sensors in `nuScenes v1.0-mini` keyframes remain healthy and the MoE router includes complementary synergy bonuses for `CAM_LIDAR_RADAR`, Chameleon selected `camera,lidar,radar` in all 10 frames while dynamically shifting modal weights:
   - **Day (`scene-0061`):** Visual `61.4%` | Spatial (LiDAR) `28.8%` | Kinematic (Radar) `9.7%`
   - **Night (`scene-1077`):** Visual `21.4%` | Spatial (LiDAR) `56.8%` | Kinematic (Radar) `21.9%`
   - **Rain (`scene-1094`):** Visual `37.8%` | Spatial (LiDAR) `35.9%` | Kinematic (Radar) `26.3%`
3. **Environmental Sensitivity:** Night frames averaged fewer detections (`8.00` objects/frame) than day frames (`12.14`), illustrating reduced 2D camera proposal recall in low-light scenes, whereas Chameleon shifts reliance toward LiDAR (`56.8%`) and Radar (`21.9%`) in night conditions.

---

## Visualizations

### Sample Detection Outputs Across Conditions

| Day (`scene-0061`) | Night (`scene-1077`) | Rain (`scene-1094`) |
| :---: | :---: | :---: |
| ![Day Visualization](visualization_day.jpg) | ![Night Visualization](visualization_night.jpg) | ![Rain Visualization](visualization_rain.jpg) |

*(Additional single-frame visualization output from `visualize_detection.py`: [`visualization_frame_01.jpg`](visualization_frame_01.jpg).)*

### Quantitative Experiment Plots (`analyze_results.py`)

| Objects Detected per Frame | Pipeline Latency per Frame | Average Objects by Environment |
| :---: | :---: | :---: |
| ![Objects per Frame](objects_per_frame.png) | ![Latency per Frame](latency_per_frame.png) | ![Objects by Environment](environment_objects.png) |

---

## Limitations & Future Enhancements

### Current Limitations

- **No Ground-Truth 3D Evaluation Metric Yet:** Although `NuScenesMiniLoader` loads 3D `ground_truth_boxes` (`sample_annotation`), there is currently no evaluation script computing **3D mAP**, **nuScenes Detection Score (NDS)**, **ATE/ASE/AOE/AVE**, or 2D/3D precision-recall against ground truth.
- **Small Evaluation Subset:** `experiment_10_frames.py` evaluates only 10 keyframes (1 per scene) out of the 404 samples in `nuScenes v1.0-mini`.
- **Sequential 3-Model Inference Latency:** Running `YOLOv9c`, `YOLOv10s`, and `YOLO11s` sequentially yields ~`472 ms` steady-state latency per frame, which is slower than real-time automotive frame rates (e.g., 10–30 Hz).
- **Vision-First Bottleneck:** 3D object proposals originate from 2D camera detections (`YOLOEnsembleDetector`); objects completely missed by all three 2D detectors in total darkness or heavy occlusion cannot be recovered solely from LiDAR/Radar in the current fusion stage.
- **Rule-Based Environmental Classification & Hardcoded Priors:** `detect_environmental_context` relies on keywords in `scene_description` and mean pixel brightness, and `entropy_uncertainty.py` / `shapley_weighting.py` use fixed thresholds/weights in code rather than reading all parameters dynamically from `config/pipeline_config.yaml`.

### Future Enhancements

1. **Benchmark Against Ground Truth:** Implement nuScenes 3D mAP and NDS evaluation using `MultiSensorFrame.ground_truth_boxes`, including ablation comparisons across `CAM_ONLY`, `CAM_LIDAR`, `CAM_RADAR`, and `CAM_LIDAR_RADAR` as well as individual YOLO variants vs. WBF ensemble.
2. **Full-Dataset & Multi-Frame Tracking:** Expand evaluation to all 404 samples of `nuScenes v1.0-mini` (and `v1.0-trainval`) and add temporal multi-object tracking (e.g., Kalman filter / SORT / CenterTrack) across consecutive keyframes and sweeps.
3. **LiDAR/Radar-First Proposal Generation:** Add a 3D point-cloud proposal branch (e.g., BEV or PointPillars/CenterPoint) so LiDAR and Radar can propose objects independently when visual proposals fail.
4. **Inference Optimization:** Export YOLO models to ONNX / TensorRT FP16 and execute ensemble inference concurrently to push per-frame latency toward real-time operation.
5. **Learned Chameleon Gating & Sensor-Failure Stress Testing:** Train the MoE router end-to-end and add synthetic sensor degradation/dropout benchmarks (camera blackout, LiDAR sparsification, radar noise injection).

---

## Acknowledgements & References

- **nuScenes Dataset:** Caesar, H., Bankiti, V., Lang, A. H., Vora, S., Liong, V. E., Xu, Q., Krishnan, A., Pan, Y., Baldan, G., & Beijbom, O. (2020). *nuScenes: A multimodal dataset for autonomous driving*. CVPR. [https://www.nuscenes.org/](https://www.nuscenes.org/)
- **Ultralytics YOLO (YOLOv9, YOLOv10, YOLO11):** [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **YOLOv9:** Wang, C.-Y., Yeh, I.-H., & Liao, H.-Y. M. (2024). *YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information*. ECCV.
- **YOLOv10:** Wang, A., Chen, H., Liu, L., Chen, K., Lin, Z., Han, J., & Ding, G. (2024). *YOLOv10: Real-Time End-to-End Object Detection*. NeurIPS.
- **Weighted Boxes Fusion (WBF):** Solovyev, R., Wang, W., & Gabruseva, T. (2021). *Weighted boxes fusion: Ensembling boxes from different object detection models*. Image and Vision Computing.
- **Chameleon Adaptive Multisensor Decoupling:** Inspired by uncertainty-aware Shapley-value weighting and Mixture-of-Experts dynamic sensor routing concepts for robust multimodal perception.
