# Perception Stack (RealSense D435i)

This project provides a compact RGBD perception stack built around an Intel RealSense D435i. It supports object segmentation, CAD free pose estimation in the camera frame, and multi camera fusion using AprilTags. The codebase is organized into a Core package and two feature folders for fusion and single camera AprilTag detection.

The repository is designed for quick experiments and classroom use. It runs on CPU and keeps dependencies minimal, with optional YOLO segmentation for better masks.

## Folder layout

- `Core/`  Core perception modules and the main single camera runner.
- `Camera fusion/`  Two camera fusion pipeline with AprilTag extrinsics.
- `AprilTag single camera/`  AprilTag batch generator and single camera detection.
- `runs/`  Optional output directory used by some tools.

## Core modules

- `Core/realsense_io.py`
  Captures RGB and aligned depth from a D435i and returns intrinsics.

- `Core/segmentation.py`
  Segmentation backends:
  - depth connected components for fast CPU use
  - YOLOv8 segmentation via ultralytics
  - optional SAM refinement helper

- `Core/pose_from_depth.py`
  Estimates a CAD free 6D pose proxy in the camera frame using PCA on 3D points from mask and depth.

- `Core/run_perception.py`
  Main single camera runner for capture, segmentation, pose estimation, tracking, and visualization.

- `Core/yolov8n-seg.pt`
  Default YOLOv8 segmentation model weights.

## What the 6D pose means

The pose is estimated from the object point cloud without CAD models.

- Position is the median of the masked 3D points.
- Orientation is the PCA frame of the point cloud.

This orientation can be ambiguous for symmetric objects such as bottles or plates. The code reports an ambiguity flag when the shape is likely symmetric.

## Dependencies

Basic CPU setup:
```
pip install numpy opencv-python pyrealsense2
```

For YOLO segmentation:
```
pip install ultralytics
```

For AprilTag generation and detection with OpenCV ArUco:
```
pip install opencv-contrib-python
```

## Quick start: single camera perception

1) Edit configuration in `Core/run_perception.py` if needed.
2) Run:
```
python Core/run_perception.py
```

Controls:
- `q` or `ESC` to quit
- `y` and `d` to toggle YOLO and depth segmentation
- `r` to set or clear ROI

## Multi camera fusion (two D435i)

The fusion flow uses AprilTags to compute extrinsics and then fuses poses in a shared frame.

### 1) Generate and print an AprilTag

```
python "Camera fusion/apriltag_generate.py"
```

Measure the black square width in meters and use that value for `tag_size_m`.

### 2) Calibrate extrinsics

Edit defaults at the top of `Camera fusion/apriltag_calibrate_extrinsics.py` or run the script directly. It auto selects two cameras unless disabled.

```
python "Camera fusion/apriltag_calibrate_extrinsics.py"
```

This writes:
- `Camera fusion/extrinsics_cam2_to_cam1.json`

### 3) Run fusion

```
python "Camera fusion/fuse_two_cameras.py"
```

The fusion window shows both camera feeds with masks, boxes, axes, and track IDs. Console output reports per camera poses and fused tracks with position and orientation.

## AprilTag detection with a single camera

Use this if the goal is to detect multiple tags and report pose relative to the camera.

1) Generate a batch of tags:
```
python "AprilTag single camera/generate_apriltags_1_to_20.py"
```

2) Set constants at the top of `AprilTag single camera/detect_apriltags_single_cam.py`:
- `TAG_FAMILY`
- `TAG_SIZE_M`
- `MIN_TAG_ID` and `MAX_TAG_ID`

3) Run:
```
python "AprilTag single camera/detect_apriltags_single_cam.py"
```

The script prints tag id, position, and quaternion in the camera frame, and shows axes on the image.

## Notes on accuracy

- Use the correct tag size in meters for AprilTag pose accuracy.
- Keep the tag flat and fully visible during calibration.
- For two cameras, use separate USB 3.0 ports when possible to avoid frame timeouts.

## Troubleshooting

- If a camera times out, reduce resolution or FPS in the config, or move to a different USB controller.
- If AprilTag generation fails, install opencv-contrib-python.
- If YOLO weights are not found, check that `Core/yolov8n-seg.pt` exists and the path in code is correct.

