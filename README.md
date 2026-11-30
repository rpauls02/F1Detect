# F1 Car Detection

Real-time object detection system for identifying Formula 1 race cars in video footage, trained on a Roboflow dataset combining video-game and real-world clips.

## Overview

Built an end-to-end detection pipeline using **YOLOv11** (Ultralytics), covering dataset construction, CUDA-accelerated training, and evolutionary hyperparameter search. The final model runs at real-time speeds on GPU, evaluated on a labeled validation split and on unlabeled real and synthetic test images and videos.

## Results

| Metric | Value |
|---|---|
| mAP@50 (validation) | 0.946 |
| mAP@75 (validation) | 0.942 |
| mAP@50-95 (validation) | 0.906 |
| Precision / recall / F1 (validation) | 0.886 / 0.926 / 0.905 |
| Real test images with a detection | 92.0% (100 images, 2.80 cars/image) |
| Synthetic test images with a detection | 89.0% (100 images, 2.41 cars/image) |
| Real test videos: frames with a detection | 87.6% (21 videos) |
| Synthetic test videos: frames with a detection | 92.5% (20 videos) |
| Inference speed, single image | ~55–60 FPS (GPU) |
| End-to-end video throughput | ~37 FPS (GPU) |
| Frames processed (videos) | 35,413 |

Test images and videos are unlabeled, so their figures measure detection rate and speed, not accuracy. x

- **Dataset**: single-class (`race car`) detection dataset built from a mix of video-game and real-world F1 footage, hosted and versioned via Roboflow ([source](https://universe.roboflow.com/f1-vehicle-detection/f1-car-dataset-kkvsm/7)).
- **Preprocessing**: `src/extract_frames.py` and `src/extract_clips.py` extract and prepare frame/clip data from raw video sources.
- **Model**: YOLOv11m, trained with CUDA acceleration (`src/yolo11m_train.py`).
- **Hyperparameter tuning**: evolutionary search across multiple iteration budgets (10/50 experiments) via `src/yolo11m_tune.py`, with results compared against baseline training.
- **Evaluation**: `src/test_functions.py` reports validation accuracy and runs detection and speed tests on real and synthetic test data.

## Project structure

```
F1Detect/
├── dataset/            # Roboflow-sourced dataset (train/val/test splits, YOLO format)
├── src/
│   ├── extract_frames.py
│   ├── extract_clips.py
│   ├── yolo11m_train.py
│   ├── yolo11m_tune.py
│   ├── hyp.yaml
│   └── test_functions.py
```

## Running it

See `instructions.txt` for full step-by-step commands. In short:

1. No path setup needed: scripts resolve paths relative to the project root.
2. Run frame/clip extraction scripts to (re)generate synthetic test data.
3. Run `yolo11m_train.py` for baseline training, or `yolo11m_tune.py` for hyperparameter search.
4. Run `test_functions.py` for validation metrics and real/synthetic test-set detection and speed results (written to `results/`).

## Tech stack

Python, PyTorch, Ultralytics YOLOv11, OpenCV, CUDA, Roboflow.
