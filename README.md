# 🚗 Pothole and Road Damage Detection using Supervised Machine Learning

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%20(CUDA%2012.6)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=ultralytics&logoColor=black)](https://docs.ultralytics.com/)
[![Roboflow](https://img.shields.io/badge/Roboflow-Dataset-9B51E0?style=for-the-badge&logo=roboflow&logoColor=white)](https://app.roboflow.com/pothole-detection-2)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![IEEE Paper](https://img.shields.io/badge/IEEE-Published%20Paper-00629B?style=for-the-badge&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/11508101)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An end-to-end supervised machine learning project for **real-time detection of potholes and road surface damage** using the YOLOv8 object detection framework. The model is trained on a curated multi-class Roboflow dataset and is capable of detecting 16 categories of road hazards from live video streams, making it suitable for smart city infrastructure, dashcam systems, and automated road maintenance applications.

> 📄 **This project is published as a peer-reviewed research paper on IEEE Xplore.**
> 👉 [Read the Paper](https://ieeexplore.ieee.org/abstract/document/11508101)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset](#-dataset)
- [Model & Training Configuration](#-model--training-configuration)
- [Results & Performance](#-results--performance)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🔍 Overview

Road infrastructure degradation — from potholes and cracks to manholes and unmarked speed bumps — is a persistent public safety challenge that leads to vehicle damage, accidents, and high maintenance costs. Manual road inspections are slow, expensive, and inconsistent.

This project presents a **deep learning-based automated detection system** that can:
- Identify and localize multiple types of road damage in images and video in real time.
- Classify hazards across **16 fine-grained categories**.
- Process dashcam video footage and produce annotated output video with bounding boxes and confidence scores.

The model runs on **Google Colab (Tesla T4 GPU)** with PyTorch 2.9 + CUDA 12.6, achieving strong detection performance across 100 training epochs.

---

## ✨ Key Features

- 🎯 **Multi-Class Detection** — Identifies 16 distinct road hazard categories including potholes, cracks, manholes, and water-filled potholes.
- ⚡ **Real-Time Inference** — YOLOv8n nano architecture enables fast, lightweight detection suitable for edge and embedded deployment.
- 🔄 **Roboflow Integration** — Dataset downloaded and managed directly via the Roboflow Python API.
- 🎬 **Full Video Pipeline** — Processes `.mp4` video input and exports annotated output with detection overlays.
- 📊 **Detailed Metrics** — Tracks Precision, Recall, mAP@50, mAP@50-95, box loss, class loss, and DFL loss per epoch.
- 🧠 **Dual-Model Support** — Includes both `yolov8n.pt` and `yolo11n.pt` pretrained weights for comparison and experimentation.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A["📹 Input: Dashcam Video / Image"] --> B["🔄 Roboflow API — Dataset Download"]
    B --> C["🖼️ Preprocessing: 640×640, Mosaic, Augmentations"]
    C --> D["🧠 YOLOv8n Backbone — Feature Extraction"]
    D --> E["🔀 Feature Pyramid Network (FPN / PAN Neck)"]
    E --> F["🎯 Decoupled Detection Head (16 Classes)"]
    F --> G["⚡ Non-Maximum Suppression (IoU=0.7, conf=0.25)"]
    G --> H["🎬 Output: Annotated Video + Bounding Boxes"]
```

<p align="center">
  <img src="./Model_Architecture_diagram.jpg" alt="Model Architecture Diagram" width="90%" />
</p>

---

## 📊 Dataset

The dataset is sourced from **Roboflow Universe** and downloaded programmatically using the Roboflow Python SDK.

| Property | Detail |
| :--- | :--- |
| **Roboflow Dataset** | [🔗 app.roboflow.com/pothole-detection-2](https://app.roboflow.com/pothole-detection-2) |
| **Roboflow Workspace** | `pothole-detection-2` |
| **Project** | `pothole-detection-2-zvaru` |
| **Version** | 5 |
| **Format** | YOLOv8 (YOLO annotation format) |
| **Number of Classes** | 16 |
| **Training Images** | ~4,200 |
| **Validation Images** | ~3,967 (9,912 instances) |
| **Image Resolution** | 640 × 640 |

### Class Labels

| Index | Class Name |
| :--- | :--- |
| 0–2 | `0`, `1`, `2` (auxiliary/merged) |
| 3 | `Manhole` |
| 4 | `Pothole` |
| 5 | `Pothole - v1 raw` |
| 6 | `Pothole_Segmentation_YOLOv8` |
| 7 | `Unmarked Bump` |
| 8 | `crack` |
| 9 | `damage` |
| 10 | `medium-pothole` |
| 11 | `object` |
| 12 | `pothole` |
| 13 | `pothole_water` |
| 14 | `pothole_water_m` |
| 15 | `risk-pothole` |

---

## ⚙️ Model & Training Configuration

Training was performed on **Google Colab** with a **Tesla T4 GPU (15 GB VRAM)** using the Ultralytics YOLOv8 framework.

| Hyperparameter | Value |
| :--- | :--- |
| **Base Model** | `yolov8n.pt` (nano, pretrained on COCO) |
| **Model Parameters** | 3,013,968 |
| **GFLOPs** | 8.2 |
| **Epochs** | 100 |
| **Batch Size** | 16 |
| **Image Size** | 640 × 640 |
| **Optimizer** | AdamW (`lr=0.0005`, `momentum=0.9`) |
| **IoU Threshold** | 0.7 |
| **Confidence Threshold** | 0.25 |
| **Mosaic Augmentation** | 1.0 |
| **Horizontal Flip** | 0.5 |
| **Scale** | 0.5 |
| **Translate** | 0.1 |
| **Erasing** | 0.4 |
| **HSV Hue / Sat / Val** | 0.015 / 0.7 / 0.4 |
| **Training Hardware** | NVIDIA Tesla T4 (Google Colab) |
| **Framework** | Ultralytics 8.3.248, PyTorch 2.9.0+cu126 |

---

## 📈 Results & Performance

The model was trained for 100 epochs. Below are the peak performance metrics observed during training:

| Metric | Value |
| :--- | :--- |
| **Precision (B)** | ~0.90 |
| **Recall (B)** | ~0.77 – 0.85 |
| **mAP @ 50** | **~0.91** |
| **mAP @ 50-95** | **~0.65** |

Training artifacts including loss curves (`results.png`), confusion matrices, precision-recall curves, and label distributions are saved in `runs/detect/train/`.

---

## 📁 Project Structure

```
ML-Project/
├── Main_Source_code.ipynb          # Main Jupyter Notebook (full training + inference pipeline)
├── Model_Architecture_diagram.jpg  # Visual model architecture diagram
├── yolov8n.pt                      # Pretrained YOLOv8 nano weights
├── yolo11n.pt                      # Pretrained YOLO11 nano weights
├── pothole_detection_video.mp4     # Input test video (raw dashcam footage)
├── output_pothole_video.mp4        # Output video with detection overlays
├── .gitignore                      # Git ignore rules (excludes venv, cache, etc.)
│
├── pothole-detection-2-5/          # Downloaded Roboflow dataset
│   ├── train/                      # Training images + YOLO labels
│   ├── valid/                      # Validation images + YOLO labels
│   ├── test/                       # Test images + YOLO labels
│   └── data.yaml                   # Dataset config (paths, nc, class names)
│
└── runs/
    └── detect/
        └── train/                  # Training outputs
            ├── weights/
            │   ├── best.pt         # Best checkpoint weights (~5.3 MB)
            │   └── last.pt         # Last epoch weights
            ├── results.csv         # Per-epoch metrics log
            ├── results.png         # Training loss & metrics plot
            ├── confusion_matrix.png
            ├── BoxPR_curve.png
            ├── BoxF1_curve.png
            └── val_batch0_pred.jpg
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10 or 3.12
- pip

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/daiviknaik23/Pothole-and-Road-Damage-Detection-using-Supervised-Machine-Learning.git
   cd Pothole-and-Road-Damage-Detection-using-Supervised-Machine-Learning
   ```

2. **Create and activate a virtual environment**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install ultralytics roboflow opencv-python torch torchvision matplotlib seaborn pandas pyyaml
   ```

---

## 🚀 Usage

### 1. Run the Full Pipeline (Recommended)
Open and run `Main_Source_code.ipynb` in **Google Colab** or Jupyter:
```bash
jupyter notebook Main_Source_code.ipynb
```

### 2. Download Dataset
```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("pothole-detection-2").project("pothole-detection-2-zvaru")
version = project.version(5)
dataset = version.download("yolov8")
```

### 3. Train the Model
```bash
yolo task=detect mode=train model=yolov8n.pt data="./pothole-detection-2-5/data.yaml" epochs=100 imgsz=640 batch=16
```

### 4. Run Inference on Video
```python
from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

cap = cv2.VideoCapture("pothole_detection_video.mp4")
# Write output frames with model.predict(frame, conf=0.25, imgsz=640)
```

---

## 📜 License & Acknowledgments

- **License** — Distributed under the [MIT License](LICENSE).
- **Research Paper** — Published on IEEE Xplore: [Pothole and Road Damage Detection using Supervised Machine Learning](https://ieeexplore.ieee.org/abstract/document/11508101)
- **Dataset** — [Roboflow Universe](https://app.roboflow.com/pothole-detection-2) — hosted at `app.roboflow.com/pothole-detection-2`
- **Model Framework** — [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Training Platform** — Google Colab (Tesla T4 GPU)

---

<p align="center">Made with ❤️ for Safer Roads and Smarter Cities</p>
