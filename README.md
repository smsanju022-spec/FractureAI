# FractureAI

### AI-Powered Pediatric Wrist Fracture Detection System Using YOLOv8

FractureAI is an AI-powered computer vision system designed to assist in the detection of pediatric wrist fractures from X-ray images.

The system uses a trained YOLOv8 object detection model to analyze X-ray images and identify fracture regions, while providing an easy-to-use desktop interface for image analysis and report generation.

---

## Overview

Pediatric fractures can be difficult to identify accurately, especially when the fracture is subtle or occurs in developing bones.

FractureAI aims to provide an AI-assisted approach for analyzing wrist X-rays by:

- Processing X-ray images
- Enhancing image quality
- Detecting fracture regions using YOLOv8
- Identifying detected objects
- Displaying AI detection results
- Generating an analysis report

> **Note:** FractureAI is a research and prototype system. It is not intended to replace a qualified medical professional or provide a definitive medical diagnosis.

---

## Key Features

- **AI-Based Fracture Detection**
  - Uses YOLOv8 for object detection.

- **X-Ray Image Analysis**
  - Upload and analyze wrist X-ray images.

- **Image Preprocessing**
  - Image enhancement techniques are used to improve the quality of X-ray images before analysis.

- **Fracture Detection**
  - Detects regions associated with fractures.

- **Metal Detection**
  - The model also supports detection of metallic objects in the X-ray.

- **Graphical User Interface**
  - Desktop application developed using CustomTkinter.

- **AI Detection Visualization**
  - Displays the analyzed image with detected regions.

- **Report Generation**
  - Generates a report based on the AI analysis.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLOv8 | Object detection model |
| Ultralytics | YOLO implementation |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| CustomTkinter | Graphical User Interface |
| Pillow | Image handling |
| NumPy | Numerical processing |

---

## System Workflow

```text
X-Ray Image
     ↓
Image Preprocessing
     ↓
Image Enhancement
     ↓
YOLOv8 Model
     ↓
Object Detection
     ↓
Detection Visualization
     ↓
AI Analysis
     ↓
Report Generation
