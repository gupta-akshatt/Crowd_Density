# Crowd Density and Anomaly Detection

## Overview

This project implements a Crowd Density and Anomaly Detection system using three distinct models: CPU-based, GPU-based, and a Hybrid approach. It leverages deep learning and computer vision techniques to estimate crowd density in video frames and detect anomalies, achieving up to 90% accuracy in anomaly classification. The system is designed to process videos, provide real-time detection, and display results via a user-friendly web interface.

### Key Features
- **Three Models**:
  - **CPU Model**: Utilizes density-based methods for lightweight processing.
  - **GPU Model**: Employs deep learning models (ResNet, Vision Transformer) for high accuracy.
  - **Hybrid Model**: Combines ensemble techniques for optimal performance in large-scale deployments.
- **Scalability**: Structured repository with notebooks and trained models for easy deployment.

## Requirements

### Hardware
- CPU or GPU (NVIDIA GPU recommended for GPU and Hybrid models).
- At least 8GB RAM for CPU model; 16GB+ for GPU/Hybrid models.

### Software
- Python 3.8 or higher
- Dependencies listed in `requirements.txt`:
  ```
  opencv-python
  numpy
  scipy
  matplotlib
  scikit-learn
  torch
  torchvision
  timm
  ```
