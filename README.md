# Holistic ConvNet Loop Closure

An open-source Python implementation replicating the core methodology from the paper: **"Compressed Holistic ConvNet Representations for Detecting Loop Closures in Dynamic Environments"** (Wang et al., 2020).

This repository contains a streamlined, memory-optimized pipeline for Visual Place Recognition (VPR) and SLAM Loop Closure Detection. It evaluates how well pre-trained Convolutional Neural Networks (like ResNet18) can recognize previously visited locations despite severe environmental changes (e.g., day to night, moving pedestrians, viewpoint shifts).

## 🧠 Core Methodology

This pipeline solves the loop closure problem using a three-step approach:
1. **Holistic Feature Extraction:** Passes raw images through a pre-trained CNN (ResNet18) to extract deep, abstract geometric features (from `conv1` up to `conv5`).
2. **SVD Dimensionality Reduction:** Uses Singular Value Decomposition (SVD) and a target Information Compression Ratio ($\gamma$) to mathematically strip away "redundant information" (moving objects, weather, lighting) while keeping the permanent physical structure of the environment.
3. **Similarity Computation:** Evaluates Cosine Similarity between the query and reference routes, with optional temporal constraints for sequential datasets.

## ⚙️ Prerequisites & Installation

This project requires Python 3.8+ and standard deep learning libraries. 

Install the required dependencies via pip:
```bash
pip install torch torchvision numpy pillow
