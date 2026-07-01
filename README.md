# 🎯 AI Face Mesh Smart Assistant

A real-time desktop application that detects facial landmarks via webcam and provides AI-powered analysis including blink detection, gaze tracking, head pose estimation, and expression recognition — built entirely with classical computer vision techniques and Google's MediaPipe Face Mesh model.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)

---

## 📋 Overview

This project detects **468 facial landmarks** in real time and uses their geometry to power multiple independent AI features — each one toggleable on the fly. It was built as a deep dive into practical computer vision: not just calling a pre-trained model, but understanding and implementing the math behind blink detection, gaze estimation, and 3D head pose calculation from scratch.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Face Mesh Detection** | Real-time 468-point landmark detection with mesh/contour visualization |
| **Facial Measurements** | Eye distance, face width/height, nose length, mouth width, symmetry score |
| **Blink Detection** | Eye Aspect Ratio (EAR) algorithm with blink counter and rate tracking |
| **Eye Tracking** | Iris-based gaze direction estimation (left/right/up/down/center) |
| **Head Pose Estimation** | 3D pitch/yaw/roll calculation using OpenCV's solvePnP algorithm |
| **Mouth & Expression Detection** | Mouth Aspect Ratio for open/closed/yawning states + heuristic expression classification |
| **Performance Dashboard** | Live FPS, CPU usage, memory usage, detection confidence |
| **Screenshot & Recording** | Save snapshots (PNG) and record video sessions (MP4) |
| **Runtime Feature Toggles** | Enable/disable individual features via keyboard without restarting |
| **Structured Logging** | Rotating file logs with timestamps for debugging and monitoring |

---

## 🏗️ Architecture

The application follows a **modular, Composition Root** architecture — each feature is an independent, testable class, wired together in `main.py`.