# 🚦 SafeRoad AI – Car Accident Detection System

SafeRoad AI is an intelligent web-based system that analyzes road-scene videos
(CCTV or dashcam) and automatically detects traffic accidents using deep learning.

## 🔍 System Overview
- Video upload through a web interface
- Backend processing using FastAPI
- YOLO for spatial feature extraction
- CNN + BiLSTM + Attention for temporal modeling
- Accident visualization (Green → Red)
- Optional WhatsApp alert for detected accidents
- Local SQLite database for result storage

## 🧠 Technologies Used
- Python, FastAPI
- TensorFlow / Keras
- YOLOv8 (ONNX)
- OpenCV
- SQLite
- HTML, CSS, JavaScript

## 📂 Project Structure
- `frontend/` → Web interface
- `backend/` → AI processing & API

## ⚠️ Note
- This project is intended for academic and demonstration purposes.
- Videos, database files, and credentials are excluded from the repository.