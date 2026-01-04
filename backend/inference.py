# ============================================================
# SafeRoad AI — Video-Level Accident Inference Service
# CNN + BiLSTM + Attention (INFERENCE ONLY)
# ============================================================

import os
import cv2
import numpy as np
import tensorflow as tf
import onnxruntime as ort
from pathlib import Path

# ============================================================
# STEP 1 — Resolve BASE paths (LOCAL, not Colab)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

YOLO_ONNX_PATH = MODEL_DIR / "yolov8n.onnx"
MODEL_PATH     = MODEL_DIR / "cnn_bilstm_attention_best.h5"
NORM_PATH      = MODEL_DIR / "normalization_stats_v4.npz"

# ============================================================
# STEP 2 — Custom Attention Layer (SAME AS TRAINING)
# ============================================================

class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dense = tf.keras.layers.Dense(1)

    def call(self, inputs):
        scores = self.dense(inputs)
        weights = tf.nn.softmax(scores, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)

# ============================================================
# STEP 3 — Load models ONCE (important for performance)
# ============================================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"TemporalAttention": TemporalAttention}
)

stats = np.load(NORM_PATH)
mean = stats["mean"].astype(np.float32)
std  = stats["std"].astype(np.float32)
std = np.where(std == 0, 1.0, std)

session = ort.InferenceSession(
    str(YOLO_ONNX_PATH),
    providers=["CPUExecutionProvider"]
)

# ============================================================
# STEP 4 — Feature Extraction (UNCHANGED)
# ============================================================

CONF_THRESH = 0.25
MAX_FRAMES  = 300
FRAME_STEP  = 5

def detect_onnx(frame):
    img = cv2.resize(frame, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.expand_dims(img, 0).astype(np.float32) / 255.0
    preds = session.run(None, {"images": img})[0][0]

    for det in preds:
        x1, y1, x2, y2, score, cls = det[:6]
        if score > CONF_THRESH:
            return [x1, y1, x2, y2, score, cls]
    return None

def extract_features_with_map(video_path):
    cap = cv2.VideoCapture(str(video_path))
    features, frame_map = [], []
    frame_idx = 0

    while cap.isOpened() and len(features) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STEP != 0:
            frame_idx += 1
            continue

        det = detect_onnx(frame)
        h, w = frame.shape[:2]

        if det:
            x1, y1, x2, y2, score, cls = det
            features.append([x1, y1, x2, y2, score, cls, h, w])
        else:
            features.append([0, 0, 0, 0, 0, -1, h, w])

        frame_map.append(frame_idx)
        frame_idx += 1

    cap.release()

    X = np.array(features, dtype=np.float32)

    if X.shape[0] == 0:
        X = np.zeros((1, 8), dtype=np.float32)
        frame_map = [0]

    if X.shape[0] < MAX_FRAMES:
        pad = np.repeat(X[-1:], MAX_FRAMES - X.shape[0], axis=0)
        X = np.concatenate([X, pad], axis=0)
        frame_map += [frame_map[-1]] * (MAX_FRAMES - len(frame_map))

    return X[:MAX_FRAMES], frame_map[:MAX_FRAMES]

# ============================================================
# STEP 5 — Prediction logic (UNCHANGED)
# ============================================================

def predict_video(X):
    Xn = (X - mean) / std
    Xn = Xn[None, :, :]
    return float(model.predict(Xn, verbose=0)[0, 0])

def find_switch_frame(X, frame_map, threshold=0.5):
    final_score = predict_video(X)

    if final_score < threshold:
        return None

    for k in range(30, MAX_FRAMES + 1, 10):
        if predict_video(X[:k]) >= threshold:
            return frame_map[k - 1]

    return frame_map[-1]

# ============================================================
# STEP 6 — Render RED / GREEN Output Video
# ============================================================

def render_video(input_path, output_path, switch_frame):
    cap = cv2.VideoCapture(str(input_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H)
    )

    frame_idx = 0
    alpha = 0.35

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()

        if switch_frame is None or frame_idx < switch_frame:
            color = (0, 255, 0)
            label = "NORMAL"
        else:
            color = (0, 0, 255)
            label = "ACCIDENT"

        cv2.rectangle(overlay, (0, 0), (W, H), color, -1)
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        cv2.putText(
            frame, label,
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0, (255, 255, 255), 4
        )

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

# ============================================================
# FINAL — ENTRY POINT USED BY FASTAPI
# ============================================================

def run_inference(input_video_path, output_video_path):
    X, frame_map = extract_features_with_map(input_video_path)
    switch_frame = find_switch_frame(X, frame_map)
    render_video(input_video_path, output_video_path, switch_frame)
    
