# ============================================================
# SafeRoad AI — Inference Service (LOCAL / FASTAPI)
# CNN + BiLSTM + Attention
# Browser-safe WebM output (NO FFmpeg)
# ============================================================

import os
import cv2
import numpy as np
import tensorflow as tf
import onnxruntime as ort
from pathlib import Path
from twilio.rest import Client

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

YOLO_ONNX_PATH = MODEL_DIR / "yolov8n.onnx"
MODEL_PATH     = MODEL_DIR / "cnn_bilstm_attention_best.h5"
NORM_PATH      = MODEL_DIR / "normalization_stats_v4.npz"

# ================================
# TWILIO WHATSAPP CONFIG
# ================================

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN  = os.getenv("TWILIO_AUTH_TOKEN ")

TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"  # Twilio sandbox
TWILIO_WHATSAPP_TO   = "whatsapp:+96176893062"  # your phone

# ================================
# WHATSAPP SEND FUNCTION  ✅ WRITE IT HERE
# ================================
def send_whatsapp_alert():
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

        message = client.messages.create(
            from_=TWILIO_WHATSAPP_FROM,
            to=TWILIO_WHATSAPP_TO,
            body="🚨 SafeRoad AI ALERT 🚨\nTraffic accident detected in uploaded video."
        )

        print(" WhatsApp alert sent:", message.sid)

    except Exception as e:
        print("❌ WhatsApp alert failed:", e) 

# ============================================================
# CUSTOM ATTENTION LAYER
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
# LOAD MODELS (ONCE)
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
# CONSTANTS
# ============================================================

CONF_THRESH = 0.25
MAX_FRAMES  = 300
FRAME_STEP  = 5

# ============================================================
# YOLO DETECTION
# ============================================================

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

# ============================================================
# FEATURE EXTRACTION
# ============================================================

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
# PREDICTION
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
# VIDEO RENDERING (WEBM — BROWSER SAFE)
# ============================================================

def render_video(input_path, output_path, switch_frame):
    input_path = str(input_path)
    output_path = str(output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 25

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if W == 0 or H == 0:
        raise RuntimeError("❌ Invalid video dimensions")

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"VP80"),  # WebM VP8 codec
        fps,
        (W, H)
    )

    if not out.isOpened():
        raise RuntimeError("❌ VideoWriter failed")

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
            frame,
            label,
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (255, 255, 255),
            4
        )

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    print("✅ Output video written:", output_path)

# ============================================================
# ENTRY POINT FOR FASTAPI
# ============================================================

def run_inference(input_video_path, output_video_path):
    """
    Run SafeRoad AI inference.
    Returns:
        True  -> Accident detected
        False -> Normal video
    """

    # 1️⃣ Extract features & predict
    X, frame_map = extract_features_with_map(input_video_path)
    switch_frame = find_switch_frame(X, frame_map)

    # 2️⃣ Render output video (Green → Red)
    render_video(input_video_path, output_video_path, switch_frame)

    # 3️⃣ Decision + WhatsApp alert
    if switch_frame is not None:
        print(" Accident detected → sending WhatsApp alert")
        send_whatsapp_alert()
        return True   # ✅ Accident
    else:
        print("✅ No accident detected")
        return False  # ✅ Normal