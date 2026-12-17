import json
import os
from datetime import datetime
import cv2
from agrovision_ai import AgroVisionAnalyzer

# ================= CONFIGURATION =================
PHONE_STREAM_URL = "http://192.168.43.1:8080/video"  # Update with your phone IP Webcam URL
MODEL_PATH = "agrovision_model.pth"
CONFIDENCE_THRESHOLD = 65.0
# =================================================

if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model file '{MODEL_PATH}' not found. Run 'python train.py' first.")
    raise SystemExit(1)

with open("remedies.json", "r", encoding="utf-8") as f:
    REMEDY_DB = json.load(f)

print("[AI] Initializing PlantDoctor v2 Analyzer...")
analyzer = AgroVisionAnalyzer(model_path=MODEL_PATH, confidence_threshold=CONFIDENCE_THRESHOLD)
print(f"[READY] Loaded {len(analyzer.classes)} classes on {analyzer.device}.")

cap = cv2.VideoCapture(PHONE_STREAM_URL)
if not cap.isOpened():
    print("[ERROR] Cannot connect to IP Webcam stream. Verify phone IP and Wi-Fi/Hotspot.")
    raise SystemExit(1)

last_disease = "Align leaf inside target box and press SPACE"
last_severity_text = "WAITING FOR SCAN"
last_pesticide = "N/A"
last_organic = "N/A"
top3_summary = "Top-3: Press SPACE to analyze"
status_color = (255, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (860, 640))
    h, w, _ = frame.shape

    box_size = 300
    x1, y1 = (w - box_size) // 2, (h - box_size) // 2 + 55
    x2, y2 = x1 + box_size, y1 + box_size
    roi_preview = frame[y1:y2, x1:x2]

    sharpness, brightness, quality_msg = analyzer.check_frame_quality(roi_preview)
    box_color = (0, 255, 0) if quality_msg == "OK" else (0, 165, 255)

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (850, 190), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.78, frame, 0.22, 0)

    cv2.putText(frame, f"Condition : {last_disease}", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)
    cv2.putText(frame, f"Severity  : {last_severity_text}", (25, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2)
    cv2.putText(frame, f"Chemical  : {last_pesticide}", (25, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 215, 215), 1)
    cv2.putText(frame, f"Organic   : {last_organic}", (25, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 215, 215), 1)
    cv2.putText(frame, top3_summary, (25, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 230, 255), 1)
    cv2.putText(
        frame,
        f"Cam Check : {quality_msg} (Sharpness: {sharpness:.0f} | Brightness: {brightness:.0f})",
        (25, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.47, box_color, 1,
    )

    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    cv2.putText(
        frame, "SPACE: Scan | S: Save Screenshot | Q: Quit", (x1 - 45, y2 + 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, box_color, 2,
    )

    cv2.imshow("PlantDoctor v2 - AI Crop Disease Analyzer", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        result = analyzer.analyze_roi(roi_preview, save_log=True)
        top3 = result["top3"]
        top1 = top3[0