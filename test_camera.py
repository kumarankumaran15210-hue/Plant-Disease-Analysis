
import sys
import time
import cv2

DEFAULT_STREAM_URL = "http://192.168.43.1:8080/video"
FRAME_W, FRAME_H = 860, 640
BOX_SIZE = 300


def check_frame_quality(bgr_roi):
    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    brightness = float(hsv[:, :, 2].mean())

    if sharpness < 45.0:
        return sharpness, brightness, "BLURRY: Hold camera steady"
    if brightness < 45.0:
        return sharpness, brightness, "TOO DARK: Improve lighting"
    if brightness > 225.0:
        return sharpness, brightness, "GLARE: Tilt leaf away from light"
    return sharpness, brightness, "OK"


def main():
    raw_source = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STREAM_URL
    source = int(raw_source) if raw_source.isdigit() else raw_source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        print("Usage: python test_camera.py [0 | http://PHONE_IP:8080/video]")
        raise SystemExit(1)

    print(f"[OK] Connected to {source}. Press Q to quit.")
    prev_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            x1 = (FRAME_W - BOX_SIZE) // 2
            y1 = (FRAME_H - BOX_SIZE) // 2 + 55
            x2, y2 = x1 + BOX_SIZE, y1 + BOX_SIZE

            roi = frame[y1:y2, x1:x2]
            sharpness, brightness, status = check_frame_quality(roi)
            color = (0, 255, 0) if status == "OK" else (0, 165, 255)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Sharpness: {sharpness:.0f} | Brightness: {brightness:.0f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )
            cv2.putText(frame, f"Quality: {status}", (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(frame, "Press Q to quit", (x1 + 75, y2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            cv2.imshow("PlantDoctor v2 - Camera & Lighting Check", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
