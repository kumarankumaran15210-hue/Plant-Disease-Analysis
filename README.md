# Plant-disease-analysis
Offline-capable plant disease diagnosis and pesticide advisory system powered by a locally hosted mobile IP Webcam video server, edge MobileNetV2 inference, and ESP32 hardware LED triage.
# AgroVision: Locally Hosted AI Plant Diagnostics & Edge Triage System

AgroVision is a low-cost, offline-capable computer vision and IoT triage pipeline for precision agriculture. Instead of relying on cloud servers or expensive dedicated camera modules, the system turns a standard smartphone into a **locally hosted wireless IP camera server** over a local Wi-Fi network or mobile hotspot, streaming real-time video directly to a laptop for edge AI inference and ESP32 hardware actuation.

## Why Locally Hosted Mobile Streaming?

* **Zero Cloud Dependency:** Once model weights are cached locally, the entire pipeline—from video capture to disease classification and hardware signaling—runs offline over a local LAN or mobile hotspot.
* **Hardware Cost Reduction:** Repurposes an existing smartphone's high-resolution optics via an HTTP video stream (`IP Webcam`), avoiding the wiring and resolution limits of low-cost microcontroller cameras.
* **Low-Latency Edge Processing:** Video frames stay within the local network, allowing OpenCV and PyTorch on the host laptop to process frames and dispatch serial commands to the ESP32 in real time.

## System Architecture

```text
[Smartphone: IP Webcam App]
       │  (Hosts local HTTP MJPEG stream over Wi-Fi / Hotspot)
       │  e.g., [http://192.168.43.1:8080/video](http://192.168.43.1:8080/video)
       ▼
[Laptop: Local Python Inference Engine]
  ├─► OpenCV Video Ingestion & 300x300 Center ROI Cropper
  ├─► MobileNetV2 Classifier (PlantVillage Pathology Weights)
  ├─► 75% Confidence Threshold Gate (Filters unknown/non-leaf objects)
  └─► Local JSON Agronomic Database (Chemical & Organic Remedies)
       │
       ▼  (USB Serial Telemetry @ 115200 Baud)
[ESP32 Microcontroller]
  ├─► LEVEL:0  ──► 0 Red LEDs ON (Healthy Plant)
  ├─► LEVEL:1  ──► 1 Red LED ON  (Moderate Infection / Organic Control)
  ├─► LEVEL:2  ──► 2 Red LEDs ON (Severe Infection / Chemical Pesticide)
  └─► LEVEL:-1 ──► Error Blink   (Low Confidence / Unrecognized Object)
```

## Hardware Wiring

| Component | ESP32 Pin | Connection Details |
| :--- | :--- | :--- |
| **Red LED 1 (Anode +)** | `GPIO 18` | Series 220Ω–330Ω current-limiting resistor |
| **Red LED 2 (Anode +)** | `GPIO 19` | Series 220Ω–330Ω current-limiting resistor |
| **LED Cathodes (-)** | `GND` | Common ground rail |

## Setup & Local Deployment

### 1. Start the Local Mobile Camera Server
1. Install **IP Webcam** (Android) or **IP Camera Lite** (iOS) on your smartphone.
2. Connect both the smartphone and laptop to the same local Wi-Fi router, or enable a **Mobile Hotspot** on the phone and connect the laptop to it (recommended to avoid router AP isolation).
3. Open the app, scroll to the bottom, and tap **Start Server** to begin hosting the local HTTP stream.
4. Note the IPv4 address displayed on the phone screen (typically `http://192.168.43.1:8080`) and append `/video` for OpenCV ingestion.

### 2. Flash the ESP32 Firmware
1. Open `esp32_firmware.ino` in the Arduino IDE.
2. Select **ESP32 Dev Module** and your active USB COM port, then click **Upload**.

### 3. Run the Laptop Diagnostic Engine
Install the required Python packages:
```bash
pip install opencv-python pyserial transformers torch torchvision pillow
```

Set `PHONE_STREAM_URL` and `SERIAL_PORT` inside `app.py`, then start the application:
```bash
python app.py
```

## Operating Controls
* **Align Target:** Position a plant leaf inside the green 300×300 center Region-of-Interest (ROI) box on the laptop feed to isolate it from background clutter.
* **`SPACEBAR`:** Captures the ROI frame, runs MobileNetV2 classification, displays chemical/organic pesticide guidance on the HUD, and updates the ESP32 LED severity state.
* **`Q`:** Closes the local stream and safely releases the serial connection.
