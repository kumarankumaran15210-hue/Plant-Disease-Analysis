# Plant-Disease-Analysis (PlantDoctor v2)

Software-only plant leaf disease analyzer using MobileNetV2, OpenCV lighting normalization, and 3-view Test-Time Augmentation (TTA) over a smartphone IP Webcam stream.

> The earlier ESP32 + LED triage version (v1) is preserved on the `v1-base` branch.

## Project Structure

- `train.py` — Two-stage MobileNetV2 training pipeline (classifier head warm-up followed by full fine-tuning with label smoothing). Exports `agrovision_model.pth`, `remedies.json`, and `evaluation_report.txt`.
- `agrovision_ai.py` — Modular inference engine (`AgroVisionAnalyzer`) with Laplacian sharpness and HSV brightness checks, CLAHE luminance normalization, 3-view TTA, Top-3 scoring, and CSV scan logging.
- `app.py` — Live IP Webcam diagnostic HUD (`SPACE` to scan & log, `S` to save HUD screenshot, `Q` to quit).
- `remedies.json` — Disease-to-treatment lookup table (regenerated automatically when `train.py` finishes).
- `requirements.txt` — Python package dependencies.
- `verify_setup.py` — Pre-flight check for packages, CUDA availability, model artifacts, and dataset folder layout.
- `analyze_logs.py` — Summary script for `diagnostics_log/scan_history.csv`.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt