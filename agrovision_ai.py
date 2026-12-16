import csv
import os
from datetime import datetime
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class AgroVisionAnalyzer:
    """Modular AI inference and diagnostic logging engine for PlantDoctor v2."""

    def __init__(self, model_path="agrovision_model.pth", confidence_threshold=65.0, log_dir="diagnostics_log"):
        self.confidence_threshold = confidence_threshold
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.csv_path = os.path.join(self.log_dir, "scan_history.csv")

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "status", "top1_label", "top1_conf",
                    "top2_label", "top2_conf", "top3_label", "top3_conf",
                    "margin_1_2", "sharpness", "brightness", "image_file"
                ])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.classes = checkpoint["classes"]

        self.model = models.mobilenet_v2(weights=None)
        if any(k.startswith("classifier.1.1.") for k in checkpoint["model_state"].keys()):
            self.model.classifier[1] = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(self.model.last_channel, len(self.classes)),
            )
        else:
            self.model.classifier[1] = nn.Linear(self.model.last_channel, len(self.classes))

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

        self.normalize = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def check_frame_quality(self, bgr_roi):
        """Checks focus sharpness and lighting brightness inside the target box."""
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        brightness = float(hsv[:, :, 2].mean())

        if sharpness < 45.0:
            return sharpness, brightness, "BLURRY: Hold phone steady"
        if brightness < 45.0:
            return sharpness, brightness, "TOO DARK: Improve lighting"
        if brightness > 225.0:
            return sharpness, brightness, "GLARE: Tilt leaf away from light"
        return sharpness, brightness, "OK"

    def _normalize_lighting(self, bgr_roi):
        """Applies CLAHE luminance equalization to reduce shadows and glare."""
        lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_norm = clahe.apply(l_chan)
        merged = cv2.merge((l_norm, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    def analyze_roi(self, bgr_roi, save_log=True):
        """Runs 3-view TTA inference and logs scan diagnostics."""
        sharpness, brightness, quality_msg = self.check_frame_quality(bgr_roi)
        rgb_clean = self._normalize_lighting(bgr_roi)
        pil_full = Image.fromarray(rgb_clean)

        w, h = pil_full.size
        margin_x, margin_y = int(w * 0.05), int(h * 0.05)
        pil_zoom = pil_full.crop((margin_x, margin_y, w - margin_x, h - margin_y))

        t1 = self.normalize(pil_full)
        t2 = torch.flip(t1, dims=[2])
        t3 = self.normalize(pil_zoom)
        batch = torch.stack([t1, t2, t3]).to(self.device)

        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1).mean(dim=0)
            top_probs, top_indices = torch.topk(probs, k=min(3, len(self.classes)))

        top3 = [
            {"label": self.classes[idx], "confidence": round(prob * 100.0, 2)}
            for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist())
        ]

        top1_conf = top3[0]["confidence"]
        top2_conf = top3[1]["confidence"] if len(top3) > 1 else 0.0
        margin = round(top1_conf - top2_conf, 2)

        if top1_conf < self.confidence_threshold:
            status = "REJECTED_LOW_CONF"
        elif margin < 15.0:
            status = "AMBIGUOUS_MATCH"
        else:
            status = "CONFIRMED"

        img_filename = ""
        if save_log:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            img_filename = f"scan_{ts}_{status}.jpg"
            cv2.imwrite(os.path.join(self.log_dir, img_filename), bgr_roi)

            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    ts, status,
                    top3[0]["label"], top3[0]["confidence"],
                    top3[1]["label"] if len(top3) > 1 else "", top2_conf,
                    top3[2]["label"] if len(top3) > 2 else "", top3[2]["confidence"] if len(top3) > 2 else 0.0,
                    margin, round(sharpness, 1), round(brightness, 1), img_filename
                ])

        return {
            "status": status,
            "top3": top3,
            "margin": margin,
            "sharpness": round(sharpness, 1),
            "brightness": round(brightness, 1),
            "quality_msg": quality_msg,
            "logged_image": img_filename,
        }