import json
import os
import time
from collections import Counter
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms

# ================= CONFIGURATION =================
DATASET_DIR = r"D:\PlantDataset"
HEAD_EPOCHS = 1        # Warm-up pass for the 45-class classifier head
FINE_TUNE_EPOCHS = 2   # Full network pass (set to 4-5 if using a GPU)
BATCH_SIZE = 32
# =================================================


class LeafFolderDataset(Dataset):
    """Scans extracted dataset folders to pair leaf images with class names."""

    def __init__(self, root_dir):
        self.samples = []
        class_to_images = {}
        valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        skip_names = {"train", "test", "val", "valid", "validation", "dataset", "images"}

        for current_root, _, files in os.walk(root_dir):
            imgs = [f for f in files if f.lower().endswith(valid_exts)]
            if len(imgs) >= 5:
                folder_name = os.path.basename(current_root).strip()
                if folder_name.lower() in skip_names:
                    continue
                class_to_images.setdefault(folder_name, []).extend(
                    os.path.join(current_root, f) for f in imgs
                )

        self.classes = sorted(class_to_images.keys())
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        for cls_name in self.classes:
            idx = self.class_to_idx[cls_name]
            for path in class_to_images[cls_name]:
                self.samples.append((path, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class TransformedSubset(Dataset):
    """Applies separate transforms to train and validation splits."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, label = self.subset[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        return self.transform(img), label


def evaluate_and_analyze(model, val_loader, classes, device):
    """Generates overall accuracy, weakest classes, and top confusion pairs."""
    model.eval()
    num_classes = len(classes)
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    confusions = Counter()

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for true_idx, pred_idx in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                class_total[true_idx] += 1
                if true_idx == pred_idx:
                    class_correct[true_idx] += 1
                else:
                    confusions[(classes[true_idx], classes[pred_idx])] += 1

    overall_acc = 100.0 * sum(class_correct) / max(sum(class_total), 1)
    per_class = [
        (100.0 * class_correct[i] / max(class_total[i], 1), class_correct[i], class_total[i], cls_name)
        for i, cls_name in enumerate(classes)
    ]
    per_class.sort(key=lambda x: x[0])

    lines = [
        "=== PLANTDOCTOR v2 MODEL EVALUATION REPORT ===",
        f"Total Validation Samples : {sum(class_total)}",
        f"Overall Val Accuracy     : {overall_acc:.2f}%\n",
        "--- LOWEST ACCURACY CLASSES ---",
    ]
    for acc, corr, tot, cls_name in per_class[:8]:
        lines.append(f"  {acc:6.2f}% ({corr}/{tot}) -> {cls_name}")

    lines.append("\n--- TOP MISCLASSIFICATION PAIRS (True -> Predicted) ---")
    for (true_cls, pred_cls), count in confusions.most_common(10):
        lines.append(f"  {count:3d}x : {true_cls}  -->  {pred_cls}")

    lines.append("\n--- FULL PER-CLASS ACCURACY ---")
    for acc, corr, tot, cls_name in sorted(per_class, key=lambda x: x[3]):
        lines.append(f"  {cls_name:<45} : {acc:6.2f}% ({corr}/{tot})")

    with open("evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines[:20]))
    print("[SAVED] Full accuracy breakdown written to 'evaluation_report.txt'")


def main():
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset folder not found: {DATASET_DIR}")
        return

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("[INFO] Scanning dataset folders...")
    raw_dataset = LeafFolderDataset(DATASET_DIR)
    num_classes = len(raw_dataset.classes)
    if num_classes == 0:
        print("[ERROR] No image folders found in D:\\PlantDataset.")
        return

    print(f"[SUCCESS] Found {num_classes} classes across {len(raw_dataset)} images.")

    generator = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(raw_dataset))
    val_size = len(raw_dataset) - train_size
    train_sub, val_sub = random_split(raw_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(TransformedSubset(train_sub, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(TransformedSubset(val_sub, val_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device}")

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.last_channel, num_classes),
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Stage 1: Train classifier head while backbone is frozen
    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    print("\n[STAGE 1] Training 45-class classifier head...")
    for epoch in range(HEAD_EPOCHS):
        model.train()
        start = time.time()
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            if step % 25 == 0 or step == len(train_loader):
                print(f"  Head Epoch {epoch+1}/{HEAD_EPOCHS} | Batch {step}/{len(train_loader)} | Loss: {loss.item():.3f} | {time.time()-start:.0f}s")

    # Stage 2: Fine-tune entire MobileNetV2 network
    for param in model.features.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINE_TUNE_EPOCHS)

    print("\n[STAGE 2] Fine-tuning full MobileNetV2 network...")
    for epoch in range(FINE_TUNE_EPOCHS):
        model.train()
        start = time.time()
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            if step % 25 == 0 or step == len(train_loader):
                print(f"  Fine-Tune {epoch+1}/{FINE_TUNE_EPOCHS} | Batch {step}/{len(train_loader)} | Loss: {loss.item():.3f} | {time.time()-start:.0f}s")
        scheduler.step()

    evaluate_and_analyze(model, val_loader, raw_dataset.classes, device)

    torch.save({
        "model_state": model.state_dict(),
        "classes": raw_dataset.classes,
    }, "agrovision_model.pth")

    remedies_db = {}
    for cls in raw_dataset.classes:
        clean_name = cls.replace("___", " - ").replace("_", " ")
        lower_cls = cls.lower()
        if "healthy" in lower_cls:
            sev, chem, org = 0, "None required", "Maintain regular watering & soil nutrition"
        elif any(w in lower_cls for w in ["mold", "spot", "curl", "mite", "powdery", "rust"]):
            sev, chem, org = 1, "Copper Oxychloride 50% WP (2g/L)", "Neem Oil 5ml/L foliar spray"
        else:
            sev, chem, org = 2, "Mancozeb 75% WP (2g/L) or Azoxystrobin", "1% Bordeaux mixture / Bio-fungicide"

        remedies_db[cls] = {
            "disease": clean_name,
            "severity": sev,
            "chemical": chem,
            "organic": org,
        }

    with open("remedies.json", "w", encoding="utf-8") as f:
        json.dump(remedies_db, f, indent=2)

    print("[DONE] Saved 'agrovision_model.pth', 'remedies.json', and 'evaluation_report.txt'!")


if __name__ == "__main__":
    main()