import json
import os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms

# ================= CONFIGURATION =================
DATASET_DIR = r"D:\PlantDataset"  # Folder where your 4 GB dataset is extracted
EPOCHS = 6
BATCH_SIZE = 32
# =================================================


class LeafFolderDataset(Dataset):
    """Scans extracted folders to pair leaf images with their class labels."""

    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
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
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def main():
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset folder not found: {DATASET_DIR}")
        return

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("[INFO] Scanning extracted dataset folders...")
    full_dataset = LeafFolderDataset(DATASET_DIR, transform=transform)
    num_classes = len(full_dataset.classes)

    if num_classes == 0:
        print("[ERROR] No image class folders found. Check DATASET_DIR path.")
        return

    print(f"[SUCCESS] Found {num_classes} classes across {len(full_dataset)} images.")

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_data, val_data = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device}")

    model = models.mobilenet_v2(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if step % 50 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch+1}/{EPOCHS} - Batch {step}/{len(train_loader)}")

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()

        val_acc = 100.0 * correct / total
        print(f"[RESULT] Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.3f} | Accuracy: {val_acc:.2f}%\n")

    torch.save({
        "model_state": model.state_dict(),
        "classes": full_dataset.classes,
    }, "agrovision_model.pth")

    remedies_db = {}
    for cls in full_dataset.classes:
        clean_name = cls.replace("___", " - ").replace("_", " ")
        lower_cls = cls.lower()

        if "healthy" in lower_cls:
            sev = 0
            chem = "None required"
            org = "Maintain regular watering & soil nutrition"
        elif any(word in lower_cls for word in ["mold", "spot", "curl", "mite", "powdery", "rust"]):
            sev = 1
            chem = "Copper Oxychloride 50% WP (2g/L)"
            org = "Neem Oil 5ml/L foliar spray"
        else:
            sev = 2
            chem = "Mancozeb 75% WP (2g/L) or Azoxystrobin"
            org = "1% Bordeaux mixture / Bio-fungicide"

        remedies_db[cls] = {
            "disease": clean_name,
            "severity": sev,
            "chemical": chem,
            "organic": org,
        }

    with open("remedies.json", "w") as f:
        json.dump(remedies_db, f, indent=2)

    print("[DONE] Generated 'agrovision_model.pth' and updated 'remedies.json'!")


if __name__ == "__main__":
    main()