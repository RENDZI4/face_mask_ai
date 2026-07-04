import json
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms import functional as F


DATA_DIR = Path("data/detection/face_mask_roboflow")
MODELS_DIR = Path("models/detection")
RESULTS_DIR = Path("results/detection/faster_rcnn")

CLASS_NAMES = ["improper_mask", "no_mask", "proper_mask"]
NUM_CLASSES = len(CLASS_NAMES) + 1  # +1 для background


class YoloDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, split):
        self.split = split
        self.images_dir = DATA_DIR / split / "images"
        self.labels_dir = DATA_DIR / split / "labels"

        self.image_paths = sorted(
            list(self.images_dir.glob("*.jpg"))
            + list(self.images_dir.glob("*.jpeg"))
            + list(self.images_dir.glob("*.png"))
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label_path = self.labels_dir / f"{image_path.stem}.txt"

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        boxes = []
        labels = []

        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    class_id = int(parts[0])
                    x_center = float(parts[1]) * width
                    y_center = float(parts[2]) * height
                    box_width = float(parts[3]) * width
                    box_height = float(parts[4]) * height

                    x1 = x_center - box_width / 2
                    y1 = y_center - box_height / 2
                    x2 = x_center + box_width / 2
                    y2 = y_center + box_height / 2

                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    x2 = max(0, min(x2, width - 1))
                    y2 = max(0, min(y2, height - 1))

                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(class_id + 1)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        image = F.to_tensor(image)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=weights,
        min_size=640,
        max_size=640,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    return model


def calculate_metrics(model, dataloader, device, score_threshold=0.5, iou_threshold=0.5):
    model.eval()

    tp = 0
    fp = 0
    fn = 0
    total_time = 0.0
    total_images = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]

            start = time.time()
            outputs = model(images)
            total_time += time.time() - start
            total_images += len(images)

            for output, target in zip(outputs, targets):
                pred_boxes = output["boxes"].detach().cpu()
                pred_labels = output["labels"].detach().cpu()
                pred_scores = output["scores"].detach().cpu()

                true_boxes = target["boxes"].detach().cpu()
                true_labels = target["labels"].detach().cpu()

                keep = pred_scores >= score_threshold
                pred_boxes = pred_boxes[keep]
                pred_labels = pred_labels[keep]

                matched_true = set()

                for pred_box, pred_label in zip(pred_boxes, pred_labels):
                    if len(true_boxes) == 0:
                        fp += 1
                        continue

                    ious = box_iou(pred_box.unsqueeze(0), true_boxes).squeeze(0)
                    best_iou, best_idx = torch.max(ious, dim=0)

                    if (
                        best_iou >= iou_threshold
                        and int(best_idx) not in matched_true
                        and pred_label == true_labels[best_idx]
                    ):
                        tp += 1
                        matched_true.add(int(best_idx))
                    else:
                        fp += 1

                fn += len(true_boxes) - len(matched_true)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    avg_time_per_image = total_time / total_images if total_images > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "avg_time_per_image_sec": avg_time_per_image,
    }


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    print(f"Классы: {CLASS_NAMES}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = YoloDetectionDataset("train")
    valid_dataset = YoloDetectionDataset("valid")
    test_dataset = YoloDetectionDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    print(f"Train images: {len(train_dataset)}")
    print(f"Valid images: {len(valid_dataset)}")
    print(f"Test images: {len(test_dataset)}")

    model = build_model()
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0001)

    epochs = 10
    history = []

    best_f1 = 0.0
    best_model_path = MODELS_DIR / "faster_rcnn_resnet50_fpn_best.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch_idx, (images, targets) in enumerate(train_loader, start=1):
            images = [img.to(device) for img in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch {epoch}/{epochs} | "
                    f"batch {batch_idx}/{len(train_loader)} | "
                    f"loss={losses.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)
        valid_metrics = calculate_metrics(model, valid_loader, device)

        row = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "valid_precision": valid_metrics["precision"],
            "valid_recall": valid_metrics["recall"],
            "valid_f1": valid_metrics["f1"],
            "valid_avg_time_per_image_sec": valid_metrics["avg_time_per_image_sec"],
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{epochs} completed | "
            f"loss={avg_loss:.4f} | "
            f"val_precision={valid_metrics['precision']:.4f} | "
            f"val_recall={valid_metrics['recall']:.4f} | "
            f"val_f1={valid_metrics['f1']:.4f}"
        )

        if valid_metrics["f1"] > best_f1:
            best_f1 = valid_metrics["f1"]
            torch.save(model.state_dict(), best_model_path)

    print(f"Лучшая модель сохранена: {best_model_path}")

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = calculate_metrics(model, test_loader, device)

    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)

    summary = {
        "model": "faster_rcnn_resnet50_fpn",
        "input_size": 640,
        "epochs": epochs,
        "batch_size": 2,
        "learning_rate": 0.0001,
        "device": str(device),
        "classes": CLASS_NAMES,
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "false_positives": test_metrics["false_positives"],
        "false_negatives": test_metrics["false_negatives"],
        "avg_time_per_image_sec": test_metrics["avg_time_per_image_sec"],
        "model_size_mb": model_size_mb,
    }

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    with open(RESULTS_DIR / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

    print("Итоговые метрики на test:")
    print(json.dumps(summary, ensure_ascii=False, indent=4))
    print(f"Результаты сохранены в: {RESULTS_DIR}")


if __name__ == "__main__":
    train()
    
    
    