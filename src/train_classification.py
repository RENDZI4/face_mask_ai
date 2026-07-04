import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from PIL import ImageFile
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True


DATA_DIR = Path("data/classification")
MODELS_DIR = Path("models/classification")
RESULTS_DIR = Path("results/classification")


def build_model(model_name: str, num_classes: int):
    if model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    
    elif model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    return model


def get_dataloaders(batch_size: int, input_size: int):
    train_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
    valid_dataset = datasets.ImageFolder(DATA_DIR / "valid", transform=eval_transforms)
    test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=eval_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, valid_loader, test_loader, train_dataset.classes


def evaluate(model, data_loader, device):
    model.eval()
    y_true = []
    y_pred = []

    start_time = time.time()

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    total_time = time.time() - start_time
    avg_time_per_image = total_time / len(data_loader.dataset)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_time_per_image": avg_time_per_image,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def save_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_results_dir = RESULTS_DIR / args.model
    model_results_dir.mkdir(parents=True, exist_ok=True)

    train_loader, valid_loader, test_loader, class_names = get_dataloaders(
        batch_size=args.batch_size,
        input_size=args.input_size
    )

    print("Классы:", class_names)

    model = build_model(args.model, num_classes=len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    best_f1 = 0.0
    best_model_path = MODELS_DIR / f"{args.model}_best.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        valid_metrics = evaluate(model, valid_loader, device)
        epoch_loss = running_loss / len(train_loader)

        row = {
            "epoch": epoch,
            "train_loss": epoch_loss,
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_precision": valid_metrics["precision"],
            "valid_recall": valid_metrics["recall"],
            "valid_f1": valid_metrics["f1"],
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"loss={epoch_loss:.4f} | "
            f"val_acc={valid_metrics['accuracy']:.4f} | "
            f"val_f1={valid_metrics['f1']:.4f}"
        )

        if valid_metrics["f1"] > best_f1:
            best_f1 = valid_metrics["f1"]
            torch.save(model.state_dict(), best_model_path)

    print(f"Лучшая модель сохранена: {best_model_path}")

    # Загружаем лучшую модель и оцениваем на test
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)

    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)

    summary = {
        "model": args.model,
        "input_size": args.input_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": str(device),
        "classes": class_names,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "avg_time_per_image_sec": test_metrics["avg_time_per_image"],
        "model_size_mb": model_size_mb,
    }

    pd.DataFrame(history).to_csv(model_results_dir / "history.csv", index=False)

    with open(model_results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    save_confusion_matrix(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        class_names,
        model_results_dir / "confusion_matrix.png"
    )

    print("Итоговые метрики на test:")
    print(json.dumps(summary, ensure_ascii=False, indent=4))
    print(f"Результаты сохранены в: {model_results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["mobilenet_v2", "mobilenet_v3_small", "resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()

    train(args)
    
    
    