import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(".")
OUTPUT_DIR = Path("results/metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_file_size_mb(path):
    path = Path(path)
    if not path.exists():
        return None
    return path.stat().st_size / (1024 * 1024)


def load_yolo_metrics():
    results_csv = Path("runs/detect/runs/yolov8n_face_mask/results.csv")
    model_path = Path("models/detection/yolov8n_face_mask_best.pt")

    df = pd.read_csv(results_csv)
    df.columns = [col.strip() for col in df.columns]
    last = df.iloc[-1]

    return {
        "Модель": "YOLOv8n",
        "Тип задачи": "Детекция",
        "Input size": "640x640",
        "Эпохи": 30,
        "Batch size": 8,
        "Learning rate": "auto",
        "Основная метрика": f"mAP50 = {last['metrics/mAP50(B)']:.4f}",
        "Precision": last["metrics/precision(B)"],
        "Recall": last["metrics/recall(B)"],
        "F1 / mAP50-95": last["metrics/mAP50-95(B)"],
        "Время на изображение, сек": 0.0025,
        "Размер модели, МБ": get_file_size_mb(model_path),
        "Комментарий": "Быстрый одностадийный детектор, удобен для демонстрационного приложения.",
    }


def load_classification_metrics(model_name, display_name):
    metrics_path = Path(f"results/classification/{model_name}/metrics.json")
    model_path = Path(f"models/classification/{model_name}_best.pth")

    data = read_json(metrics_path)

    return {
        "Модель": display_name,
        "Тип задачи": "Классификация",
        "Input size": f"{data['input_size']}x{data['input_size']}",
        "Эпохи": data["epochs"],
        "Batch size": data["batch_size"],
        "Learning rate": data["learning_rate"],
        "Основная метрика": f"F1 = {data['test_f1']:.4f}",
        "Precision": data["test_precision"],
        "Recall": data["test_recall"],
        "F1 / mAP50-95": data["test_f1"],
        "Время на изображение, сек": data["avg_time_per_image_sec"],
        "Размер модели, МБ": data["model_size_mb"],
        "Комментарий": "Классификатор вырезанных областей лиц.",
    }


def load_faster_rcnn_metrics():
    metrics_path = Path("results/detection/faster_rcnn/metrics.json")
    model_path = Path("models/detection/faster_rcnn_resnet50_fpn_best.pth")

    data = read_json(metrics_path)

    return {
        "Модель": "Faster R-CNN ResNet50-FPN",
        "Тип задачи": "Детекция",
        "Input size": f"{data['input_size']}x{data['input_size']}",
        "Эпохи": data["epochs"],
        "Batch size": data["batch_size"],
        "Learning rate": data["learning_rate"],
        "Основная метрика": f"F1 = {data['test_f1']:.4f}",
        "Precision": data["test_precision"],
        "Recall": data["test_recall"],
        "F1 / mAP50-95": data["test_f1"],
        "Время на изображение, сек": data["avg_time_per_image_sec"],
        "Размер модели, МБ": data["model_size_mb"],
        "Комментарий": (
            f"Двухстадийный детектор. FP={data['false_positives']}, "
            f"FN={data['false_negatives']}."
        ),
    }


def main():
    rows = [
        load_yolo_metrics(),
        load_faster_rcnn_metrics(),
        load_classification_metrics("mobilenet_v3_small", "MobileNetV3-Small"),
        load_classification_metrics("resnet50", "ResNet-50"),
        load_classification_metrics("efficientnet_b0", "EfficientNet-B0"),
    ]

    df = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "model_comparison.csv"
    xlsx_path = OUTPUT_DIR / "model_comparison.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Сравнение моделей")

        worksheet = writer.sheets["Сравнение моделей"]

        for column_cells in worksheet.columns:
            max_length = 0
            column_letter = column_cells[0].column_letter

            for cell in column_cells:
                value = str(cell.value) if cell.value is not None else ""
                max_length = max(max_length, len(value))

            worksheet.column_dimensions[column_letter].width = min(max_length + 2, 45)

    print("Таблица сравнения создана:")
    print(csv_path)
    print(xlsx_path)

    print("\nСравнение моделей:")
    print(df)


if __name__ == "__main__":
    main()
    
    
    