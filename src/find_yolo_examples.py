from pathlib import Path
import csv
import shutil

import cv2
from ultralytics import YOLO


DATASET_DIR = Path("data/detection/face_mask_roboflow")
IMAGES_DIR = DATASET_DIR / "test" / "images"
LABELS_DIR = DATASET_DIR / "test" / "labels"

MODEL_PATH = Path("models/detection/yolov8n_face_mask_best.pt")

OUTPUT_DIR = Path("results/examples")
SUCCESS_DIR = Path("results/examples_success")
ERROR_DIR = Path("results/examples_errors")
SUMMARY_PATH = Path("results/metrics/yolo_examples_summary.csv")

CLASS_NAMES = ["improper_mask", "no_mask", "proper_mask"]

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
NEEDED_SUCCESS = 3
NEEDED_ERRORS = 3


def yolo_to_xyxy(label_line, image_width, image_height):
    parts = label_line.strip().split()
    class_id = int(parts[0])
    x_center = float(parts[1]) * image_width
    y_center = float(parts[2]) * image_height
    width = float(parts[3]) * image_width
    height = float(parts[4]) * image_height

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return class_id, [x1, y1, x2, y2]


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union_area = area_a + area_b - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def load_ground_truth(label_path, image_width, image_height):
    if not label_path.exists():
        return []

    objects = []

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                class_id, box = yolo_to_xyxy(line, image_width, image_height)
                objects.append({
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "box": box
                })

    return objects


def evaluate_image(ground_truth, predictions):
    matched_gt = set()
    matched_pred = set()

    for pred_index, pred in enumerate(predictions):
        best_iou = 0
        best_gt_index = None

        for gt_index, gt in enumerate(ground_truth):
            if gt_index in matched_gt:
                continue

            if pred["class_id"] != gt["class_id"]:
                continue

            iou = calculate_iou(pred["box"], gt["box"])

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= IOU_THRESHOLD:
            matched_gt.add(best_gt_index)
            matched_pred.add(pred_index)

    true_positive = len(matched_gt)
    false_negative = len(ground_truth) - true_positive
    false_positive = len(predictions) - len(matched_pred)

    is_success = (
        len(ground_truth) > 0
        and true_positive == len(ground_truth)
        and false_positive == 0
        and false_negative == 0
    )

    return is_success, true_positive, false_positive, false_negative


def main():
    SUCCESS_DIR.mkdir(parents=True, exist_ok=True)
    ERROR_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    image_paths = sorted(
        list(IMAGES_DIR.glob("*.jpg"))
        + list(IMAGES_DIR.glob("*.jpeg"))
        + list(IMAGES_DIR.glob("*.png"))
    )

    success_count = 0
    error_count = 0
    rows = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        image_height, image_width = image.shape[:2]

        label_path = LABELS_DIR / f"{image_path.stem}.txt"
        ground_truth = load_ground_truth(label_path, image_width, image_height)

        results = model.predict(
            source=str(image_path),
            conf=CONF_THRESHOLD,
            verbose=False
        )

        result = results[0]
        predictions = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                predictions.append({
                    "class_id": class_id,
                    "class_name": model.names[class_id],
                    "confidence": confidence,
                    "box": [x1, y1, x2, y2]
                })

        is_success, tp, fp, fn = evaluate_image(ground_truth, predictions)

        gt_classes = ", ".join([obj["class_name"] for obj in ground_truth])
        pred_classes = ", ".join(
            [f'{obj["class_name"]} ({obj["confidence"]:.2f})' for obj in predictions]
        )

        if is_success and success_count < NEEDED_SUCCESS:
            success_count += 1
            output_name = f"success_{success_count}_{image_path.name}"
            output_path = SUCCESS_DIR / output_name
            annotated = result.plot()
            cv2.imwrite(str(output_path), annotated)

            rows.append({
                "type": "success",
                "file": image_path.name,
                "ground_truth": gt_classes,
                "prediction": pred_classes,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "saved_to": str(output_path)
            })

        elif (not is_success) and error_count < NEEDED_ERRORS:
            error_count += 1
            output_name = f"error_{error_count}_{image_path.name}"
            output_path = ERROR_DIR / output_name
            annotated = result.plot()
            cv2.imwrite(str(output_path), annotated)

            rows.append({
                "type": "error",
                "file": image_path.name,
                "ground_truth": gt_classes,
                "prediction": pred_classes,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "saved_to": str(output_path)
            })

        if success_count >= NEEDED_SUCCESS and error_count >= NEEDED_ERRORS:
            break

    with open(SUMMARY_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "type",
                "file",
                "ground_truth",
                "prediction",
                "tp",
                "fp",
                "fn",
                "saved_to"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Готово.")
    print(f"Удачные примеры: {success_count}")
    print(f"Ошибочные примеры: {error_count}")
    print(f"Папка с удачными примерами: {SUCCESS_DIR}")
    print(f"Папка с ошибочными примерами: {ERROR_DIR}")
    print(f"Сводная таблица: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
    
    
    