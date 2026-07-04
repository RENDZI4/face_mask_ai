from pathlib import Path
from PIL import Image
import yaml


DETECTION_DIR = Path("data/detection/face_mask_roboflow")
OUTPUT_DIR = Path("data/classification")
MARGIN = 0.10


def load_class_names():
    with open(DETECTION_DIR / "data.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["names"]


def yolo_to_box(line, img_w, img_h):
    parts = line.strip().split()
    class_id = int(parts[0])
    x_center = float(parts[1]) * img_w
    y_center = float(parts[2]) * img_h
    width = float(parts[3]) * img_w
    height = float(parts[4]) * img_h

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    margin_x = width * MARGIN
    margin_y = height * MARGIN

    x1 = max(0, int(x1 - margin_x))
    y1 = max(0, int(y1 - margin_y))
    x2 = min(img_w, int(x2 + margin_x))
    y2 = min(img_h, int(y2 + margin_y))

    return class_id, x1, y1, x2, y2


def process_split(split_name, class_names):
    images_dir = DETECTION_DIR / split_name / "images"
    labels_dir = DETECTION_DIR / split_name / "labels"

    if not images_dir.exists():
        print(f"Папка не найдена: {images_dir}")
        return

    image_paths = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png"))

    saved_count = 0

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        with open(label_path, "r", encoding="utf-8") as f:
            lines = [line for line in f.readlines() if line.strip()]

        for index, line in enumerate(lines):
            class_id, x1, y1, x2, y2 = yolo_to_box(line, img_w, img_h)
            class_name = class_names[class_id]

            crop = image.crop((x1, y1, x2, y2))

            save_dir = OUTPUT_DIR / split_name / class_name
            save_dir.mkdir(parents=True, exist_ok=True)

            save_path = save_dir / f"{image_path.stem}_{index}.jpg"
            crop.save(save_path, quality=95)

            saved_count += 1

    print(f"{split_name}: сохранено объектов для классификации: {saved_count}")


def main():
    class_names = load_class_names()
    print("Классы:", class_names)

    for split in ["train", "valid", "test"]:
        process_split(split, class_names)

    print("Готово. Датасет для классификации создан в папке:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
    
    
    