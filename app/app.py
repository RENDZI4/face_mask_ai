import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


MODEL_PATH = Path("models/detection/yolov8n_face_mask_best.pt")
HISTORY_PATH = Path("app/history.json")
REPORT_PATH = Path("results/metrics/app_history.xlsx")

CLASS_TRANSLATION = {
    "improper_mask": "Маска надета неправильно",
    "no_mask": "Маска отсутствует",
    "proper_mask": "Маска надета правильно",
}


def load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return []


def save_history(history):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=4)


def save_excel_report(history):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    df.to_excel(REPORT_PATH, index=False)


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.set_page_config(
    page_title="Определение наличия медицинской маски",
    layout="wide"
)

st.title("Система определения наличия медицинской маски на лице")

st.write(
    "Приложение загружает изображение, выполняет детекцию лица/маски, "
    "отображает результат модели, уверенность предсказания и сохраняет историю запусков."
)

if not MODEL_PATH.exists():
    st.error(f"Файл модели не найден: {MODEL_PATH}")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader(
    "Загрузите изображение с лицом",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    results = model.predict(image, conf=0.25)
    result = results[0]

    annotated_image = result.plot()[:, :, ::-1]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Исходное изображение")
        st.image(image, width=380)

    with col2:
        st.subheader("Результат модели")
        st.image(annotated_image, width=380)

    detections = []

    if result.boxes is not None and len(result.boxes) > 0:
        st.subheader("Найденные объекты")

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            class_ru = CLASS_TRANSLATION.get(class_name, class_name)

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class": class_name,
                "class_ru": class_ru,
                "confidence": round(confidence, 4),
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            })

            st.write(
                f"**{class_ru}** "
                f"(`{class_name}`), уверенность: **{confidence:.2f}**"
            )
    else:
        st.warning("Объекты не обнаружены.")

    history = load_history()

    history_item = {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": uploaded_file.name,
        "detections_count": len(detections),
        "detections": detections
    }

    history.append(history_item)
    save_history(history)
    save_excel_report(history)

    st.success("Результат сохранён в историю запусков.")

    st.subheader("Краткая статистика")
    st.write(f"Всего запусков приложения: **{len(history)}**")
    st.write(f"Количество объектов на текущем изображении: **{len(detections)}**")

    if detections:
        df_current = pd.DataFrame(detections)
        st.dataframe(df_current, use_container_width=True)

st.divider()

st.subheader("История запусков")

history = load_history()

if history:
    history_table = []

    for item in history:
        if item["detections"]:
            for detection in item["detections"]:
                history_table.append({
                    "Дата и время": item["datetime"],
                    "Файл": item["filename"],
                    "Класс": detection["class_ru"],
                    "Confidence": detection["confidence"],
                })
        else:
            history_table.append({
                "Дата и время": item["datetime"],
                "Файл": item["filename"],
                "Класс": "Объекты не обнаружены",
                "Confidence": None,
            })

    st.dataframe(pd.DataFrame(history_table), use_container_width=True)

    st.write(f"JSON-история сохранена в: `{HISTORY_PATH}`")
    st.write(f"Excel-отчёт сохранён в: `{REPORT_PATH}`")
else:
    st.info("История запусков пока пустая.")
    
    
    