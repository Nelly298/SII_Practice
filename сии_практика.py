import os, json, uuid, datetime
import streamlit as st
import pandas as pd
import numpy as np
import cv2
from ultralytics import YOLO
import streamlit as st

st.set_page_config(
    page_title="Автоматизация учёта в кофейне",
    page_icon="☕",
    layout="wide"
)
st.markdown("""
<style>
/* Кнопка "Browse files" → "Выбрать файл" */
div[data-testid="stFileUploader"] button {
    font-size: 0;
}
div[data-testid="stFileUploader"] button::after {
    content: "Выбрать файл";
    font-size: 14px;
}

/* "Drag and drop file here" → "Перетащите файл сюда" */
div[data-testid="stFileUploaderDropzone"] p {
    font-size: 0;
}
div[data-testid="stFileUploaderDropzone"] p::before {
    content: "Перетащите файл сюда";
    font-size: 14px;
    color: rgba(49, 51, 63, 0.6);
}
</style>
""", unsafe_allow_html=True)


LABEL_MAP = {
    "cup": "Стакан",
    "mug": "Кружка",
}
ALLOWED_CLASSES = set(LABEL_MAP.keys())


UPLOAD_DIR = "uploads"
RESULT_DIR = "results"
HISTORY_FILE = "history.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")  # предобученная модель (COCO)

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_history(records):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

def detect_on_image(model, image_bgr):
    res = model.predict(image_bgr, conf=0.25, verbose=False)[0]
    annotated = res.plot()

    names = res.names
    counts = {}

    # если YOLO ничего не нашёл — сразу вернуть
    if res.boxes is None or res.boxes.cls is None:
        return annotated, counts

    # рисуем боксы + считаем
    for box, cls_id, conf in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
        eng_name = names[int(cls_id)]

        # фильтр: считаем только разрешённые классы
        if eng_name not in ALLOWED_CLASSES:
            continue

        # подпись на картинке
        label = f"{eng_name} {float(conf):.2f}"

        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        # подсчёт в интерфейсе
        rus_name = LABEL_MAP.get(eng_name, eng_name)
        counts[rus_name] = counts.get(rus_name, 0) + 1

    return annotated, counts







def process_video(model, video_path, out_path, max_frames=300):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    max_counts = {}   
    frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frames += 1
        annotated, counts = detect_on_image(model, frame)
        out.write(annotated)

        # обновляем максимум по каждому классу
        for k, v in counts.items():
            max_counts[k] = max(max_counts.get(k, 0), v)

        if frames >= max_frames:
            break

    cap.release()
    out.release()
    return max_counts, frames


st.title("Автоматизация учета в кофейне: подсчет стаканов/кружек (YOLOv8)")

model = load_model()

mode = st.radio("Режим:", ["Изображение", "Видео"])

uploaded = st.file_uploader(
    "Загрузить файл",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "mpeg4"],
    help="Перетащите файл сюда или нажмите «Выбрать файл»"
)


if uploaded:
    uid = str(uuid.uuid4())[:8]
    ts = datetime.datetime.now().isoformat(timespec="seconds")

    in_path = os.path.join(UPLOAD_DIR, f"{uid}_{uploaded.name}")
    with open(in_path, "wb") as f:
        f.write(uploaded.getbuffer())

    st.success(f"Файл загружен: {uploaded.name}")

    if st.button("Запустить обработку"):
        history = load_history()
        record = {
            "id": uid,
            "timestamp": ts,
            "mode": mode,
            "input_file": uploaded.name,
            "counts": {},
            "result_file": ""
        }

        if mode == "Изображение":
            # читаем картинку
            file_bytes = uploaded.getvalue()
            nparr = np.frombuffer(file_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            annotated, counts = detect_on_image(model, img)
            out_path = os.path.join(RESULT_DIR, f"{uid}_result.jpg")
            cv2.imwrite(out_path, annotated)

            record["counts"] = counts
            record["result_file"] = out_path

            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Результат детектирования")
            st.subheader("Подсчёт объектов")

            for name, count in counts.items():
                st.write(f"**{name}** — {count}")


        else:
            out_path = os.path.join(RESULT_DIR, f"{uid}_result.mp4")
            counts, frames = process_video(model, in_path, out_path, max_frames=300)

            record["counts"] = counts
            record["result_file"] = out_path
            record["frames_processed"] = frames

            st.video(out_path)
            st.subheader("Подсчёт объектов")

            for name, count in counts.items():
                st.write(f"**{name}** — {count}")


        history.append(record)
        save_history(history)
        st.success("Готово! Запрос сохранен в историю.")

st.divider()
st.subheader("История запросов")

history = load_history()
if history:
    # разворачиваем в таблицу
    rows = []
    for r in history:
        flat = {
            "id": r.get("id"),
            "timestamp": r.get("timestamp"),
            "mode": r.get("mode"),
            "input_file": r.get("input_file"),
            "result_file": r.get("result_file"),
        }
        # добавим counts как отдельные колонки
        for k, v in (r.get("counts") or {}).items():
            flat[f"count_{k}"] = v
        rows.append(flat)

    df = pd.DataFrame(rows).fillna(0)
    df = pd.DataFrame(rows).fillna(0)
    # оставляем только нужные столбцы (если каких-то нет — просто пропустим)
    keep_cols = ["id", "timestamp", "mode", "input_file", "result_file", "count_Стакан"]
    df = df[[c for c in keep_cols if c in df.columns]]


    df = df.rename(columns={
        "id": "ID",
        "timestamp": "Дата и время",
        "mode": "Режим",
        "input_file": "Входной файл",
        "result_file": "Файл результата"
    })

    st.dataframe(df, use_container_width=True)

    # экспорт Excel
    excel_path = "report.xlsx"
    if st.button("Сгенерировать отчет Excel"):
        df.to_excel(excel_path, index=False)
        with open(excel_path, "rb") as f:
            st.download_button("Скачать report.xlsx", data=f, file_name="report.xlsx")
else:
    st.info("История пока пустая.")
