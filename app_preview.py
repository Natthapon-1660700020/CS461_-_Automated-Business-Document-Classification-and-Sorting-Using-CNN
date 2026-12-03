import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.keras"
CLASSES_PATH = BASE_DIR / "classes.json"

st.set_page_config(page_title="Document Sorter")
st.title("ระบบคัดแยกเอกสารธุรกิจ")
st.caption("อัปโหลด PDF, JPG หรือ PNG เพื่อดูหมวดที่โมเดลแนะนำ")


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH, compile=False)


def open_document(file_bytes, extension):
    if extension == ".pdf":
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
            if pdf.needs_pass or len(pdf) == 0:
                raise ValueError("เปิดหน้าแรกของ PDF ไม่ได้")

            page = pdf[0].get_pixmap(colorspace=pymupdf.csRGB)
            return Image.frombytes("RGB", (page.width, page.height), page.samples)

    with Image.open(io.BytesIO(file_bytes)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


@st.cache_data(show_spinner=False)
def classify_document(file_bytes, extension):
    image = open_document(file_bytes, extension)

    # เตรียมภาพขนาดเดียวกับที่ใช้เทรน
    prepared = ImageOps.pad(image, (192, 192), color="white")
    batch = np.expand_dims(np.asarray(prepared), axis=0)
    scores = load_model().predict(batch, verbose=0)[0]

    preview = io.BytesIO()
    image.save(preview, format="PNG")
    return int(np.argmax(scores)), preview.getvalue()


def make_zip(documents):
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        used_paths = set()

        for document in documents:
            name = Path(document["filename"]).name
            category = document["category"]
            archive_path = f"{category}/{name}"
            copy_number = 2

            while archive_path in used_paths:
                file = Path(name)
                unique_name = f"{file.stem}_{copy_number}{file.suffix}"
                archive_path = f"{category}/{unique_name}"
                copy_number += 1

            archive.writestr(archive_path, document["file_bytes"])
            used_paths.add(archive_path)

    return buffer.getvalue()


if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    st.error("วาง best.keras และ classes.json ไว้ในโฟลเดอร์เดียวกับไฟล์แอป")
    st.stop()

try:
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    model = load_model()
except Exception as error:
    st.error(f"โหลดโมเดลหรือไฟล์ชื่อหมวดไม่ได้: {error}")
    st.stop()

if len(classes) != model.output_shape[-1]:
    st.error("จำนวนคลาสใน classes.json ไม่ตรงกับโมเดล")
    st.stop()

uploads = st.file_uploader(
    "เลือกไฟล์ PDF หรือรูปภาพ",
    type=["pdf", "jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not uploads:
    st.stop()

documents = []

with st.spinner("กำลังจำแนกเอกสาร..."):
    for upload in uploads:
        file_bytes = upload.getvalue()
        extension = Path(upload.name).suffix.lower()

        try:
            class_id, preview = classify_document(file_bytes, extension)
        except (ValueError, RuntimeError, OSError) as error:
            st.warning(f"ข้ามไฟล์ {upload.name}: {error}")
            continue

        documents.append({
            "filename": upload.name,
            "category": classes[class_id],
            "file_bytes": file_bytes,
            "preview": preview,
        })

if not documents:
    st.stop()

st.table([
    {"ชื่อไฟล์": doc["filename"], "หมวดที่โมเดลแนะนำ": doc["category"]}
    for doc in documents
])

categories = sorted({doc["category"] for doc in documents})
category = st.selectbox("ดูตัวอย่างเอกสารตามหมวด", categories)
matches = [doc for doc in documents if doc["category"] == category]

preview_index = st.selectbox(
    "เลือกเอกสาร",
    range(len(matches)),
    format_func=lambda index: matches[index]["filename"],
)
st.image(matches[preview_index]["preview"], width=360)

selected = st.multiselect(
    "เลือกหมวดสำหรับดาวน์โหลด",
    categories,
    default=[category],
)
selected_docs = [doc for doc in documents if doc["category"] in selected]

if selected_docs:
    st.download_button(
        "ดาวน์โหลดหมวดที่เลือก",
        make_zip(selected_docs),
        file_name="selected_documents.zip",
        mime="application/zip",
    )

st.download_button(
    "ดาวน์โหลดทั้งหมด",
    make_zip(documents),
    file_name="sorted_documents.zip",
    mime="application/zip",
)

st.code(
    "\n".join(f"{doc['filename']}\t{doc['category']}" for doc in documents),
    language=None,
)