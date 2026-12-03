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
st.caption("อัปโหลด PDF เพื่อดูหมวดที่โมเดลแนะนำจากหน้าแรก")


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_data(show_spinner=False)
def classify_pdf(pdf_bytes):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if pdf.needs_pass or len(pdf) == 0:
            raise ValueError("เปิดหน้าแรกของ PDF ไม่ได้")

        page = pdf[0].get_pixmap(colorspace=pymupdf.csRGB)
        image = Image.frombytes("RGB", (page.width, page.height), page.samples)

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
            path = f"{category}/{name}"
            suffix = 2

            while path in used_paths:
                path = f"{category}/{Path(name).stem}_{suffix}.pdf"
                suffix += 1

            archive.writestr(path, document["pdf"])
            used_paths.add(path)

    return buffer.getvalue()


if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    st.error("วาง best.keras และ classes.json ไว้ในโฟลเดอร์เดียวกับ app.py")
    st.stop()

classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))

try:
    model = load_model()
except Exception as error:
    st.error(f"เปิดไฟล์โมเดลไม่ได้: {error}")
    st.stop()

if len(classes) != model.output_shape[-1]:
    st.error("จำนวนคลาสใน classes.json ไม่ตรงกับโมเดล")
    st.stop()

uploads = st.file_uploader(
    "เลือกไฟล์ PDF",
    type=["pdf"],
    accept_multiple_files=True,
)

if not uploads:
    st.stop()

documents = []

with st.spinner("กำลังจำแนกเอกสาร..."):
    for upload in uploads:
        pdf_bytes = upload.getvalue()

        try:
            class_id, preview = classify_pdf(pdf_bytes)
        except (ValueError, RuntimeError) as error:
            st.warning(f"ข้ามไฟล์ {upload.name}: {error}")
            continue

        documents.append({
            "filename": upload.name,
            "category": classes[class_id],
            "pdf": pdf_bytes,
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

selected = st.multiselect("เลือกหมวดสำหรับดาวน์โหลด", categories, default=[category])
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