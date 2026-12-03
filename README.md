# ระบบจำแนกและคัดแยกเอกสารธุรกิจด้วย CNN
Project CS461 สำหรับช่วยเจ้าหน้าที่คัดแยก PDF หลายฉบับในครั้งเดียว ระบบแปลงหน้าแรกเป็นภาพสี ให้ CNN แนะนำหมวด แล้วบรรจุไฟล์ต้นฉบับลง ZIP แยกโฟลเดอร์ตามผลทำนาย มีโมเดลที่ฝึกแล้วในคลัง จึงเปิดเดโมได้ทันทีหลังติดตั้งไลบรารี

## ติดตั้งและเปิดเดโมบน Windows
ใช้ Python 3.11 แบบ 64 บิต และ Git เปิด PowerShell แล้วรัน

```powershell
git clone https://github.com/Natthapon-1660700020/CS461_-_Automated-Business-Document-Classification-and-Sorting-Using-CNN.git cs461-docs
cd cs461-docs
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

เปิด Local URL ที่ Terminal แสดง (ปกติคือ `http://localhost:8501`) หากดาวน์โหลดโค้ดเป็น ZIP ให้แตกไฟล์แล้วเปิด Terminal ในโฟลเดอร์ที่มี `app.py` และเริ่มที่ขั้นสร้าง environment

1. เลือกไฟล์จาก [demo_pdfs](demo_pdfs/) เช่น `02_purchase_order.pdf` และ `04_receipt.pdf` พร้อมกัน
2. ดูตารางผลทำนาย เลือกหมวดแล้วเปิดภาพหน้าแรกเพื่อตรวจเอกสาร
3. กด **ดาวน์โหลดทั้งหมด** เปิด `sorted_documents.zip` แล้วตรวจไฟล์ต้นฉบับในโฟลเดอร์แต่ละหมวด
4. กด Ctrl+C ใน Terminal เพื่อปิดแอป หากต้องการลอง PDF, JPG หรือ PNG ให้เปิดรุ่นที่รองรับภาพด้วยคำสั่งด้านล่าง

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_preview.py
```

## โค้ดและ Dependencies

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| [app.py](app.py) และ [app_preview.py](app_preview.py) | เว็บ Streamlit สำหรับ PDF และรุ่นที่รับภาพเพิ่ม |
| [best.keras](best.keras) และ [classes.json](classes.json) | โมเดลที่ฝึกแล้วและลำดับชื่อคลาส วางไว้ข้างไฟล์แอป |
| [requirements.txt](requirements.txt) | เวอร์ชัน Streamlit, TensorFlow, PyMuPDF, Pillow และ NumPy ของ environment ที่ใช้ทดสอบเดโม |
| [Training notebook](notebooks/document_classification.ipynb) | โค้ดเตรียมข้อมูล ฝึก CNN ทดลองปรับค่า และประเมินผล พร้อมผลลัพธ์ที่บันทึกจาก Colab |
| [results](results/) | Confusion matrix และผลรายหมวดจาก output ใน notebook |

## ชุดข้อมูลและการฝึก

ทีมใช้ PDF สังเคราะห์จาก [Company Document Dataset v2 บน Hugging Face](https://huggingface.co/datasets/AyoubChLin/Company-document-dataset-v2) เลือก 7 หมวด ได้แก่ invoice, purchase_order, quote, receipt, credit_note, packing_slip และ goods_received_note จากชุด Train / Validation / Test เดิม เลือกหมวดละ 500 / 100 / 100 ฉบับ รวม **3,500 / 700 / 700** ตามลำดับ ไฟล์ใน `demo_pdfs/` เป็นเอกสารสมมติที่สร้างแยกสำหรับลองระบบ

PyMuPDF แปลงหน้าแรกเป็นภาพ RGB แล้วปรับขนาดโดยคงสัดส่วนและเติมขอบขาวเป็น 192 × 192 พิกเซล ชั้นแรกของโมเดลปรับค่าพิกเซลด้วย 1/255 ทีมฝึก CNN จากศูนย์ด้วย Conv2D จำนวน 3 ชั้น (16, 32 และ 64 ฟิลเตอร์) ใช้ Dense 64, dropout 0.25 และ softmax 7 คลาส

หากต้องการฝึกซ้ำ ให้อัปโหลด notebook เข้า Google Colab แล้วรันตามลำดับจากส่วนเตรียมข้อมูล อนุญาตให้ Colab เชื่อม Google Drive ของผู้รันเพื่อเก็บภาพที่เตรียมไว้และ checkpoint สภาพแวดล้อม Colab ใช้ TensorFlow/Keras, NumPy, Pillow, pandas, requests, scikit-learn, matplotlib และ IPython รวมทั้ง `datasets` และ `pymupdf` ที่ติดตั้งในเซลล์ต้น notebook การดึงข้อมูลต้องเชื่อมต่ออินเทอร์เน็ต หากเพียงต้องการอ่านผล ให้เปิด output ที่บันทึกไว้ได้เลย

## ผลการทดลอง

| การตั้งค่า | Validation accuracy |
|---|---:|
| SGD, learning rate 0.01, momentum 0.9 | 72.57% |
| Adam baseline, learning rate 0.001 | 88.57% |
| Adam หลังจูน, learning rate 0.003 | **91.57%** |

โมเดลที่เลือกใช้ batch size 32 และ checkpoint จาก epoch 14 เมื่อวัดบน **ชุด Test 700 ฉบับ** จำแนกถูก **586 ฉบับ (83.71%)** สูงกว่าเป้าหมายของทีมที่ 80% ได้ Macro precision 0.8487, Macro recall 0.8371 และ **Macro F1 0.8348** ตัวเลขชุดนี้วัดจากภาพหน้าแรกของ PDF ในชุดทดสอบ

![Confusion matrix บนชุด Test แถวเป็นประเภทจริง คอลัมน์เป็นประเภทที่ทำนาย](results/confusion_matrix.png)

จากใบแจ้งหนี้จริง 100 ฉบับ โมเดลทายถูก 46 ฉบับ และทายเป็นใบเสนอราคา 52 ฉบับ ส่วนใบเสร็จทายถูกครบ 100 ฉบับ แบบฟอร์มจากแหล่งใหม่อาจให้ผลต่างออกไป ผู้ใช้จึงควรตรวจหมวดที่ระบบแนะนำก่อนนำไฟล์ไปจัดเก็บ ดูค่า precision, recall และ F1 ครบทั้ง 7 หมวดได้ใน [ตารางผลรายหมวด](results/test_by_class.csv)

