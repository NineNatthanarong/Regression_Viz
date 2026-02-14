# 📱 Screen Time Predictor


ณัฏฐณรงค์ เที่ยงจิตต์ 1660901693
โปรเจกต์นี้ **ทำนายเวลาใช้หน้าจอรายวัน (ScreenTime)** โดยใช้ข้อมูลกิจกรรมประจำวัน เช่น จำนวนคาบเรียน, จำนวนก้าวเดิน, จำนวนการแจ้งเตือน 

🌐 **ทดลองใช้งานได้ที่:** [https://regression.delete.codes](https://regression.delete.codes)

---

## 📂 โครงสร้างโปรเจกต์

```
Regression_Viz/
├── main.py                  # สร้างโมเดล, ประเมินผล, สร้างกราฟ
├── TimeScreen.csv           # ข้อมูลกิจกรรม 25 วัน
├── screen_time_model.onnx   # โมเดลที่ export แล้ว
├── charts/                  # กราฟ insight 4 รูป
└── web_app/                 # เว็บแอปสำหรับทำนาย (Flask)
    ├── app.py
    ├── requirements.txt
    ├── model/
    ├── templates/
    └── static/
```

---

## 🧠 โมเดลทำงานยังไง?

1. **รับข้อมูล 5 อย่าง** → จำนวนคาบเรียน, จำนวนกิจกรรม, จำนวนก้าวเดิน, จำนวนแจ้งเตือน, วันในสัปดาห์
2. **แปลงเป็น 10 ฟีเจอร์** → เช่น วันหยุด/ไม่หยุด, เดินมาก/น้อย, อัตราส่วนแจ้งเตือนต่อก้าวเดิน
3. **ปรับสเกล → ทำนายด้วย RidgeCV** → ได้ผลลัพธ์เป็นนาที
4. **Export เป็น ONNX** → ใช้ได้ทุก platform

---

## 🚀 วิธีรันเว็บแอป (local)

```bash
cd web_app
pip install -r requirements.txt
python app.py
```

เปิด http://localhost:5000 แล้วกรอกข้อมูลเพื่อทำนาย

---

## 📊 ตัวอย่างกราฟ Insight

| กราฟ | อธิบาย |
|------|--------|
| Correlation Heatmap | ความสัมพันธ์ระหว่างตัวแปร |
| Actual vs Predicted | เปรียบเทียบค่าจริง vs ค่าทำนาย |
| ScreenTime by Day | เวลาหน้าจอแยกตามวัน |
| Steps vs ScreenTime | ก้าวเดิน vs เวลาหน้าจอ |

---

## 🛠️ เทคโนโลยีที่ใช้

- **Python** — scikit-learn, ONNX, Matplotlib, Seaborn
- **Flask** — เว็บแอปสำหรับทำนาย
- **ONNX Runtime** — รันโมเดลบนเว็บ