# ── Flask Web App สำหรับทำนาย ScreenTime ด้วย ONNX ──────────────
import os
import numpy as np
import onnxruntime as ort
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── โหลด ONNX model ตอน server เริ่ม ────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "screen_time_model.onnx")
session = ort.InferenceSession(MODEL_PATH)
INPUT_NAME = session.get_inputs()[0].name

# ── ค่าคงที่สำหรับ validate input ────────────────────────────────
FIELDS = {
    "Number_of_Class":        {"min": 0, "max": 10,    "default": 1},
    "Number_of_Event":        {"min": 0, "max": 10,    "default": 0},
    "Steps_walk":             {"min": 0, "max": 50000, "default": 4000},
    "Number_of_notification": {"min": 0, "max": 1000,  "default": 150},
    "day_of_week":            {"min": 0, "max": 6,     "default": 0},
}


# ── ตรวจสอบความถูกต้องของข้อมูลจากฟอร์ม ─────────────────────────
def validate_form(form_data):
    """Validate incoming form data and return (values_dict, errors_dict)."""
    values = {}
    errors = {}
    for field, constraints in FIELDS.items():
        raw = form_data.get(field)
        if raw is None or raw == "":
            errors[field] = ["กรุณากรอกข้อมูล"]
            continue
        try:
            val = int(raw)
        except (ValueError, TypeError):
            errors[field] = ["กรุณากรอกตัวเลข"]
            continue
        if val < constraints["min"] or val > constraints["max"]:
            errors[field] = [f"ค่าต้องอยู่ระหว่าง {constraints['min']} - {constraints['max']}"]
            continue
        values[field] = val
    return values, errors


# ── Route หลัก: แสดงฟอร์ม + รับค่าทำนาย ─────────────────────────
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        values, errors = validate_form(request.form)
        if errors:
            return jsonify({"success": False, "errors": errors}), 400

        # เตรียมข้อมูล 5 ฟีเจอร์แล้วทำนายด้วย ONNX
        features = np.array([[
            values["Number_of_Class"],
            values["Number_of_Event"],
            values["Steps_walk"],
            values["Number_of_notification"],
            values["day_of_week"],
        ]], dtype=np.float64)

        result = session.run(None, {INPUT_NAME: features})
        minutes = max(float(result[0][0][0]), 0)
        hours = int(minutes) // 60
        mins = int(minutes) % 60

        return jsonify({
            "success": True,
            "minutes": round(minutes),
            "hours": hours,
            "mins": mins,
            "display": f"{hours}h {mins:02d}m",
        })

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
