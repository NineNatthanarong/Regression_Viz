# ทำนายเวลาหน้าจอรายวัน (นาที) จาก 5 ฟีเจอร์ดิบ
# Input: Number_of_Class, Number_of_Event, Steps_walk, Number_of_notification, day_of_week
# Output: ScreenTime (นาที) → Export เป็น ONNX สำหรับ deploy

# ── Import ──────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import BaseEstimator, TransformerMixin
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import os
import shutil
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ── ตั้งค่าฟอนต์ภาษาไทย ────────────────────────────────────────
_thai_font_candidates = [
    os.path.expanduser("~/Library/Fonts/THSarabun.ttf"),
    os.path.expanduser("~/Library/Fonts/THSarabun Bold.ttf"),
    "/System/Library/Fonts/Supplemental/Thonburi.ttc",
    "/System/Library/Fonts/Supplemental/Sathu.ttf",
]
_thai_font_name = None
for _fp in _thai_font_candidates:
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
        prop = fm.FontProperties(fname=_fp)
        _thai_font_name = prop.get_name()
        break

if _thai_font_name:
    plt.rcParams["font.family"] = _thai_font_name

# ── ชื่อฟีเจอร์ดิบ 5 ตัว ────────────────────────────────────────
RAW_FEATURES = [
    "Number_of_Class",
    "Number_of_Event",
    "Steps_walk",
    "Number_of_notification",
    "day_of_week",
]


# ── โหลด CSV และแปลง ScreenTime เป็นนาที ────────────────────────
def load_and_parse(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)

    def hhmm_to_minutes(t: str) -> float:
        parts = str(t).split(":")
        return int(parts[0]) * 60 + int(parts[1])

    df["ScreenTime_min"] = df["ScreenTime"].apply(hhmm_to_minutes)
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%y")
    df["day_of_week"] = df["Date"].dt.dayofweek
    return df


# ── Feature Engineering: แปลง 5 ฟีเจอร์ดิบ → 10 ฟีเจอร์ ────────
class FeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self):
        self.median_steps_ = None

    def fit(self, X, y=None):
        steps = X.iloc[:, 2].values if isinstance(X, pd.DataFrame) else X[:, 2]
        self.median_steps_ = float(np.median(steps))
        return self

    def transform(self, X, y=None):
        X = X.values.astype(np.float64) if isinstance(X, pd.DataFrame) else np.array(X, dtype=np.float64)

        n_class, n_event, steps, notif, dow = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]

        # สร้างฟีเจอร์เพิ่ม 5 ตัว
        is_weekend    = (dow >= 5).astype(np.float64)
        is_class_day  = (n_class > 0).astype(np.float64)
        class_event   = n_class + n_event
        steps_per_not = steps / np.maximum(notif, 1.0)
        is_high_act   = (steps > self.median_steps_).astype(np.float64)

        return np.column_stack([X, is_weekend, is_class_day, class_event, steps_per_not, is_high_act])

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "Number_of_Class", "Number_of_Event", "Steps_walk",
            "Number_of_notification", "day_of_week",
            "is_weekend", "is_class_day", "class_event_total",
            "steps_per_notification", "is_high_activity",
        ])


# ── ลงทะเบียน ONNX converter สำหรับ FeatureEngineer ─────────────
def _register_feature_engineer_onnx():
    from skl2onnx import update_registered_converter
    from skl2onnx.common.data_types import DoubleTensorType
    from onnx import TensorProto

    def _shape_calculator(operator):
        N = operator.inputs[0].type.shape[0]
        operator.outputs[0].type = DoubleTensorType(shape=[N, 10])

    def _converter(scope, operator, container):
        fe = operator.raw_operator
        opv = container.target_opset
        inp = operator.inputs[0].full_name
        out = operator.outputs[0].full_name

        # เพิ่มค่าคงที่ลง graph
        def add_const(name, value, dtype=TensorProto.DOUBLE):
            n = scope.get_unique_variable_name(name)
            container.add_initializer(n, dtype, list(np.array(value).shape), list(np.array(value).flatten()))
            return n

        # index สำหรับดึงแต่ละ column
        idx = [add_const(f"idx_{i}", np.array([i], dtype=np.int64), TensorProto.INT64) for i in range(5)]

        # ค่าคงที่สำหรับเปรียบเทียบ
        c_4half  = add_const("c_4half", np.array([[4.5]]))
        c_zero   = add_const("c_zero", np.array([[0.0]]))
        c_one    = add_const("c_one", np.array([[1.0]]))
        c_median = add_const("c_median", np.array([[fe.median_steps_]]))

        # ดึงแต่ละ column
        cols = [scope.get_unique_variable_name(f"col{i}") for i in range(5)]
        for i in range(5):
            container.add_node("Gather", [inp, idx[i]], cols[i], axis=1, op_version=opv)

        # คำนวณฟีเจอร์ใหม่ทั้ง 5 ตัว
        wk_bool = scope.get_unique_variable_name("wk_bool")
        wk_out  = scope.get_unique_variable_name("wk_out")
        container.add_node("Greater", [cols[4], c_4half], wk_bool, op_version=opv)
        container.add_node("Cast", [wk_bool], wk_out, to=TensorProto.DOUBLE, op_version=opv)

        cd_bool = scope.get_unique_variable_name("cd_bool")
        cd_out  = scope.get_unique_variable_name("cd_out")
        container.add_node("Greater", [cols[0], c_zero], cd_bool, op_version=opv)
        container.add_node("Cast", [cd_bool], cd_out, to=TensorProto.DOUBLE, op_version=opv)

        ce_out = scope.get_unique_variable_name("ce_out")
        container.add_node("Add", [cols[0], cols[1]], ce_out, op_version=opv)

        nc = scope.get_unique_variable_name("nc")
        spn_out = scope.get_unique_variable_name("spn_out")
        container.add_node("Max", [cols[3], c_one], nc, op_version=opv)
        container.add_node("Div", [cols[2], nc], spn_out, op_version=opv)

        ha_bool = scope.get_unique_variable_name("ha_bool")
        ha_out  = scope.get_unique_variable_name("ha_out")
        container.add_node("Greater", [cols[2], c_median], ha_bool, op_version=opv)
        container.add_node("Cast", [ha_bool], ha_out, to=TensorProto.DOUBLE, op_version=opv)

        # รวมทุก column เป็น output (10 columns)
        container.add_node("Concat", [*cols, wk_out, cd_out, ce_out, spn_out, ha_out], out, axis=1, op_version=opv)

    update_registered_converter(FeatureEngineer, "CustomFeatureEngineer", _shape_calculator, _converter)


# ── สร้าง Pipeline: FeatureEngineer → Scaler → RidgeCV ──────────
def build_pipeline() -> Pipeline:
    return Pipeline([
        ("feature_engineer", FeatureEngineer()),
        ("scaler", StandardScaler()),
        ("regressor", RidgeCV(alphas=np.logspace(-1, 3, 50), cv=None, scoring="neg_mean_squared_error")),
    ])


# ── ประเมินด้วย Leave-One-Out Cross-Validation ──────────────────
def evaluate_loocv(X, y):
    loo = LeaveOneOut()
    y_pred = np.zeros(len(y))

    for tr, te in loo.split(X):
        p = build_pipeline()
        p.fit(X[tr], y[tr])
        y_pred[te] = np.maximum(p.predict(X[te]), 0)

    r2   = r2_score(y, y_pred)
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    print("=" * 60)
    print("  LEAVE-ONE-OUT CROSS-VALIDATION")
    print("=" * 60)
    print(f"  R²   : {r2:.4f}")
    print(f"  MAE  : {mae:.2f} นาที ({mae/60:.1f} ชั่วโมง)")
    print(f"  RMSE : {rmse:.2f} นาที ({rmse/60:.1f} ชั่วโมง)\n")
    return r2, mae, rmse


# ── แสดง EDA: สถิติเบื้องต้นและ correlation ──────────────────────
def print_eda(df, target):
    cols = RAW_FEATURES
    print("=" * 60)
    print("  EDA — วิเคราะห์ข้อมูลเบื้องต้น")
    print("=" * 60)
    print(f"\n  จำนวนข้อมูล: {df.shape[0]} แถว")
    print(f"  ฟีเจอร์ดิบ: {cols}\n")

    print("── สถิติเชิงพรรณนา ────────────────────────────────────────")
    print(df[cols + [target]].describe().round(2).to_string())

    print("\n── Correlation กับ ScreenTime ───────────────────────────────")
    corr = df[cols + [target]].corr()[target].drop(target).sort_values()
    for feat, val in corr.items():
        bar = "█" * int(abs(val) * 30) + "░" * (30 - int(abs(val) * 30))
        print(f"  {feat:<28s} {'+'if val>0 else '-'}{abs(val):.3f}  {bar}")
    print()


# ── แสดงค่าสัมประสิทธิ์ของโมเดล (Standardized Coefficients) ─────
def print_model_insights(pipeline):
    fe    = pipeline.named_steps["feature_engineer"]
    scaler = pipeline.named_steps["scaler"]
    ridge = pipeline.named_steps["regressor"]
    names = fe.get_feature_names_out()
    coefs = ridge.coef_

    print("=" * 60)
    print("  สัมประสิทธิ์มาตรฐาน (Standardized — เรียงตามความสำคัญ)")
    print("  ℹ️  ค่า coef เทียบกันได้: ผลกระทบต่อ 1 SD ของแต่ละฟีเจอร์")
    print("=" * 60)

    pairs = sorted(zip(names, coefs), key=lambda x: abs(x[1]), reverse=True)
    mx = max(abs(c) for _, c in pairs)

    for name, coef in pairs:
        bar = "█" * int(abs(coef) / mx * 25)
        print(f"  {name:<28s} {'+'if coef>0 else '-'}{abs(coef):8.2f}  {bar}")

    print(f"\n  Intercept : {ridge.intercept_:.2f} นาที")
    print(f"  Alpha     : {ridge.alpha_:.4f}")
    print(f"  ฟีเจอร์   : {len(coefs)} ตัว (จาก 5 ฟีเจอร์ดิบ)")
    print(f"  📏 ค่า coefficient ถูก scale แล้ว → เปรียบเทียบได้ยุติธรรม\n")


# ── Export pipeline เป็น ONNX ────────────────────────────────────
def export_onnx(pipeline, filepath):
    _register_feature_engineer_onnx()
    from skl2onnx import to_onnx

    sample = np.zeros((1, 5), dtype=np.float64)
    onnx_model = to_onnx(pipeline, sample, target_opset=15)

    with open(filepath, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print("=" * 60)
    print("  ONNX EXPORT")
    print("=" * 60)
    print(f"  ✅ บันทึกที่: {filepath}")
    print(f"  📦 ขนาดไฟล์: {os.path.getsize(filepath)/1024:.1f} KB\n")
    return onnx_model


# ── ตรวจสอบ ONNX vs sklearn ─────────────────────────────────────
def verify_onnx(onnx_path, pipeline, X, y):
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path)
    inp_name = sess.get_inputs()[0].name

    onnx_pred = np.maximum(sess.run(None, {inp_name: X.astype(np.float64)})[0].flatten(), 0)
    sk_pred   = np.maximum(pipeline.predict(X), 0)
    max_diff  = np.max(np.abs(sk_pred - onnx_pred))

    print("=" * 60)
    print("  ตรวจสอบ ONNX vs sklearn")
    print("=" * 60)
    print(f"  ผลต่างสูงสุด: {max_diff:.6f} นาที")
    print(f"  ผลลัพธ์: {'✅ ตรงกัน' if max_diff < 0.01 else '⚠️ ต่างเล็กน้อย'}\n")

    for i in range(min(5, len(X))):
        print(f"  Row {i}: sklearn={sk_pred[i]:7.1f}  onnx={onnx_pred[i]:7.1f}  จริง={y[i]:7.1f}")
    print()


# ── สร้างกราฟ insight 4 รูป ──────────────────────────────────────
def generate_charts(df, pipeline, X, y):
    """สร้าง 4 กราฟ insight และบันทึกลงโฟลเดอร์ charts/"""
    chart_dir = os.path.join(os.path.dirname(__file__) or ".", "charts")
    os.makedirs(chart_dir, exist_ok=True)

    # ตั้งค่า style กลาง
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams.update({
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor": "#16213e",
        "axes.edgecolor": "#e94560",
        "axes.labelcolor": "white",
        "text.color": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "grid.color": "#2a2a4a",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "#1a1a2e",
    })
    if _thai_font_name:
        plt.rcParams["font.family"] = _thai_font_name
    ACCENT = "#e94560"
    COLORS = ["#e94560", "#0f3460", "#533483", "#fb8b24", "#e36414",
              "#00b4d8", "#90be6d", "#f94144", "#f3722c", "#43aa8b"]

    fe    = pipeline.named_steps["feature_engineer"]
    ridge = pipeline.named_steps["regressor"]
    eng_names = list(fe.get_feature_names_out())
    preds = np.maximum(pipeline.predict(X), 0)

    # ── Chart 1: Correlation Heatmap (Scaled) ─────────────────────
    scaler_viz = StandardScaler()
    scaled_raw = scaler_viz.fit_transform(df[RAW_FEATURES])
    df_scaled = pd.DataFrame(scaled_raw, columns=RAW_FEATURES)
    df_scaled["ScreenTime_min"] = (df["ScreenTime_min"].values - df["ScreenTime_min"].mean()) / df["ScreenTime_min"].std()
    fig, ax = plt.subplots(figsize=(9, 7))
    corr_cols = RAW_FEATURES + ["ScreenTime_min"]
    corr = df_scaled[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, linecolor="#2a2a4a", cbar_kws={"shrink": 0.8},
                ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap (Scaled)\n(ความสัมพันธ์ระหว่างฟีเจอร์ — ข้อมูล scale แล้ว)", fontsize=14, fontweight="bold", pad=15)
    path1 = os.path.join(chart_dir, "01_correlation_heatmap.png")
    fig.savefig(path1)
    plt.close(fig)
    print(f"  📊 Chart 1 saved: {path1}")

    # ── Chart 2: Actual vs Predicted ──────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y, preds, c=ACCENT, s=80, edgecolors="white", linewidths=0.5, alpha=0.9, zorder=3)
    lo, hi = min(y.min(), preds.min()) - 30, max(y.max(), preds.max()) + 30
    ax.plot([lo, hi], [lo, hi], "--", color="#fb8b24", linewidth=2, label="Perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual ScreenTime (min)", fontsize=12)
    ax.set_ylabel("Predicted ScreenTime (min)", fontsize=12)
    ax.set_title("Actual vs Predicted\n(ค่าจริง vs ค่าทำนาย)", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="upper left", fontsize=10)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    ax.text(0.95, 0.05, f"R² = {r2:.3f}\nMAE = {mae:.1f} min",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.4", fc="#0f3460", alpha=0.8))
    path2 = os.path.join(chart_dir, "02_actual_vs_predicted.png")
    fig.savefig(path2)
    plt.close(fig)
    print(f"  📊 Chart 2 saved: {path2}")

    # ── Chart 3: ScreenTime by Day of Week ────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df_plot = df.copy()
    df_plot["day_label"] = df_plot["day_of_week"].map(lambda d: day_labels[int(d)])
    df_plot["ScreenTime_hr"] = df_plot["ScreenTime_min"] / 60
    sns.boxplot(x="day_label", y="ScreenTime_hr", data=df_plot, palette=COLORS[:7],
                order=day_labels, ax=ax, linewidth=1.2, fliersize=6)
    sns.stripplot(x="day_label", y="ScreenTime_hr", data=df_plot, color="white",
                  order=day_labels, ax=ax, size=5, alpha=0.7, jitter=True)
    ax.set_xlabel("Day of Week (วันในสัปดาห์)", fontsize=12)
    ax.set_ylabel("ScreenTime (hours)", fontsize=12)
    ax.set_title("Screen Time by Day of Week\n(เวลาหน้าจอแยกตามวัน)", fontsize=14, fontweight="bold", pad=15)
    path3 = os.path.join(chart_dir, "03_screentime_by_day.png")
    fig.savefig(path3)
    plt.close(fig)
    print(f"  📊 Chart 3 saved: {path3}")

    # ── Chart 4: Steps vs ScreenTime ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.regplot(x="Steps_walk", y="ScreenTime_min", data=df, ax=ax,
                scatter_kws={"s": 70, "color": ACCENT, "edgecolors": "white", "linewidths": 0.5, "alpha": 0.9},
                line_kws={"color": "#fb8b24", "linewidth": 2})
    ax.set_xlabel("Steps walked (ก้าวเดิน)", fontsize=12)
    ax.set_ylabel("ScreenTime (min)", fontsize=12)
    ax.set_title("Steps vs Screen Time\n(ก้าวเดิน vs เวลาหน้าจอ)", fontsize=14, fontweight="bold", pad=15)
    corr_val = df["Steps_walk"].corr(df["ScreenTime_min"])
    ax.text(0.95, 0.95, f"r = {corr_val:.3f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=11, bbox=dict(boxstyle="round,pad=0.4", fc="#0f3460", alpha=0.8))
    path4 = os.path.join(chart_dir, "04_steps_vs_screentime.png")
    fig.savefig(path4)
    plt.close(fig)
    print(f"  📊 Chart 4 saved: {path4}")

    print(f"\n  ✅ All 4 charts saved to: {chart_dir}/\n")


# ── แสดงตัวอย่างการใช้งาน ONNX ───────────────────────────────────
def print_deployment():
    print("=" * 60)
    print("  วิธีใช้งานในระบบอื่น")
    print("=" * 60)
    print("""
  import onnxruntime as ort
  import numpy as np

  sess = ort.InferenceSession('screen_time_model.onnx')

  # 5 ฟีเจอร์: [Number_of_Class, Number_of_Event,
  #              Steps_walk, Number_of_notification, day_of_week]
  X = np.array([[2, 0, 5000, 150, 3]], dtype=np.float64)
  result = sess.run(None, {'X': X})
  minutes = result[0][0][0]
  print(f'ทำนาย: {int(minutes)//60}h {int(minutes)%60}m')
""")


# ── MAIN ─────────────────────────────────────────────────────────
def main():
    # โหลดและเตรียมข้อมูล
    df = load_and_parse("TimeScreen.csv")
    target = "ScreenTime_min"
    X = df[RAW_FEATURES].values.astype(np.float64)
    y = df[target].values.astype(np.float64)

    # Scale ข้อมูลก่อน visualize เพื่อให้ chart เทียบกันได้
    pre_scaler = StandardScaler()
    X_scaled = pre_scaler.fit_transform(X)
    df_scaled = pd.DataFrame(X_scaled, columns=RAW_FEATURES)
    df_scaled[target] = (y - y.mean()) / y.std()

    print("=" * 60)
    print("  📏 DATA SCALING")
    print("=" * 60)
    print("  ✅ Scale ข้อมูลด้วย StandardScaler (mean=0, std=1) แล้ว")
    print("  ℹ️  ทำให้กราฟและ coefficient เปรียบเทียบกันได้ยุติธรรม")
    print(f"  ฟีเจอร์: {RAW_FEATURES}")
    print(f"  จำนวนข้อมูล: {len(X)} แถว\n")

    # วิเคราะห์ข้อมูลเบื้องต้น (ใช้ข้อมูล scaled)
    print_eda(df_scaled, target)

    # ประเมินด้วย LOOCV (ใช้ข้อมูลดิบ — pipeline จะ scale เอง)
    evaluate_loocv(X, y)

    # เทรนโมเดลกับข้อมูลทั้งหมด
    pipeline = build_pipeline()
    pipeline.fit(X, y)

    print_model_insights(pipeline)

    # บันทึก ONNX และคัดลอกไปยัง web_app
    onnx_path = "screen_time_model.onnx"
    export_onnx(pipeline, onnx_path)

    web_model_dir = os.path.join(os.path.dirname(__file__), "web_app", "model")
    os.makedirs(web_model_dir, exist_ok=True)
    shutil.copy(onnx_path, os.path.join(web_model_dir, "screen_time_model.onnx"))
    print(f"  📂 คัดลอกโมเดลไปยัง: {web_model_dir}\n")

    verify_onnx("screen_time_model.onnx", pipeline, X, y)
    generate_charts(df, pipeline, X, y)
    print_deployment()

    # เปรียบเทียบค่าทำนายกับค่าจริง
    print("=" * 60)
    print("  เปรียบเทียบค่าทำนาย vs ค่าจริง")
    print("=" * 60)
    preds = np.maximum(pipeline.predict(X), 0)
    for i in range(len(df)):
        diff = preds[i] - y[i]
        date = df["Date"].iloc[i].strftime("%d/%m")
        ph, pm = divmod(int(preds[i]), 60)
        ah, am = divmod(int(y[i]), 60)
        icon = "✅" if abs(diff) < 60 else "⚠️"
        print(f"  {icon} {date}  ทำนาย: {ph:2d}:{pm:02d}  จริง: {ah:2d}:{am:02d}  (Δ {diff:+.0f} นาที)")
    print()


if __name__ == "__main__":
    main()
