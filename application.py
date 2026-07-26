import joblib
import numpy as np
from flask import Flask, request, jsonify
import os

# ==============================
# إنشاء تطبيق Flask
# ==============================
application = Flask(__name__)
app = application  # للتوافق مع gunicorn

# ==============================
# 1️⃣ تحميل المودل
# ==============================
MODEL_PATH = "models/xgb_reg.pkl"
model = joblib.load(MODEL_PATH)

# ==============================
# 2️⃣ دالة تصنيف الخطر
# ==============================
def classify_flood(output):
    if output <= 0.4:
        return "✅ Normal - No Flood"
    elif output <= 0.7:
        return "⚠️ Cautious - Possible Flood"
    else:
        return "🚨 Dangerous - High Flood Risk"

# ==============================
# 3️⃣ API Endpoints
# ==============================

@application.route('/')
def home():
    """صفحة رئيسية للتأكد من عمل API"""
    return jsonify({
        "status": "running",
        "message": "Flood Prediction API is working!",
        "endpoint": "/predict",
        "usage": "GET /predict?rain=10&water_level=0.5&flow_rate=3.2"
    })

@application.route('/health')
def health():
    """فحص صحة التطبيق"""
    return jsonify({"status": "healthy"}), 200

@application.route('/predict', methods=['GET', 'POST'])
def predict():
    try:
        # استقبال البيانات
        if request.method == 'POST':
            data = request.get_json()
        else:
            data = {k: float(v) for k, v in request.args.items()}

        # استخراج sensors_data_id (إن وجد)
        sensors_data_id = data.get("sensors_data_id")

        # حذف الحقل قبل إرسال البيانات للمودل
        data_for_model = data.copy()
        data_for_model.pop("sensors_data_id", None)

        # تحويل البيانات إلى numpy array مباشرة (بدون pandas!)
        # ترتيب القيم حسب ما يتوقعه المودل
        values = list(data_for_model.values())
        input_array = np.array([values])

        # التنبؤ
        pred_value = float(model.predict(input_array)[0])
        pred_score = round(pred_value, 2) * 100

        return jsonify({
            "sensors_data_id": sensors_data_id,
            "input": data_for_model,
            "prediction": {
                "Score": f"{pred_score:.0f}%",
                "Risk": classify_flood(pred_value)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ==============================
# 4️⃣ تشغيل السيرفر
# ==============================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    application.run(host='0.0.0.0', port=port)