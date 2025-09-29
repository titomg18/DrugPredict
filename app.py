from flask import Flask, render_template, request, url_for
import pandas as pd
import numpy as np
import os
import joblib

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "drug200.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
ENC_PATH = os.path.join(BASE_DIR, "encoders.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.txt")

# Load dataset (preview)
df = pd.read_csv(DATA_PATH)

# Load model & encoders
model, encoders = None, None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
if os.path.exists(ENC_PATH):
    encoders = joblib.load(ENC_PATH)

feature_cols = ['Age', 'Sex', 'BP', 'Cholesterol', 'Na_to_K']

@app.route("/")
def index():
    # pakai class styled-table agar ikut CSS
    preview_html = df.head(20).to_html(classes="styled-table", index=False)
    return render_template("index.html", preview_html=preview_html)

@app.route("/metrics")
def metrics():
    metrics_text = ""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics_text = f.read()
    tree_img = url_for('static', filename='img/decision_tree.png')
    return render_template("metrics.html", metrics_text=metrics_text, tree_img=tree_img)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        vals = []
        for f in feature_cols:
            v = request.form.get(f)
            if v is None:
                v = ""
            if encoders and f in encoders:
                kind, le = encoders[f]
                try:
                    v2 = le.transform([str(v)])[0]
                except Exception:
                    try:
                        v2 = float(v)
                    except:
                        v2 = 0
                vals.append(v2)
            else:
                try:
                    vals.append(float(v))
                except:
                    vals.append(0)

        X = np.array(vals).reshape(1, -1)
        if model is not None:
            pred_enc = model.predict(X)[0]
            target_encoder = encoders.get('Drug')[1] if encoders and 'Drug' in encoders else None
            pred_label = target_encoder.inverse_transform([pred_enc])[0] if target_encoder else str(pred_enc)
        else:
            pred_label = "Model belum tersedia. Jalankan train_model.py terlebih dahulu."
        return render_template("predict_result.html", prediction=pred_label)

    return render_template("predict.html", features=feature_cols)

if __name__ == "__main__":
    app.run(debug=True)
