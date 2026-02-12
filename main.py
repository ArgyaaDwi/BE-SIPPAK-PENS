from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd

app = FastAPI()

# load model
rf = joblib.load("model/rf_full.joblib")
xgb = joblib.load("model/xgb_full.joblib")
svc = joblib.load("model/svc_full.joblib")
knn = joblib.load("model/knn_full.joblib")
meta = joblib.load("model/meta_stacking.joblib")

scaler = joblib.load("model/scaler.joblib")
fitur_ml = joblib.load("model/fitur_ml.joblib")

label_map = {0: "Rendah", 1: "Sedang", 2: "Tinggi"}

@app.get("/")
def root():
    return {"status": "API IPK Prediction is running 🚀"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    # ==== PREPROCESSING (samakan dengan training) ====
    df["PENGHASILAN_AYAH"] = df["PENGHASILAN_AYAH"].clip(lower=0).fillna(0)
    df["PENGHASILAN_IBU"]  = df["PENGHASILAN_IBU"].clip(lower=0).fillna(0)
    df["penghasilan_orangtua"] = df["PENGHASILAN_AYAH"] + df["PENGHASILAN_IBU"]
    df["penghasilan_orangtua_log"] = np.log1p(df["penghasilan_orangtua"])

    # pastikan urutan fitur sama
    X = df[fitur_ml]
    X_sc = scaler.transform(X)

    # stacking
    proba_rf  = rf.predict_proba(X)
    proba_xgb = xgb.predict_proba(X)
    proba_svc = svc.predict_proba(X_sc)
    proba_knn = knn.predict_proba(X_sc)

    X_meta = np.hstack([proba_rf, proba_xgb, proba_svc, proba_knn])
    y_pred = meta.predict(X_meta)[0]
    y_proba = meta.predict_proba(X_meta)[0]

    return {
        "prediksi": label_map[y_pred],
        "probabilitas": {
            "rendah": float(y_proba[0]),
            "sedang": float(y_proba[1]),
            "tinggi": float(y_proba[2])
        }
    }
