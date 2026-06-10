from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

app = FastAPI()

# Selalu resolve path dari lokasi file ini, supaya aman di Windows, Linux, dan Docker.
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# =========================================================================
# 2. TAMBAHKAN BLOK MIDDLEWARE CORS INI
# =========================================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Mengizinkan request dari semua origin (termasuk localhost:3000)
    allow_credentials=True,
    allow_methods=["*"],  # Mengizinkan POST, GET, OPTIONS, dll
    allow_headers=["*"],  # Mengizinkan semua header
)
# ==

rf = joblib.load(MODEL_DIR / "rf_full.joblib")
xgb = joblib.load(MODEL_DIR / "xgb_full.joblib")
svc = joblib.load(MODEL_DIR / "svc_full.joblib")
knn = joblib.load(MODEL_DIR / "knn_full.joblib")
meta = joblib.load(MODEL_DIR / "meta_stacking.joblib")

scaler = joblib.load(MODEL_DIR / "scaler.joblib")
fitur_ml = joblib.load(MODEL_DIR / "fitur_ml.joblib")

label_map = {0: "Rendah", 1: "Sedang", 2: "Tinggi"}

@app.get("/")
def root():
    return {"status": "SIPPAK | PENS API is running"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    df["PENGHASILAN_AYAH"] = df["PENGHASILAN_AYAH"].clip(lower=0).fillna(0)
    df["PENGHASILAN_IBU"]  = df["PENGHASILAN_IBU"].clip(lower=0).fillna(0)
    df["penghasilan_orangtua"] = df["PENGHASILAN_AYAH"] + df["PENGHASILAN_IBU"]
    df["penghasilan_orangtua_log"] = np.log1p(df["penghasilan_orangtua"])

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
        "output": label_map[y_pred],
        "prob_rendah": float(y_proba[0]),
        "prob_sedang": float(y_proba[1]),
        "prob_tinggi": float(y_proba[2])
    }
