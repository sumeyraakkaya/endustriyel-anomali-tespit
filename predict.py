"""Kaydedilmiş modelle, yeniden eğitim yapmadan tahmin.

Örnek:
  python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --motor_rpm 1400 --current 10 --working_hours 12
  python predict.py --csv yeni_kayitlar.csv
"""
import argparse
import json
import math
import numbers
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import keras
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


class InputError(ValueError):
    """Kullanıcıya gösterilecek kontrollü giriş hatası."""


class AnomalyDetector:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.features, self.threshold = self.cfg["features"], self.cfg["threshold"]
        self.scaler = joblib.load(folder / "scaler.joblib")
        self.model = keras.models.load_model(folder / "anomaly_model.keras")

    def validate(self, rec):
        values = []
        for f in self.features:           # Diğer alanlar (not, arşiv, kimlik) hiç okunmaz.
            v = rec.get(f)
            if v is None or (isinstance(v, numbers.Real) and math.isnan(v)):
                raise InputError(f"Eksik sensör bilgisi: {f}")
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
                raise InputError(f"{f} sayısal olmalı, gelen değer: {v!r}")
            if math.isinf(v):
                raise InputError(f"{f} sonsuz olamaz")
            if v < 0:
                raise InputError(f"{f} negatif olamaz, gelen değer: {v}")
            values.append(float(v))
        if not any(values):
            raise InputError("Tüm sensörler sıfır: makine kapalı veya sensör bağlantısı kopuk")
        return values

    def errors(self, rows):
        x = self.scaler.transform(np.asarray(rows, dtype=float)).astype("float32")
        return np.mean((x - self.model.predict(x, verbose=0)) ** 2, axis=1)

    def predict(self, rec):
        e = float(self.errors([self.validate(rec)])[0])
        return {"durum": "ANOMALİ" if e > self.threshold else "NORMAL",
                "hata": e, "esik": self.threshold}


def _number(text):
    try:
        return float(text)
    except ValueError:
        return text                       # validate() anlaşılır mesaj üretir


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    det = AnomalyDetector()
    ap = argparse.ArgumentParser(description="Makine anomali tahmini")
    for f in det.features:
        ap.add_argument(f"--{f.lower()}", type=_number)
    ap.add_argument("--csv", help="Birden çok kayıt içeren CSV")
    a = ap.parse_args()
    if a.csv:
        records = pd.read_csv(a.csv).to_dict("records")
    else:
        records = [{f: getattr(a, f.lower()) for f in det.features}]
    failed = False
    for i, r in enumerate(records, 1):
        try:
            p = det.predict(r)
            print(f"{i}. kayıt: {p['durum']} (hata={p['hata']:.4f}, eşik={p['esik']:.4f})")
        except InputError as e:
            failed = True
            print(f"{i}. kayıt: HATA - {e}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
