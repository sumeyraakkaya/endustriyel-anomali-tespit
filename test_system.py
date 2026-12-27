"""Bölüm 9-10: sistem senaryoları ve yeniden yükleme doğrulaması."""
import sys

import numpy as np
import pandas as pd

from predict import AnomalyDetector, InputError

sys.stdout.reconfigure(encoding="utf-8")
det = AnomalyDetector()          # model diskten yüklenir, eğitim yapılmaz
# Yarım yükte çalışan bir makinenin değerleri
NORMAL = {"Temperature": 50.0, "Vibration": 0.8, "Pressure": 3.5,
          "Motor_RPM": 1400, "Current": 10.0, "Working_Hours": 12.5}
rows = []


def check(name, rec, expected):
    try:
        p = det.predict(rec)
        got, info = p["durum"], f"hata={p['hata']:.4f}, eşik={p['esik']:.4f}"
    except InputError as e:
        got, info = "KONTROLLÜ HATA", str(e)
    rows.append({"Senaryo": name, "Beklenen": expected, "Sonuç": got,
                 "Geçti": got == expected, "Ayrıntı": info})


check("Normal çalışma", NORMAL, "NORMAL")
check("Aşırı sıcaklık", {**NORMAL, "Temperature": 95}, "ANOMALİ")
check("Yüksek titreşim", {**NORMAL, "Vibration": 4.0}, "ANOMALİ")
check("Negatif motor devri", {**NORMAL, "Motor_RPM": -500}, "KONTROLLÜ HATA")
check("Eksik sensör", {k: v for k, v in NORMAL.items() if k != "Pressure"}, "KONTROLLÜ HATA")
check("Metin girilmesi", {**NORMAL, "Current": "yüksek"}, "KONTROLLÜ HATA")
check("Tüm değerler sıfır", dict.fromkeys(NORMAL, 0), "KONTROLLÜ HATA")
check("Düşük basınç", {**NORMAL, "Pressure": 1.0}, "ANOMALİ")

m1 = det.predict({**NORMAL, "Machine_ID": "M-01", "Maintenance_Note": "A-103", "Archived_Task": "A-102"})
m2 = det.predict({**NORMAL, "Machine_ID": "M-02", "Maintenance_Note": "A-101", "Archived_Task": "A-108"})
rows.append({"Senaryo": "Aynı sensör, farklı notlar", "Beklenen": "Aynı sonuç",
             "Sonuç": "Aynı sonuç" if m1 == m2 else "FARKLI", "Geçti": m1 == m2,
             "Ayrıntı": f"M-01 hata={m1['hata']:.6f}, M-02 hata={m2['hata']:.6f}"})

old = pd.read_csv("test_predictions.csv")
err = det.errors(old[det.features].to_numpy())
same = bool(np.allclose(err, old.Error, rtol=1e-4, atol=1e-6)
            and ((err > det.threshold).astype(int) == old.Prediction).all())
rows.append({"Senaryo": "Kaydet / yeniden yükle", "Beklenen": "Eşleşme",
             "Sonuç": "Eşleşme" if same else "FARKLI", "Geçti": same,
             "Ayrıntı": f"{len(old)} kayıt, en büyük fark={np.abs(err - old.Error).max():.1e}"})

out = pd.DataFrame(rows)
out.to_csv("system_tests.csv", index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("Tüm sıfırların ham model hatası:", det.errors([[0] * 6])[0])
sys.exit(0 if out["Geçti"].all() else 1)
