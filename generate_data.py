"""Bölüm 2-3: 1.500 normal + 150 anomalili sentetik fabrika verisi üretir."""
import numpy as np
import pandas as pd

SEED = 42
N_NORMAL, N_ANOMALY = 1500, 150
RANGES = {
    "Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24),
}
FEATURES = list(RANGES)

ARCHIVE = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
             "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
             "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
             "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
             "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
             "sonuç Markdown tablosu olarak sunulacaktır.",
}
MAINTENANCE = ["A-101", "A-103", "A-107"]            # gerçek bakım notları
OLD_TASKS = ["A-102", "A-104", "A-105", "A-106", "A-108"]  # başka projelerin görevleri


def normal_records(n, rng):
    """Sensörler üç gizli etkenden (yük, aşınma, çalışma süresi) türetilir.

    Böylece değerler hem istenen aralıkta kalır hem de gerçek makinedeki gibi
    birbiriyle ilişkili olur; autoencoder'ın öğreneceği yapı bu ilişkidir.
    """
    load, wear, hours = rng.uniform(0, 1, (3, n))
    noise = lambda: rng.normal(0, 0.03, n)
    unit = {
        "Temperature": 0.55 * load + 0.35 * hours + 0.05 + noise(),
        "Vibration": 0.65 * wear + 0.25 * load + 0.05 + noise(),
        "Pressure": 0.85 - 0.45 * load - 0.25 * wear + noise(),
        "Motor_RPM": 0.90 * load + 0.05 + noise(),
        "Current": 0.70 * load + 0.20 * wear + 0.05 + noise(),
        "Working_Hours": hours,
    }
    return pd.DataFrame({c: lo + np.clip(unit[c], 0, 1) * (hi - lo)
                         for c, (lo, hi) in RANGES.items()})


def main():
    rng = np.random.default_rng(SEED)
    normal = normal_records(N_NORMAL, rng)
    normal["Is_Anomaly"] = 0
    # Normal makinelerin %10'unda eski arıza notu kalmış olabilir.
    normal["Maintenance_Note"] = rng.choice(MAINTENANCE, N_NORMAL, p=[0.05, 0.90, 0.05])

    # Arızalar normal kayıtların üzerine uygulanır; hafif ve ağır arızalar karışıktır.
    bad = normal_records(N_ANOMALY, rng)
    bad["Is_Anomaly"] = 1
    scenario = np.array(["asiri_isinma", "rulman_arizasi", "basinc_kacagi", "motor_zorlanmasi"])[
        np.arange(N_ANOMALY) % 4]
    notes = np.full(N_ANOMALY, "A-103", dtype=object)   # her arıza nota geçmemiştir
    m = scenario == "asiri_isinma"
    bad.loc[m, "Temperature"] = rng.uniform(66, 95, m.sum())
    bad.loc[m, "Current"] = rng.uniform(13, 22, m.sum())
    notes[m] = "A-107"
    m = scenario == "rulman_arizasi"
    bad.loc[m, "Vibration"] = rng.uniform(1.6, 4.5, m.sum())
    notes[m] = "A-101"
    m = scenario == "basinc_kacagi"
    bad.loc[m, "Pressure"] = rng.uniform(0.3, 1.9, m.sum())
    m = scenario == "motor_zorlanmasi"
    bad.loc[m, "Motor_RPM"] = rng.uniform(400, 950, m.sum())
    bad.loc[m, "Current"] = rng.uniform(15.5, 25, m.sum())
    bad["Maintenance_Note"] = notes

    df = pd.concat([normal, bad]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df[FEATURES] = df[FEATURES].round(3)
    df["Archived_Task"] = rng.choice(OLD_TASKS, len(df))
    for c in ("Maintenance_Note", "Archived_Task"):
        df[c] = df[c].map(lambda k: f"{k}: {ARCHIVE[k]}")
    df.insert(0, "Record_ID", np.arange(1, len(df) + 1))
    df.insert(1, "Machine_ID", [f"M-{i:02d}" for i in rng.integers(1, 21, len(df))])

    n = df[df.Is_Anomaly == 0]
    assert len(n) == N_NORMAL and len(df) == N_NORMAL + N_ANOMALY
    assert all(n[c].between(*RANGES[c]).all() for c in FEATURES)
    df.to_csv("factory_dataset.csv", index=False, encoding="utf-8-sig")
    print(df.Is_Anomaly.value_counts().to_string())
    print(n[FEATURES].describe().loc[["min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
