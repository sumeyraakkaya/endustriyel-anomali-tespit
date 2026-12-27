"""Bölüm 4-8 ve 10: ön işleme, üç autoencoder, eşik, karşılaştırma, kayıt."""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED, EPOCHS, BATCH, LR, DELTA = 42, 20, 32, 0.001, 1.0
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]


def build_model():
    return keras.Sequential([
        keras.Input((6,), name="giris"),
        layers.Dense(64, activation="relu", name="enc_64"),
        layers.Dense(32, activation="relu", name="enc_32"),
        layers.Dense(16, activation="relu", name="enc_16"),
        layers.Dense(3, activation="linear", name="bottleneck"),
        layers.Dense(16, activation="relu", name="dec_16"),
        layers.Dense(32, activation="relu", name="dec_32"),
        layers.Dense(64, activation="relu", name="dec_64"),
        layers.Dense(6, activation="linear", name="cikis"),
    ], name="autoencoder")


def record_error(model, x):
    """Bütün modeller için ortak ölçü: kayıt başına ortalama kare hata."""
    return np.mean((x - model.predict(x, verbose=0)) ** 2, axis=1)


def main():
    os.makedirs("grafikler", exist_ok=True)
    df = pd.read_csv("factory_dataset.csv")
    normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
    train, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
    val, test_n = train_test_split(rest, train_size=1 / 3, random_state=SEED)
    test = pd.concat([test_n, anomaly])
    y = test.Is_Anomaly.to_numpy()

    scaler = StandardScaler().fit(train[FEATURES].to_numpy())   # yalnızca eğitim verisi
    x_tr, x_val, x_te = (scaler.transform(d[FEATURES].to_numpy()).astype("float32")
                         for d in (train, val, test))
    x_ten = x_te[y == 0]
    print(f"Eğitim girdi {x_tr.shape} = hedef {x_tr.shape} | doğrulama {x_val.shape} | "
          f"test {x_te.shape} ({(y == 0).sum()} normal + {(y == 1).sum()} anomali)")

    keras.utils.set_random_seed(SEED)
    base = build_model()
    base.summary()
    sizes = [6, 64, 32, 16, 3, 16, 32, 64, 6]
    manual = sum(a * b + b for a, b in zip(sizes, sizes[1:]))
    print(f"Elle hesap: {manual} | Keras: {base.count_params()}")
    assert manual == base.count_params()
    start = base.get_weights()

    # Isınma: TensorFlow'un ilk açılış yükü Model A'nın süresine yazılmasın.
    w = build_model(); w.compile("adam", "mse"); w.fit(x_tr, x_tr, epochs=1, verbose=0)

    steps = int(np.ceil(len(x_tr) / BATCH))
    losses = {"Model A": ("MSE", keras.losses.MeanSquaredError()),
              "Model B": ("MAE", keras.losses.MeanAbsoluteError()),
              "Model C": (f"Huber (delta={DELTA})", keras.losses.Huber(delta=DELTA))}
    rows, models, hist, errs = [], {}, {}, {}
    for name, (label, loss) in losses.items():
        keras.utils.set_random_seed(SEED)          # aynı karıştırma sırası
        m = build_model()
        m.set_weights(start)                       # aynı başlangıç ağırlıkları
        m.compile(optimizer=keras.optimizers.Adam(LR), loss=loss)
        t = time.perf_counter()
        h = m.fit(x_tr, x_tr, validation_data=(x_val, x_val), epochs=EPOCHS,
                  batch_size=BATCH, verbose=0).history
        sec = time.perf_counter() - t
        assert int(m.optimizer.iterations.numpy()) == steps * EPOCHS
        e_val, e_te = record_error(m, x_val), record_error(m, x_te)
        thr = float(np.percentile(e_val, 95))      # test verisi kullanılmaz
        p = (e_te > thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, p).ravel()
        rows.append({
            "Model": name, "Loss": label, "Train_Loss": h["loss"][-1], "Val_Loss": h["val_loss"][-1],
            "Val_MSE": e_val.mean(), "Val_MAE": np.abs(x_val - m.predict(x_val, verbose=0)).mean(),
            "TestNormal_MSE": e_te[y == 0].mean(),
            "TestNormal_MAE": np.abs(x_ten - m.predict(x_ten, verbose=0)).mean(),
            "Threshold": thr, "Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p),
            "Recall": recall_score(y, p), "F1": f1_score(y, p),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp, "Train_Seconds": sec,
            "Iterations": steps * EPOCHS})
        models[name], hist[name], errs[name] = m, h, e_te
    res = pd.DataFrame(rows)
    res.round(5).to_csv("results.csv", index=False)
    print(res.round(4).T.to_string())
    print("Toplam iterasyon:", res.Iterations.sum())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (n, h) in zip(ax, hist.items()):
        a.plot(h["loss"], label="Eğitim"); a.plot(h["val_loss"], label="Doğrulama")
        a.set(title=f"{n} – {losses[n][0]}", xlabel="Epoch", ylabel="Kayıp"); a.legend()
    fig.tight_layout(); fig.savefig("grafikler/egitim_kayiplari.png", dpi=130)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for a, r in zip(ax, rows):
        ConfusionMatrixDisplay(np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]),
                               display_labels=["Normal", "Anomali"]).plot(ax=a, colorbar=False, cmap="Blues")
        a.set(title=f"{r['Model']} – {r['Loss']}", xlabel="Tahmin", ylabel="Gerçek")
    fig.tight_layout(); fig.savefig("grafikler/confusion_matrix.png", dpi=130)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, r in zip(ax, rows):
        e = errs[r["Model"]]
        bins = np.geomspace(e.min(), e.max(), 45)
        a.hist(e[y == 0], bins, alpha=.7, label="Normal"); a.hist(e[y == 1], bins, alpha=.7, label="Anomali")
        a.axvline(r["Threshold"], color="k", ls="--", label="Eşik")
        a.set(xscale="log", title=r["Model"], xlabel="Yeniden oluşturma hatası (MSE)", ylabel="Kayıt"); a.legend()
    fig.tight_layout(); fig.savefig("grafikler/hata_dagilimi.png", dpi=130)

    # En başarılı model yalnızca doğrulama kümesindeki ortak hataya göre seçilir.
    best = res.loc[res.Val_MSE.idxmin()]
    models[best.Model].save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.joblib")
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"model": best.Model, "loss": best.Loss, "threshold": float(best.Threshold),
                   "threshold_method": "Doğrulama hatalarının 95. yüzdeliği",
                   "error_metric": "Ölçeklenmiş kayıt başına MSE", "huber_delta": DELTA,
                   "features": FEATURES}, f, ensure_ascii=False, indent=2)
    # Yeniden yükleme testinde karşılaştırmak için kaydetme öncesi tahminler.
    out = test[["Record_ID"] + FEATURES + ["Is_Anomaly"]].copy()
    out["Error"] = errs[best.Model]
    out["Prediction"] = (errs[best.Model] > best.Threshold).astype(int)
    out.to_csv("test_predictions.csv", index=False)
    print("Seçilen model:", best.Model, best.Loss)


if __name__ == "__main__":
    main()
