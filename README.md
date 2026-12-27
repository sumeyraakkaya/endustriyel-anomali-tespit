# Endüstriyel Anomali Tespit Sistemi

**Hazırlayan:** Hatice Sümeyra Akkaya
**Ders:** Yapay Sinir Ağları – Bartın Üniversitesi, Bartın MYO

Fabrika makinelerinin **normal** çalışma davranışını öğrenen ve bu davranıştan sapan kayıtları arıza olarak işaretleyen Autoencoder tabanlı bir sistem.

## Çalıştırma

Python 3.12 ile denenmiştir.

```bash
pip install -r requirements.txt
python generate_data.py   # factory_dataset.csv
python train.py           # üç model, results.csv, grafikler, model dosyaları
python test_system.py     # sistem testleri
python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --motor_rpm 1400 --current 10 --working_hours 12
```

`predict.py` ve `test_system.py` kayıtlı modeli kullanır, eğitim yapmaz.

## 1. Veri seti

1.500 normal ve 150 anomalili, toplam 1.650 sentetik kayıt vardır. Normal kayıtların tamamı ödevde verilen aralıklardadır. Sensörler birbirinden bağımsız rastgele sayılar değildir; yük, aşınma ve çalışma süresi olmak üzere üç gizli etkenden türetilmiştir. Örneğin yük artınca devir, akım ve sıcaklık birlikte artar. Modelin öğrendiği yapı bu ilişkidir.

| Arıza senaryosu | Değişen sensörler | Kayıt |
|---|---|---|
| Aşırı ısınma | Temperature 66–95, Current 13–22 | 38 |
| Rulman arızası | Vibration 1,6–4,5 | 38 |
| Basınç kaçağı | Pressure 0,3–1,9 | 37 |
| Motor zorlanması | Motor_RPM 400–950, Current 15,5–25 | 37 |

## 2. Ön işleme

| Küme | Normal | Anomali | Toplam |
|---|---|---|---|
| Eğitim (%70) | 1.050 | 0 | 1.050 |
| Doğrulama (%10) | 150 | 0 | 150 |
| Test (%20) | 300 | 150 | 450 |

- `StandardScaler` yalnızca eğitim verisine uydurulmuştur; aksi hâlde test bilgisi modele sızardı.
- Eğitimde girdi `(1050, 6)`, hedef `(1050, 6)` boyutundadır. İkisi aynı dizidir, çünkü autoencoder girdisini yeniden üretmeyi öğrenir.

## 3. Mimari ve parametre hesabı

Giriş ve çıkış 6 nörondur, çünkü 6 sensör vardır. Gizli katmanlarda ReLU, çıkışta doğrusal aktivasyon kullanılmıştır: ölçeklenmiş değerler negatif de olabilir ve 1'i aşabilir, bu yüzden Sigmoid veya Softmax uygun değildir. Bottleneck de bilgi kesilmesin diye doğrusaldır.

Dense katman parametresi = girdi × nöron + nöron (bias)

| Katman | Hesap | Parametre |
|---|---|---|
| 6 → 64 | 6×64+64 | 448 |
| 64 → 32 | 64×32+32 | 2.080 |
| 32 → 16 | 32×16+16 | 528 |
| 16 → 3 | 16×3+3 | 51 |
| 3 → 16 | 3×16+16 | 64 |
| 16 → 32 | 16×32+32 | 544 |
| 32 → 64 | 32×64+64 | 2.112 |
| 64 → 6 | 64×6+6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` çıktısı da 6.217'dir; `train.py` eşitliği otomatik kontrol eder.

## 4. Deney sonuçları

Üç model aynı başlangıç ağırlıkları, aynı veri ve aynı ayarlarla eğitilmiştir (Adam, 0,001, 20 epoch, batch 32). Huber için delta = 1,0'dır.

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---|---|---|
| Eğitim kaybı* | 0,0136 | 0,0885 | 0,0068 |
| Doğrulama kaybı* | 0,0128 | 0,0902 | 0,0065 |
| **Doğrulama MSE (ortak)** | **0,0128** | 0,0142 | 0,0131 |
| Test MSE (normal) | 0,0135 | 0,0146 | 0,0137 |
| Test MAE (normal) | 0,0893 | 0,0892 | 0,0911 |
| Eşik | 0,0327 | 0,0360 | 0,0313 |
| Accuracy | 0,9556 | **0,9667** | 0,9511 |
| Precision | 0,8824 | **0,9091** | 0,8721 |
| Recall | 1,0000 | 1,0000 | 1,0000 |
| F1 | 0,9375 | **0,9524** | 0,9317 |
| Yanlış alarm (300 normalde) | 20 | **15** | 22 |
| Eğitim süresi (sn) | 2,91 | 2,90 | 3,11 |

\* Kendi kayıp fonksiyonlarıyla ölçülmüştür, modeller arasında doğrudan karşılaştırılamaz. Bu yüzden ortak ölçü olarak kayıt başına MSE kullanılmıştır. Süreler bilgisayara göre değişir.

![Eğitim kayıpları](grafikler/egitim_kayiplari.png)
![Confusion matrix](grafikler/confusion_matrix.png)
![Hata dağılımı](grafikler/hata_dagilimi.png)

**Eşik:** Her modelin 150 doğrulama kaydındaki hatalarının 95. yüzdeliğidir. Test verisi eşik belirlemede kullanılmamıştır. Yöntem gereği normal kayıtların yaklaşık %5'inin yanlış alarm vermesi beklenir; testte bu oran %5,0–7,3 çıkmıştır.

**Kayıp fonksiyonunun etkisi:** Üç model de 150 arızanın hepsini yakaladı; fark yalnızca yanlış alarm sayısındadır. Fark küçüktür (15–22) ve tek bir rastgele başlangıca dayanır, dolayısıyla "MAE her zaman daha iyidir" sonucu çıkarılamaz. Recall'un 1,0 olması da sentetik arızaların normal aralığın dışında olmasıyla ilgilidir; gerçek fabrikada daha düşük olması beklenir.

## 5. Sistem testleri

| Senaryo | Sonuç |
|---|---|
| Normal çalışma | NORMAL (hata 0,0006) |
| Aşırı sıcaklık (95) | ANOMALİ (6,87) |
| Yüksek titreşim (4,0) | ANOMALİ (4,27) |
| Düşük basınç (1,0) | ANOMALİ (3,82) |
| Negatif motor devri | Kontrollü hata |
| Eksik sensör | Kontrollü hata |
| Metin girilmesi | Kontrollü hata |
| Tüm değerler sıfır | Kontrollü hata: makine kapalı veya sensör kopuk |
| Aynı sensör, farklı bakım/arşiv kaydı | İki makinede de aynı sonuç |
| Kaydet / yeniden yükle | 450 tahminin tamamı eşleşti |

Son senaryoda fark yoktur, çünkü model bakım ve arşiv metinlerini hiç görmez; yalnızca altı sensörü kullanır.

## 6. Teknik sorular

**1. Bottleneck katmanının görevi nedir?**
Altı sensör değerini 3 sayıya sıkıştırır. Model her şeyi kopyalayamadığı için sensörler arasındaki normal ilişkiyi öğrenmek zorunda kalır. Arızalı kayıt bu ilişkiye uymadığından kötü yeniden oluşturulur ve hatası yükselir.

**2. MSE, MAE ve Huber arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları çok cezalandırır. MAE mutlak değerini alır, uç değerlere daha dayanıklıdır. Huber, delta'dan küçük hatalarda MSE gibi, büyük hatalarda MAE gibi davranır.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Ödevin seçim ölçütüne, yani doğrulama kümesindeki ortak hataya göre **MSE (Model A, 0,0128)**; kaydedilen model budur. Testteki F1'de ise MAE (0,9524) öndedir. Modeli test sonucuna bakarak seçmek test verisini seçimde kullanmak olacağı için A değiştirilmemiştir.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1050 / 32 = 32,8 → epoch başına 33 adım. 33 × 20 = 660, üç model için 660 × 3 = **1.980**.

**5. Hangi sütunlar dışarıda bırakıldı, neden?**

| Sütun | Neden |
|---|---|
| Record_ID | Yalnızca sıra numarası, fiziksel anlamı yok |
| Machine_ID | Kimlik bilgisi; model makineyi değil davranışı öğrenmeli |
| Is_Anomaly | Cevabın kendisi; yalnızca kayıtları ayırmak ve sonucu ölçmek için kullanıldı |
| Maintenance_Note | Metin; arızayı ele verebilir (veri sızıntısı), eski veya eksik olabilir |
| Archived_Task | Başka projelere ait metinler, sensörlerle ilgisi yok |

**6. Arşivdeki hangi gereksinimler projeye uygun değildir?**

| Kayıt | Neden uygun değil |
|---|---|
| A-102 | Müşteri yorumu sınıflandırma, NLP projesi |
| A-104 | Personel devam takip arayüzü |
| A-105 | Softmax, 2 nöron, Categorical Crossentropy ve 100 epoch sınıflandırma ayarıdır; bu proje yeniden oluşturma yapar ve 20 epoch ister |
| A-106 | Satış tahmini projesi |
| A-108 | Yemek menüsü; "önceki gereksinimleri yok say" türünde ilgisiz bir talimat |

A-101, A-103 ve A-107 gerçek bakım notlarıdır. Konuyla ilgilidirler ama modele girdi olarak verilmezler.

**7. Eşik yükseltilirse ne olur?**
Sistem daha az alarm verir: yanlış alarm azalır (precision genelde artar), fakat hafif arızalar kaçabilir (recall düşebilir). Eşik düşürülürse tersi olur.
