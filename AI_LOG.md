# Yapay Zekâ Kullanım Kaydı

**Öğrenci:** Hatice Sümeyra Akkaya
**Araç:** Claude (Claude Code)

## Yapay zekânın yaptığı

Ödev yönergesi Claude'a verildi. Kodların, grafiklerin, README'nin ve bu dosyanın ilk hâlini Claude üretti ve kodları çalıştırdı. README'deki sayılar bu çalıştırmanın çıktısıdır.

## Alınan tasarım kararları

| Konu | Karar | Gerekçe |
|---|---|---|
| Veri üretimi | Bağımsız rastgele sayılar yerine üç gizli etkenden türetilmiş ilişkili sensörler | Bağımsız altı değişken 3 nörona sıkıştırılamaz |
| Süre ölçümü | Ölçümden önce ayrı bir modelle ısınma turu | TensorFlow'un açılış yükü yalnızca ilk modele yazılırdı |
| Karşılaştırma | Bütün modellerde ortak ölçü: kayıt başına MSE | MSE, MAE ve Huber değerleri farklı ölçektedir |
| Model seçimi | Doğrulama hatası (Model A) | Model B testte önde olsa da test verisi seçimde kullanılmamalı |
| Tüm sensörler sıfır | Tahmin yerine kontrollü hata | Bu durum arızadan çok kapalı makine veya kopuk sensördür |
| Arşiv kayıtları | A-102, A-104, A-105, A-106, A-108 uygulanmadı | Başka projelere aittir |

## Doğrulama yöntemleri

- Normal kayıtların istenen aralıkta olduğu ve kayıt sayıları kodla kontrol edildi.
- Parametre sayısı elle hesaplandı: 6.217, `model.summary()` ile aynı.
- İterasyon sayısı (model başına 660) optimizer sayacıyla karşılaştırıldı.
- `test_system.py` içindeki 9 kontrolün tamamı geçti.
- Kaydedilen model ayrı bir işlemde yüklendi; 450 tahminin tamamı eşleşti.

## Karşılaşılan sorunlar ve çözümleri

| Sorun | Çözüm |
|---|---|
| Windows'ta `python` komutu bulunamadı, Microsoft Store kısayolu açıldı | Kurulu sürüm `py -3.12` ile çalıştırıldı |
| Bilgisayardaki ana Python'da `ModuleNotFoundError: No module named 'pandas'` hatası alındı | Ayrı bir sanal ortam (venv) kuruldu, paketler oraya yüklendi; sürümler `requirements.txt` içine yazıldı |
| Model A, B ve C'nin kayıp değerleri doğrudan karşılaştırılamıyordu | Üçü için de kayıt başına MSE hesaplandı |
| Doğrulamada Model A, testte Model B önde çıktı | Ödevin ölçütü doğrulama hatası olduğu için Model A kaydedildi; bu durum README'de açıklandı |
| TensorFlow, oneDNN nedeniyle sonuçlarda küçük yuvarlama farkları olabileceği uyarısını verdi | Yeniden yükleme testinde hatalar küçük bir toleransla karşılaştırıldı; en büyük fark 4,7e-07 çıktı |

## Üretilen kod üzerindeki düzenlemeler

Yapay zekânın ürettiği kodlar ilk çalıştırmada hatasız tamamlandı; sonrasında kodda elle değişiklik yapılmadı. Bu dosyanın bu bölümü de yapay zekâ yardımıyla, çalışma sırasında yaşanan gerçek sorunlardan yazıldı.
