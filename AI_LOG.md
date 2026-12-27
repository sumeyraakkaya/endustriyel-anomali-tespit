# Yapay Zekâ Kullanım Kaydı

**Hazırlayan:** Hatice Sümeyra Akkaya
**Yardım aldığım araç:** Claude

## Yapay zekâdan nasıl yararlandım

Bu projeyi Claude'dan yardım alarak hazırladım. Ödev yönergesini verdim; kodları, grafikleri ve metinlerin taslağını Claude ile oluşturdum. Üretilen kodda sonradan elle değişiklik yapmadım. README'deki sayılar kodun gerçek çalışma çıktılarıdır.

## Çalışma sırasında çıkan sorunlar

| Sorun | Çözüm |
|---|---|
| Bilgisayarımda `python` komutu bulunamadı | Kurulu sürüm `py -3.12` ile çalıştırıldı |
| `No module named 'pandas'` hatası çıktı | Paketler ayrı bir sanal ortama kuruldu, sürümler `requirements.txt` içine yazıldı |
| MSE, MAE ve Huber kayıpları farklı ölçekte olduğu için doğrudan karşılaştırılamadı | Üç modelde de kayıt başına MSE ortak ölçü olarak kullanıldı |
| Doğrulamada Model A, testte Model B önde çıktı | Ödevin ölçütü doğrulama hatası olduğu için Model A kaydedildi |
| Yeniden yüklenen modelde küçük yuvarlama farkları görülebiliyordu | Tahminler küçük bir toleransla karşılaştırıldı; en büyük fark 4,7e-07 |

## Projedeki önemli kararlar

- Sensörler birbiriyle ilişkili üretildi; bağımsız altı değişken 3 nörona sıkıştırılamazdı.
- Arşivdeki A-102, A-104, A-105, A-106 ve A-108 kayıtları başka projelere ait olduğu için uygulanmadı.
- Tüm sensörlerin sıfır olması arıza değil, kontrollü hata olarak ele alındı.

## Doğrulama yöntemleri

- Kayıt sayıları ve normal değer aralıkları kodla kontrol edildi.
- Parametre sayısı formülle hesaplandı: 6.217, `model.summary()` ile aynı.
- `test_system.py` içindeki 9 kontrolün tamamı geçti.
- Kaydedilen model yeniden yüklendi; 450 tahminin tamamı eşleşti.
