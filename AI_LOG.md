# Yapay Zekâ Kullanım Kaydı

**Hazırlayan:** Hatice Sümeyra Akkaya
**Yardım aldığım araç:** Claude

## Yaptığım düzenlemeler

**1. Düşük basınç testini ekledim.** Veri setinde basınç kaçağı arızası vardı, ancak sistem testlerinde bunu deneyen bir senaryo yoktu. `test_system.py` dosyasına şu satırı ekledim:

```python
check("Düşük basınç", {**NORMAL, "Pressure": 1.0}, "ANOMALİ")
```

Normal basınç aralığı 2–5 olduğu için 1,0 değerinin arıza sayılmasını bekledim.

**2. Testleri kendi bilgisayarımda çalıştırdım.** Eklediğim senaryo anomali olarak bulundu (hata 3,8160, eşik 0,0327). Benim eklediğimle birlikte 10 kontrolün tamamı geçti.

**3. Bu dosyayı düzenlettim.** İlk taslakta benim yaptıklarım yer almıyordu; yeniden yazılmasını istedim.

## Yapay zekâdan nasıl yararlandım

Ödev yönergesini Claude'a verdim. Kodların ilk hâlini, grafikleri ve metin taslaklarını Claude hazırladı. Eklediğim test için de Claude'un verdiği örnekten yararlandım. README'deki sayılar kodun gerçek çalışma çıktılarıdır.

## Çalışma sırasında karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| Bilgisayarımda `python` komutu bulunamadı | Kurulu sürüm `py -3.12` ile çalıştırıldı |
| `No module named 'pandas'` hatası çıktı | Paketler ayrı bir sanal ortama kuruldu, sürümler `requirements.txt` içine yazıldı |
| Testleri çalıştırınca TensorFlow'un oneDNN uyarısı çıktı | Bunun hata değil, küçük yuvarlama farkı uyarısı olduğu görüldü; tahminler toleransla karşılaştırıldı, en büyük fark 4,7e-07 |
| MSE, MAE ve Huber kayıpları farklı ölçekte olduğu için doğrudan karşılaştırılamadı | Üç modelde de kayıt başına MSE ortak ölçü olarak kullanıldı |
| Doğrulamada Model A, testte Model B önde çıktı | Ödevin ölçütü doğrulama hatası olduğu için Model A kaydedildi |

## Doğrulama yöntemleri

- Kayıt sayıları ve normal değer aralıkları kodla kontrol edildi.
- Parametre sayısı formülle hesaplandı: 6.217, `model.summary()` ile aynı.
- `test_system.py` içindeki 10 kontrolün tamamı geçti.
- Kaydedilen model yeniden yüklendi; 450 tahminin tamamı eşleşti.
