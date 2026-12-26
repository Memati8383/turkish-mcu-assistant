# Türkçe MCU Asistanı

ESP32 ve ESP8266 (NodeMCU) için çevrimdışı, küçük bir Türkçe niyet sınıflandırıcı.
Seri porttan bir cümle alır, niyeti bulur ve hazır yanıtı basar.

Model: karakter 2–4 gram, FNV-1a ile 2048 kovaya hashing, doğrusal softmax, int8 nicemleme.
Ağırlıklar 51.200 bayttır ve flash'ta (`PROGMEM`) durur. Cihazda harici kütüphane yoktur.

## Klasörler

```
firmware/assistant/     Arduino sketch klasörü (tek başına derlenir)
  assistant.ino         yalnız seri giriş/çıkış
  classifier.h/.cpp     Arduino'dan bağımsız çekirdek + kural katmanı
  line_reader.h         CR/LF, zaman aşımı, uzun satır
  assistant_model.h     train.py üretir (elle düzenlemeyin)
asistan_core.py         tek Python modülü: normalizasyon, özellik, kural, karar
train.py                dev'de seçim + train+dev ile eğitim
tahmin.py               stdin -> satır başına niyet adı / bilinmiyor
degerlendir.py          etiketli dosyada ölçüm ve kabul kriterleri
veri_kontrol.py         setler arasında aynı/neredeyse aynı cümle denetimi
test_stress.py          teşhis testi (başarısızsa çıkış kodu 1)
test_windows.py         bilgisayarda etkileşimli deneme
tests/                  pytest testleri; qemu_esp32.py emülatör denetimi
veri/                   asistan.json (niyet + yanıt), train, dev, test, mevcut_testler
```

Arduino IDE sketch klasörü dışındaki dosyaları görmediği için başlık `firmware/assistant/` içine yazılıyor.

## Kurulum

Python 3.10 veya üstü gerekir.

```
pip install -r requirements.txt
```

`g++` isteğe bağlıdır. Yoksa C++ testleri "ATLANDI" diye atlanır.

## Eğitim

```
python train.py
```

Örnek cümleler `veri/train.json` ve `veri/dev.json` içindedir. Yanıtlar ve niyet adları
`veri/asistan.json`'dan okunur; oradaki `examples` alanı eğitimde **kullanılmaz**.
Cümle ekledikten sonra sırayla `python veri_kontrol.py`, `python train.py`, `pytest` çalıştırın.
`veri/test.json` dondurulmuştur (SHA-256 ile denetlenir); eğitime veya ayara sokmayın.

## Test

```
pytest                                   # hepsi
python test_stress.py
python degerlendir.py --hatalar          # veri/test.json
python degerlendir.py benim_setim.json   # kendi setiniz: {"niyet": ["cümle", ...]}
echo "ledi aç" | python tahmin.py
```

Windows PowerShell, başka programa metin aktarırken Türkçe harfleri bozabilir. Önce
`$OutputEncoding = [Text.Encoding]::UTF8` çalıştırın ya da `cmd` içinde
`python tahmin.py < cumleler.txt` kullanın.

## Karta yükleme

Arduino IDE'de `firmware/assistant/assistant.ino` dosyasını açın. Kart olarak
"ESP32 Dev Module" ya da "NodeMCU 1.0" seçin, yükleyin. Serial Monitor: **115200 baud**.

`arduino-cli` ile (port adını kendinize göre değiştirin):

```
arduino-cli compile --fqbn esp8266:esp8266:nodemcuv2 firmware/assistant
arduino-cli upload  --fqbn esp8266:esp8266:nodemcuv2 -p COM3 firmware/assistant
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/assistant
arduino-cli upload  --fqbn esp32:esp32:esp32 -p COM3 firmware/assistant
```

Bir mesaj en çok 192 bayttır. Fazlası karakter bölünmeden kesilir ve uyarı basılır.
Satır sonu gelmezse ("No line ending") mesaj 1 saniye sonra işlenir.

## ESP32'yi emülatörde denemek (isteğe bağlı)

```
arduino-cli compile --fqbn esp32:esp32:esp32 --build-path build firmware/assistant
python tests/qemu_esp32.py build/assistant.ino.merged.bin --qemu /yol/qemu-system-xtensa
```

QEMU: <https://github.com/espressif/qemu/releases>

## Karar kuralları

1. Modelin en yüksek sınıfı `bilinmeyen` ise ya da softmax olasılığı eşiğin altındaysa: bilinmiyor.
2. LED aç/söndür yanıtı yalnız cümlede LED, ışık, lamba, ampul, GPIO ya da pin geçiyorsa verilir.
3. Fiil ve olumsuzluk kuralı (kelime listeleri `classifier.cpp`, `LEX_*`):
   - "ledi aç", "ışığı yakar mısın" -> yakma; "ledi kapat" -> söndürme.
   - "yakma değil söndür" -> söndürme.
   - Olumsuz emir istenen duruma çevrilir: "ledi yakma" -> söndürme, "sakın kapatma" -> yakma.
   - "led yakma" (belirtme eki yok) ad sayılır: "LED nasıl yakılır".
   - Çelişen istek ("yanıp sönsün") -> bilinmiyor.

## Ölçülen sonuçlar

`veri/test.json` (296 kapsam içi, 122 kapsam dışı), nicemlenmiş model, cihaz eşiği:

| Ölçüt | Önce | Sonra | Hedef |
|---|---|---|---|
| Kapsam içi doğru niyet | %66,6 | %94,3 | >= %90 |
| Kapsam içi yanlış niyetle cevap | %28,7 | %0,7 | <= %5 |
| Kapsam dışı cümleye cevap | %77,9 | %1,6 | <= %10 |
| LED aç/kapat zıt eylem | 5 | 0 | 0 |

**Bu sayıları iyimser okuyun.** Test, train ve dev cümlelerini aynı yazar (Claude) yazdı.
Gerçek kullanıcı cümleleriyle sonuç büyük olasılıkla daha düşük olur.
`degerlendir.py` ile kendi setinizde ölçün.

## Model seçimi (yalnız dev)

LR 0,05 ve L2 0,001 kısa bir dev denemesiyle sabitlendi. Izgara: kova, epoch, güven
ölçüsü, `bilinmeyen` sınıfının kayıp ağırlığı ve eşik. Dev hata kategorilerine bakılarak
eğitime genel örnekler eklendi; bu yüzden dev sayıları da iyimserdir.

```
Dev: 328 kapsam içi, 154 kapsam dışı. Sınır: yanlış <= %4, kapsam dışı cevap <= %8, LED zıt = 0
Her satır: o kova/epoch/ölçü için en iyi bilinmeyen ağırlığı ve eşik.
kova  epoch  ölçü      ağırlık   eşik  doğru%  yanlış%  KD-cevap%  LED-zıt  sınır içi
 512     50  marj         1.00  0.350    83.5      0.6        6.5        0  evet
 512     50  olasilik     0.25  0.490    87.5      1.2        7.1        0  evet
 512    100  marj         1.00  0.150    84.1      1.5        7.8        0  evet
 512    100  olasilik     0.25  0.450    88.7      1.2        7.8        0  evet
 512    200  marj         1.00  0.000    85.4      2.7        7.8        0  evet
 512    200  olasilik     0.25  0.445    88.4      1.2        7.8        0  evet
 512    300  marj         0.50  0.350    86.0      1.8        7.8        0  evet
 512    300  olasilik     0.50  0.445    87.8      1.5        7.8        0  evet
 512    500  marj         0.25  0.700    88.1      1.2        7.8        0  evet
 512    500  olasilik     0.50  0.430    88.1      1.8        7.1        0  evet
 512    800  marj         0.25  0.650    88.1      1.8        7.8        0  evet
 512    800  olasilik     0.50  0.400    88.4      1.8        7.8        0  evet
1024     50  marj         0.25  0.300    92.1      1.8        7.1        0  evet
1024     50  olasilik     0.25  0.250    94.5      1.8        7.8        0  evet
1024    100  marj         0.25  0.100    94.5      1.8        7.8        0  evet
1024    100  olasilik     0.25  0.330    95.1      1.8        4.5        0  evet
1024    200  marj         0.25  0.200    94.5      2.1        7.1        0  evet
1024    200  olasilik     0.25  0.315    95.1      1.8        6.5        0  evet
1024    300  marj         0.25  0.000    95.4      2.1        7.8        0  evet
1024    300  olasilik     0.25  0.290    95.4      2.1        7.1        0  evet
1024    500  marj         0.25  0.000    95.4      2.4        7.1        0  evet
1024    500  olasilik     0.25  0.310    95.4      2.4        5.8        0  evet
1024    800  marj         0.25  0.000    95.7      2.1        7.1        0  evet
1024    800  olasilik     0.25  0.310    95.7      2.1        5.8        0  evet
2048     50  marj         0.25  0.200    95.1      1.5        7.1        0  evet
2048     50  olasilik     0.25  0.335    96.0      1.5        5.8        0  evet
2048    100  marj         0.25  0.000    95.7      1.8        7.1        0  evet
2048    100  olasilik     0.25  0.325    95.7      1.5        4.5        0  evet
2048    200  marj         0.25  0.100    96.0      2.1        7.1        0  evet
2048    200  olasilik     0.25  0.325    96.0      1.5        5.2        0  evet  <== SEÇİLDİ
2048    300  marj         0.25  0.150    95.7      2.1        5.2        0  evet
2048    300  olasilik     0.25  0.330    95.7      1.8        5.2        0  evet
2048    500  marj         0.25  0.100    95.7      2.1        5.8        0  evet
2048    500  olasilik     0.25  0.320    95.7      2.1        5.8        0  evet
2048    800  marj         0.25  0.150    95.7      2.1        5.8        0  evet
2048    800  olasilik     0.25  0.320    95.7      2.1        5.8        0  evet
```
