# Türkçe Seslendirme Denetçisi

Yapay zekâ ile üretilmiş Türkçe sesleri (TTS) yayına çıkmadan önce denetler. Cümlenin yarıda kesilen sonunu, tavana vuran cızırtıyı, araya giren uzun boşlukları, çok kısık ya da çok yüksek sesi yakalar. İsterseniz sesi Whisper ile yeniden dinletip beklenen metinle sözcük sözcük karşılaştırır.

**Hemen deneyin:** [bar-ailesi.github.io/turkce-seslendirme-denetcisi](https://bar-ailesi.github.io/turkce-seslendirme-denetcisi/). Ses dosyalarınızı sayfaya bırakın; dosyalar bilgisayarınızdan çıkmaz.

## Neden?

Türkçe ses motorları bazen cümlenin son hecesini yutar ya da sesi yarıda keser. Bir videoda bu, izleyicinin hemen fark ettiği bir pürüzdür. Yüzlerce sesi tek tek dinlemek yerine bu araç saniyeler içinde hangilerinin dinlenmesi gerektiğini söyler.

Eşikler Bar Evreni'nin kendi Türkçe seslerinde ayarlandı:

| Ses kümesi | Dosya | Kesik bulunan |
|---|---|---|
| Eski üretim yolu (çocuk bilim uygulaması Odug'un ilk sesleri) | 120 | 24 (kulakla ve Whisper ile bulunan: 26) |
| Düzeltilmiş üretim yolu | 448 | 0 |

## Kurulum ve kullanım

```bash
pip install numpy               # zorunlu
pip install faster-whisper      # isteğe bağlı: metin karşılaştırma
# WAV dışındaki biçimler (mp3, ogg, m4a…) için ffmpeg kurulu olmalı
```

```bash
python ses_denetci.py ses1.wav ses2.mp3          # dosyaları denetle
python ses_denetci.py klasor/                    # klasördeki bütün sesler
python ses_denetci.py ses.wav --metin "Mor lahana suyuna limon damlatırsak rengi ne olur?"
python ses_denetci.py klasor/ --liste metinler.csv --json rapor.json
```

```
SORUNLU  odug_kmd_16.wav  — sonu kesik görünüyor (son oranı 0.212)
TEMİZ    odug_kmduz2_01.wav
TEMİZ    d_01.mp3

3 dosya: 2 temiz, 0 sınırda, 1 sorunlu
```

Çıkış kodu: `0` hepsi temiz, `1` sınırda olan var, `2` sorunlu olan var. Böylece bir üretim hattında sorunlu sesler otomatik olarak yeniden üretilebilir.

`--liste` için CSV biçimi: `dosya,metin` sütunları (dosya adı ya da yolu).

Python'dan:

```python
from ses_denetci import denetle, karsilastir

denetle("ses.wav")
# {'durum': 'sorunlu', 'sorunlar': ['sonu kesik görünüyor (son oranı 0.212)'], 'olcumler': {...}, 'bilgi': []}

karsilastir("Ben Odug!", "Ben Oduk.")
# {'benzerlik': 0.5, 'degisen': [('odug', 'oduk')], 'son_sozcuk_duyuldu': False, ...}
```

## Neye bakar?

| Ölçüm | Nasıl | Eşik |
|---|---|---|
| Son kesik | Son 60 ms'nin RMS'i / bütün sesin RMS'i. Doğal biten cümlede son sessizleşir, kesilen cümlede güçlü kalır. | > 0,08 kesik · 0,04–0,08 sınırda |
| Kırpılma | Tavana (±1,0) vuran örneklerin oranı | > %0,1 |
| Uzun sessizlik | 20 ms'lik pencereler, −45 dBFS altı sessiz sayılır | içeride > 1,2 sn · başta/sonda > 1,5 sn |
| Seviye | Ortalama RMS | < −35 dBFS kısık · > −6 dBFS yüksek |
| Metin (isteğe bağlı) | Whisper ile yeniden dinleme, sözcük sözcük karşılaştırma | sözcük hata oranı > %25 ya da son sözcük duyulmadıysa sorunlu |

Başta hiç sessizlik olmaması durumu değiştirmez, yalnız bilgi notu olarak yazılır: baştaki sessizlik bilerek kırpılmış olabilir.

### Türkçe Okunuş Sözlüğü ile birlikte

[Türkçe Okunuş Sözlüğü](https://github.com/bar-ailesi/turkce-okunus-sozlugu)'ndeki `okut.py` ve `okunus.csv` bu klasöre konursa, metin karşılaştırmadan önce iki taraf da okunuşa çevrilir. Böylece "%59" ile Whisper'ın yazdığı "yüzde elli dokuz", "ChatGPT" ile "çet ci pi ti" eşit sayılır. Sözlük sese **giden** metni düzeltir, denetçi sesten **çıkanı** kontrol eder.

## Sınırlar

- Son kesik ölçümü, sesin dosyanın sonunda kesildiğini yakalar. Ses içeride bir sözcüğü yutup sonra düzgün bitiyorsa sinyal ölçümü bunu göremez; bunun için metin karşılaştırmayı kullanın.
- Metin karşılaştırma Whisper'ın doğruluğuna bağlıdır; Whisper'ın kendi hataları da "farklı duyuldu" diye görünebilir. Sonuç kesin karar değil, dinlenecekleri ayıklayan bir süzgeçtir.
- Bu depodaki testler metin karşılaştırma mantığını gerçek Whisper modeli olmadan, örnek metinlerle sınar.
- Eşikler bir Türkçe erkek sesiyle (24 kHz) ayarlandı. Farklı ses ve motorlarda ince ayar gerekebilir; değerler `ses_denetci.py`'nin başındadır.

## Dosyalar

| Dosya | İş |
|---|---|
| `ses_denetci.py` | Denetçi (`denetle`, `olc`, `karsilastir`, komut satırı) |
| `test_ses_denetci.py` | Yapay seslerle testler: temiz, kesik, kırpık, iç sessizlik, kısık, boş, mp3 (`python -m pytest -q`) |
| `index.html` | Tarayıcı sayfası; aynı ölçümler ve eşikler (96 gerçek seste Python sürümüyle aynı sonuç) |

## Katkı

Yanlış alarm ya da kaçırılan bir kesik bulursanız bir Issue açın; mümkünse ses dosyasını ve hangi motorla üretildiğini ekleyin. Başka Türkçe seslerle ayar önerileri de memnuniyetle karşılanır.

## Lisans

Apache-2.0.

Hazırlayan: **Bar Evreni** · insanlara yardım için geliştirilen Türkçe yapay zekâ · [@bar.evreni](https://www.instagram.com/bar.evreni/)

Diğer araçlar: [Türkçe Okunuş Sözlüğü](https://github.com/bar-ailesi/turkce-okunus-sozlugu) · [Odug: çocuklar için bilim](https://bar-ailesi.github.io/odug/) · [Türkçe Gizli Komut Dedektörü](https://huggingface.co/spaces/barevreni/turkce-gizli-komut-dedektoru)

Bar Ailesi'nin bütün araçları: **[bar-ailesi.github.io](https://bar-ailesi.github.io/)**
