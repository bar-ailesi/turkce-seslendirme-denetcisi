# -*- coding: utf-8 -*-
"""Türkçe Seslendirme Denetçisi (Bar Evreni, açık kaynak).

Metinden sese (TTS) üretilmiş ses dosyalarını yayına çıkmadan önce denetler:
  - son kesik:      cümlenin sonu yarıda kesilmiş mi (son 60 ms'nin gücü / bütün sesin gücü)
  - baş kesik:      ses hazırlıksız, sert bir başlangıçla mı açılıyor
  - kırpılma:       ses tavana vurmuş mu (cızırtı)
  - uzun sessizlik: cümle içinde ya da başta/sonda gereğinden uzun boşluk var mı
  - seviye:         ses çok kısık ya da çok yüksek mi
  - metin karşılaştırma (isteğe bağlı): ses Whisper ile yeniden dinlenir, beklenen metinle
    karşılaştırılır; yutulan, eksik ya da fazladan sözcükler listelenir.

Eşikler Bar Evreni'nin kendi Türkçe seslerinde ayarlandı: eski bir üretim yolundan çıkan 120 cümlenin
24'ünü "kesik" buldu (kulakla ve Whisper ile bulunan 26'ydı); düzeltilmiş yoldan çıkan 300'den fazla
seste hiç kesik bulmadı.

Gerekenler: numpy. WAV dışındaki biçimler (mp3, ogg, m4a…) için ffmpeg. Metin karşılaştırma için
faster-whisper (pip install faster-whisper). okut.py (Türkçe Okunuş Sözlüğü) yanındaysa beklenen metin
karşılaştırmadan önce okunuşa çevrilir; "%59" ile "yüzde elli dokuz" eşit sayılır.

Kullanım:
    python ses_denetci.py ses1.wav ses2.mp3 ...
    python ses_denetci.py klasor/                         # klasördeki bütün sesler
    python ses_denetci.py ses.wav --metin "Beklenen cümle."
    python ses_denetci.py klasor/ --liste metinler.csv    # dosya,metin sütunları
    python ses_denetci.py klasor/ --json rapor.json

    from ses_denetci import denetle
    denetle("ses.wav")   # {'durum': 'temiz'|'sinirda'|'sorunlu', 'olcumler': {...}, 'sorunlar': [...]}

Çıkış kodu: 0 hepsi temiz, 1 sınırda olan var, 2 sorunlu olan var.
"""
import argparse
import csv
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import wave

import numpy as np

SURUM = "1.0"
SES_UZANTI = (".wav", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".flac", ".webm")

# Eşikler (oran = son 60 ms'nin RMS'i / bütün sesin RMS'i)
SON_TEMIZ = 0.04
SON_KESIK = 0.08
BAS_KESIK = 0.35          # ilk 20 ms'nin RMS'i / bütün sesin RMS'i
KIRPILMA_ORANI = 0.001    # örneklerin %0,1'inden fazlası tavanda
SESSIZ_DB = -45.0         # bundan kısık 20 ms'lik pencereler sessiz sayılır
ICERDE_UZUN = 1.2         # cümle içinde bundan uzun sessizlik (saniye)
UCTA_UZUN = 1.5           # başta ya da sonda bundan uzun sessizlik (saniye)
KISIK_DB = -35.0
YUKSEK_DB = -6.0


# ---------------------------------------------------------------- okuma
def oku(yol, ornekleme=24000):
    """Sesi tek kanallı float32 dizisine çevirir: (örnekler, örnekleme hızı)."""
    if yol.lower().endswith(".wav"):
        try:
            with wave.open(yol) as w:
                n, sr, ch, sw = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
                ham = w.readframes(n)
            if sw in (2, 4):
                x = np.frombuffer(ham, dtype=np.int16 if sw == 2 else np.int32).astype(np.float32)
                x = x.reshape(-1, ch).mean(axis=1) / (32768.0 if sw == 2 else 2147483648.0)
                return x, sr
        except (wave.Error, EOFError):
            pass                                   # float WAV gibi biçimleri ffmpeg okusun
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Bu biçim için ffmpeg gerekli: " + yol)
    cikti = subprocess.run(["ffmpeg", "-v", "error", "-i", yol, "-ac", "1", "-ar", str(ornekleme),
                            "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(cikti, dtype=np.float32).copy(), ornekleme


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def _db(v):
    return float(20.0 * np.log10(max(v, 1e-9)))


# ---------------------------------------------------------------- ölçümler
def olc(x, sr):
    """Sinyal ölçümlerini döndürür (metinden bağımsız)."""
    genel = _rms(x) + 1e-9
    son = _rms(x[-int(sr * 0.06):]) / genel
    bas = _rms(x[:int(sr * 0.02)]) / genel
    tepe = float(np.max(np.abs(x))) if len(x) else 0.0
    kirpik = float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0
    # 20 ms'lik pencerelerle sessizlik haritası
    p = max(1, int(sr * 0.02))
    k = len(x) // p
    pencere = x[:k * p].reshape(k, p) if k else np.zeros((0, p))
    seviye = 20 * np.log10(np.sqrt(np.mean(pencere.astype(np.float64) ** 2, axis=1)) + 1e-9) if k else np.array([])
    sessiz = seviye < SESSIZ_DB
    bas_sessiz = int(np.argmax(~sessiz)) if (~sessiz).any() else k
    son_sessiz = int(np.argmax(~sessiz[::-1])) if (~sessiz).any() else k
    en_uzun, run = 0, 0
    for s in sessiz[bas_sessiz:k - son_sessiz]:
        run = run + 1 if s else 0
        en_uzun = max(en_uzun, run)
    return {
        "sure_sn": round(len(x) / sr, 3),
        "son_orani": round(son, 3),
        "bas_orani": round(bas, 3),
        "seviye_db": round(_db(genel), 1),
        "tepe_db": round(_db(tepe), 1),
        "kirpilma_orani": round(kirpik, 5),
        "bas_sessizlik_sn": round(bas_sessiz * p / sr, 2),
        "son_sessizlik_sn": round(son_sessiz * p / sr, 2),
        "en_uzun_ic_sessizlik_sn": round(en_uzun * p / sr, 2),
    }


def yorumla(o):
    """Ölçümlerden durum, sorun listesi ve durumu değiştirmeyen bilgi notları çıkarır."""
    sorunlar, sinirda, bilgi = [], [], []
    if o["sure_sn"] < 0.15 or o["seviye_db"] < -70:
        return "sorunlu", ["ses yok ya da çok kısa"], []
    if o["son_orani"] > SON_KESIK:
        sorunlar.append(f"sonu kesik görünüyor (son oranı {o['son_orani']})")
    elif o["son_orani"] > SON_TEMIZ:
        sinirda.append(f"sonu sınırda, dinleyip karar verin (son oranı {o['son_orani']})")
    if o["bas_orani"] > BAS_KESIK and o["bas_sessizlik_sn"] == 0:
        bilgi.append("başta hiç sessizlik yok; ses doğrudan başlıyor (baştaki sessizlik kırpıldıysa normaldir, "
                     "ilk sesin yutulmadığını dinleyerek doğrulayın)")
    if o["kirpilma_orani"] > KIRPILMA_ORANI:
        sorunlar.append(f"kırpılma var: örneklerin %{o['kirpilma_orani'] * 100:.2f}'i tavanda")
    if o["en_uzun_ic_sessizlik_sn"] > ICERDE_UZUN:
        sinirda.append(f"cümle içinde {o['en_uzun_ic_sessizlik_sn']} sn sessizlik")
    if o["bas_sessizlik_sn"] > UCTA_UZUN or o["son_sessizlik_sn"] > UCTA_UZUN:
        sinirda.append("başta ya da sonda uzun sessizlik")
    if o["seviye_db"] < KISIK_DB:
        sinirda.append(f"ses kısık ({o['seviye_db']} dBFS)")
    elif o["seviye_db"] > YUKSEK_DB:
        sinirda.append(f"ses çok yüksek ({o['seviye_db']} dBFS)")
    durum = "sorunlu" if sorunlar else ("sinirda" if sinirda else "temiz")
    return durum, sorunlar + sinirda, bilgi


# ---------------------------------------------------------------- metin karşılaştırma
_OKUT = None


def _okunus(metin):
    """okut.py yanındaysa metni okunuşa çevirir; yoksa olduğu gibi bırakır."""
    global _OKUT
    if _OKUT is None:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from okut import okut as _o
            _OKUT = _o
        except Exception:
            _OKUT = False
    return _OKUT(metin) if _OKUT else metin


def sozcukler(metin):
    m = metin.replace("İ", "i").replace("I", "ı").lower()
    m = m.replace("â", "a").replace("î", "i").replace("û", "u")
    return re.findall(r"[a-zçğıöşü0-9]+", m)


def karsilastir(beklenen, duyulan):
    """Beklenen metinle duyulan metni sözcük sözcük karşılaştırır."""
    b, d = sozcukler(_okunus(beklenen)), sozcukler(_okunus(duyulan))
    eslesme = difflib.SequenceMatcher(a=b, b=d, autojunk=False)
    eksik, fazla, degisen = [], [], []
    for tur, i1, i2, j1, j2 in eslesme.get_opcodes():
        if tur == "delete":
            eksik += b[i1:i2]
        elif tur == "insert":
            fazla += d[j1:j2]
        elif tur == "replace":
            degisen.append((" ".join(b[i1:i2]), " ".join(d[j1:j2])))
    hata = len(eksik) + len(fazla) + sum(max(len(x.split()), len(y.split())) for x, y in degisen)
    return {
        "benzerlik": round(eslesme.ratio(), 3),
        "sozcuk_hata_orani": round(hata / max(1, len(b)), 3),
        "eksik": eksik, "fazla": fazla, "degisen": degisen,
        "son_sozcuk_duyuldu": bool(b) and bool(d) and b[-1] == d[-1],
    }


_MODEL = None


def dinle(yol, model="small"):
    """Sesi faster-whisper ile Türkçe olarak yazıya döker."""
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel(model, device="cpu", compute_type="int8")
    parcalar, _ = _MODEL.transcribe(yol, language="tr", beam_size=5, condition_on_previous_text=False)
    return " ".join(p.text.strip() for p in parcalar).strip()


# ---------------------------------------------------------------- ana işlev
def denetle(yol, metin=None, whisper_modeli="small"):
    """Tek bir ses dosyasını denetler."""
    x, sr = oku(yol)
    o = olc(x, sr)
    durum, sorunlar, bilgi = yorumla(o)
    sonuc = {"dosya": yol, "durum": durum, "olcumler": o, "sorunlar": sorunlar, "bilgi": bilgi}
    if metin:
        try:
            duyulan = dinle(yol, whisper_modeli)
        except ImportError:
            sonuc["metin"] = {"uyari": "Metin karşılaştırma için: pip install faster-whisper"}
            return sonuc
        k = karsilastir(metin, duyulan)
        k["beklenen"], k["duyulan"] = metin, duyulan
        sonuc["metin"] = k
        if k["sozcuk_hata_orani"] > 0.25 or not k["son_sozcuk_duyuldu"]:
            sorunlar.append("söylenen, metinle uyuşmuyor" + (" (son sözcük duyulmadı)" if not k["son_sozcuk_duyuldu"] else ""))
            sonuc["durum"] = "sorunlu"
        elif k["eksik"] or k["degisen"]:
            sorunlar.append("bazı sözcükler farklı duyuldu: " + ", ".join(k["eksik"] + [f"{a}→{b}" for a, b in k["degisen"]]))
            if sonuc["durum"] == "temiz":
                sonuc["durum"] = "sinirda"
    return sonuc


def _dosyalari_topla(yollar):
    for y in yollar:
        if os.path.isdir(y):
            for ad in sorted(os.listdir(y)):
                if ad.lower().endswith(SES_UZANTI):
                    yield os.path.join(y, ad)
        else:
            yield y


def main(argv=None):
    ap = argparse.ArgumentParser(description="Türkçe Seslendirme Denetçisi")
    ap.add_argument("yollar", nargs="+", help="ses dosyaları ya da klasörler")
    ap.add_argument("--metin", help="tek dosya için beklenen metin")
    ap.add_argument("--liste", help="dosya,metin sütunlu CSV (dosya adı ya da yolu)")
    ap.add_argument("--json", help="raporu JSON olarak bu dosyaya yaz")
    ap.add_argument("--model", default="small", help="faster-whisper modeli (varsayılan: small)")
    a = ap.parse_args(argv)
    metinler = {}
    if a.liste:
        with open(a.liste, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                metinler[os.path.basename(r["dosya"])] = r["metin"]
    rapor, en_kotu = [], 0
    for yol in _dosyalari_topla(a.yollar):
        metin = a.metin or metinler.get(os.path.basename(yol))
        try:
            s = denetle(yol, metin, a.model)
        except Exception as e:
            s = {"dosya": yol, "durum": "sorunlu", "sorunlar": [f"okunamadı: {e}"], "olcumler": {}}
        rapor.append(s)
        kod = {"temiz": 0, "sinirda": 1, "sorunlu": 2}[s["durum"]]
        en_kotu = max(en_kotu, kod)
        etiket = {"temiz": "TEMİZ", "sinirda": "SINIRDA", "sorunlu": "SORUNLU"}[s["durum"]]
        print(f"{etiket:8} {os.path.basename(yol)}" + (f"  — {'; '.join(s['sorunlar'])}" if s["sorunlar"] else ""))
    sayac = {d: sum(1 for s in rapor if s["durum"] == d) for d in ("temiz", "sinirda", "sorunlu")}
    print(f"\n{len(rapor)} dosya: {sayac['temiz']} temiz, {sayac['sinirda']} sınırda, {sayac['sorunlu']} sorunlu")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"surum": SURUM, "ozet": sayac, "dosyalar": rapor}, f, ensure_ascii=False, indent=1)
    return en_kotu


if __name__ == "__main__":
    sys.exit(main())
