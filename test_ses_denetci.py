# -*- coding: utf-8 -*-
"""python -m pytest -q  ya da  python test_ses_denetci.py

Yapay sesler üretip denetçinin her durumu doğru tanıdığını sınar. Gerçek bir TTS modeli gerekmez."""
import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from ses_denetci import denetle, karsilastir

SR = 24000


def _yaz(yol, x):
    x = np.clip(x, -1, 1)
    with wave.open(yol, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def _konusma(sure, genlik=0.3):
    """Konuşmaya benzeyen sinyal: değişen perdeli ton, hece hece genlik dalgası."""
    t = np.arange(int(SR * sure)) / SR
    perde = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    ton = np.sin(2 * np.pi * np.cumsum(perde) / SR) + 0.4 * np.sin(4 * np.pi * np.cumsum(perde) / SR)
    zarf = 0.55 + 0.45 * np.abs(np.sin(2 * np.pi * 2.5 * t))
    return genlik * ton * zarf / 1.4


def _sus(sure):
    return np.zeros(int(SR * sure))


def _sondan_sondur(x, sure=0.15):
    n = int(SR * sure)
    y = x.copy()
    y[-n:] *= np.linspace(1, 0, n) ** 2
    return y


DURUMLAR = {
    "temiz": lambda: np.concatenate([_sus(0.1), _sondan_sondur(_konusma(1.5)), _sus(0.12)]),
    "kesik_son": lambda: np.concatenate([_sus(0.1), _konusma(1.5)]),
    "kirpik": lambda: np.concatenate([_sus(0.1), _sondan_sondur(_konusma(1.5, genlik=1.6)), _sus(0.12)]),
    "ic_sessizlik": lambda: np.concatenate([_sus(0.1), _konusma(0.6), _sus(1.6), _sondan_sondur(_konusma(0.6)), _sus(0.12)]),
    "kisik": lambda: np.concatenate([_sus(0.1), _sondan_sondur(_konusma(1.5, genlik=0.025)), _sus(0.12)]),
    "bos": lambda: _sus(1.0),
}
BEKLENEN = {"temiz": "temiz", "kesik_son": "sorunlu", "kirpik": "sorunlu", "ic_sessizlik": "sinirda",
            "kisik": "sinirda", "bos": "sorunlu"}


def test_durumlar():
    d = tempfile.mkdtemp()
    try:
        for ad, uret in DURUMLAR.items():
            yol = os.path.join(d, ad + ".wav")
            _yaz(yol, uret())
            s = denetle(yol)
            assert s["durum"] == BEKLENEN[ad], (ad, s)
    finally:
        shutil.rmtree(d)


def test_mp3():
    if not shutil.which("ffmpeg"):
        return
    d = tempfile.mkdtemp()
    try:
        for ad in ("temiz", "kesik_son"):
            w = os.path.join(d, ad + ".wav")
            m = os.path.join(d, ad + ".mp3")
            _yaz(w, DURUMLAR[ad]())
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "64k", m], check=True)
            assert denetle(m)["durum"] == BEKLENEN[ad], ad
    finally:
        shutil.rmtree(d)


def test_karsilastir():
    k = karsilastir("Ben Odug!", "Ben Oduk.")
    assert k["degisen"] == [("odug", "oduk")] and not k["son_sozcuk_duyuldu"], k
    k = karsilastir("Mor lahana suyuna limon damlatırsak rengi ne olur?", "Mor lahana suyuna limon damlatırsak rengi ne olur")
    assert k["benzerlik"] == 1.0 and k["son_sozcuk_duyuldu"], k
    k = karsilastir("Kristaller yavaş yavaş büyür ve parlar.", "Kristaller yavaş yavaş büyür ve")
    assert k["eksik"] == ["parlar"] and not k["son_sozcuk_duyuldu"], k
    k = karsilastir("İSTANBUL'DA KAR", "istanbul'da kar")
    assert k["benzerlik"] == 1.0, k


if __name__ == "__main__":
    hata = 0
    for ad, f in list(globals().items()):
        if ad.startswith("test_"):
            try:
                f()
                print("✓", ad)
            except AssertionError as e:
                hata += 1
                print("✗", ad, e)
    raise SystemExit(1 if hata else 0)
