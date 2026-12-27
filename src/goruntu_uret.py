"""Adim 2: Pencereleri egitim/dogrulama/test olarak boler (zaman blogu butunlugu
korunur), olceklemeyi SADECE egitim kumesinden ogrenir ve her pencere icin
RGB (3x32x32), GAF (1x32x32) ve RP (1x32x32) goruntulerini uretir."""
import json
import os
import sys
import time

import numpy as np
from pyts.image import GramianAngularField, RecurrencePlot
from sklearn.decomposition import PCA

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "data")
SONUC = os.path.join(KOK, "sonuclar")
BOYUT = 32
TOHUM = 42
KUMELER = ["egitim", "dogrulama", "test"]
HEDEF = np.array([0.70, 0.15, 0.15])
RP_ESIKLER = [0.05, 0.10, 0.20]

YESIL = ["IAT", "Duration", "Active", "Idle", "/s"]
MAVI = ["Flag", "Protocol", "Down/Up", "Init_Win", "Header", "min_seg", "act_data"]


def kanal_ata(ozellikler):
    """R: paket boyutu/hacim, G: zamansal, B: protokol/baglanti."""
    r, g, b = [], [], []
    for i, ad in enumerate(ozellikler):
        if any(k in ad for k in YESIL):
            g.append(i)
        elif any(k in ad for k in MAVI):
            b.append(i)
        else:
            r.append(i)
    assert max(len(r), len(g), len(b)) <= BOYUT
    return r, g, b


def grup_bol(grup, y, deneme=300):
    """Zaman bloklarini bolmeden, her sinifta %70/%15/%15'e en yakin dagilimi arar."""
    siniflar, yi = np.unique(y, return_inverse=True)
    gruplar, gi = np.unique(grup, return_inverse=True)
    sayi = np.zeros((len(gruplar), len(siniflar)))
    np.add.at(sayi, (gi, yi), 1)
    oran = sayi / sayi.sum(0)              # her blogun sinif icindeki payi
    rng = np.random.default_rng(TOHUM)
    en_iyi, en_atama = np.inf, None
    for _ in range(deneme):
        sira = np.argsort(-oran.max(1) * rng.uniform(0.5, 1.5, len(gruplar)))
        dolu = np.zeros((3, len(siniflar)))
        atama = np.empty(len(gruplar), int)
        for g in sira:
            maliyet = [(((dolu + np.eye(3)[k][:, None] * oran[g]) - HEDEF[:, None]) ** 2).sum()
                       for k in range(3)]
            atama[g] = int(np.argmin(maliyet))
            dolu[atama[g]] += oran[g]
        skor = ((dolu - HEDEF[:, None]) ** 2).sum()
        if skor < en_iyi:
            en_iyi, en_atama = skor, atama
    return np.array(KUMELER)[en_atama[gi]]


def main():
    os.makedirs(SONUC, exist_ok=True)
    d = np.load(os.path.join(VERI, "pencereler.npz"), allow_pickle=True)
    X, y, grup = d["X"], d["y"], d["grup"]
    ozellikler = [str(o) for o in d["ozellikler"]]
    n = len(X)
    kume = grup_bol(grup, y)
    egit = kume == "egitim"

    # Agir kuyruklar icin isaretli log, sonra min-max (yalnizca egitim kumesinden)
    X = np.sign(X) * np.log1p(np.abs(X))
    duz = X[egit].reshape(-1, X.shape[2])
    mn, mx = duz.min(0), duz.max(0)
    X = np.clip((X - mn) / np.where(mx > mn, mx - mn, 1), 0, 1).astype(np.float32)

    r, g, b = kanal_ata(ozellikler)
    t = time.perf_counter()
    rgb = np.zeros((n, 3, BOYUT, BOYUT), np.float16)
    for c, idx in enumerate([r, g, b]):
        rgb[:, c, :, :len(idx)] = X[:, :, idx]   # satir=akis, sutun=ozellik, kalan=0
    t_rgb = time.perf_counter() - t

    # GAF ve RP icin tek seri: ortak ozellik kumesinin 1. temel bileseni
    t = time.perf_counter()
    pca = PCA(n_components=1, random_state=TOHUM).fit(X[egit].reshape(-1, X.shape[2]))
    seri = pca.transform(X.reshape(-1, X.shape[2])).reshape(n, BOYUT)
    smn, smx = seri[egit].min(), seri[egit].max()
    seri = np.clip((seri - smn) / (smx - smn), 0, 1).astype(np.float32)
    t_pca = time.perf_counter() - t

    t = time.perf_counter()
    gaf = GramianAngularField(image_size=BOYUT, method="summation", sample_range=None)
    gaf = np.concatenate([gaf.fit_transform(np.clip(p * 2 - 1, -1, 1)).astype(np.float16)
                          for p in np.array_split(seri, 20)])[:, None]
    t_gaf = time.perf_counter() - t

    rp_sure = []
    for e in RP_ESIKLER:                       # esik dogrulama kumesinde secilecek
        t = time.perf_counter()
        rp = np.concatenate([RecurrencePlot(threshold=e).fit_transform(p).astype(np.uint8)
                             for p in np.array_split(seri, 20)])[:, None]
        rp_sure.append(time.perf_counter() - t)
        np.save(os.path.join(VERI, f"rp_{e:.2f}.npy"), rp)

    np.save(os.path.join(VERI, "rgb.npy"), rgb)
    np.save(os.path.join(VERI, "gaf.npy"), gaf)
    # Klasik modeller: ayni pencerelerin sayisal ozellikleri (ortalama + standart sapma)
    np.save(os.path.join(VERI, "tablo.npy"), np.concatenate([X.mean(1), X.std(1)], 1))
    np.savez(os.path.join(VERI, "meta.npz"), y=y, kume=kume, grup=grup, seri=seri)

    siniflar = sorted(set(y))
    bilgi = {
        "pencere": n, "ozellik_sayisi": len(ozellikler),
        "kanallar": {k: [ozellikler[i] for i in v] for k, v in zip("RGB", [r, g, b])},
        "pca_varyans": float(pca.explained_variance_ratio_[0]),
        "donusum_ms_pencere": {"RGB": 1e3 * t_rgb / n, "GAF": 1e3 * (t_pca + t_gaf) / n,
                               "RP": 1e3 * (t_pca + float(np.mean(rp_sure))) / n},
        "dagilim": {k: {s: int(((kume == k) & (y == s)).sum()) for s in siniflar}
                    for k in KUMELER},
        "blok": {k: int(len(np.unique(grup[kume == k]))) for k in KUMELER},
    }
    with open(os.path.join(SONUC, "veri_bilgisi.json"), "w", encoding="utf-8") as f:
        json.dump(bilgi, f, ensure_ascii=False, indent=1)
    kesisim = set(grup[egit]) & set(grup[~egit])
    print("egitim ile diger kumeler arasinda ortak blok:", len(kesisim))
    print(json.dumps(bilgi, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
