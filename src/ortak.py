"""Veri yukleme, kume secimi ve metrikler (tum modeller ayni ornekleri kullanir)."""
import os

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "data")
SONUC = os.path.join(KOK, "sonuclar")
SINIFLAR = {"ikili": ["Normal", "Saldiri"],
            "coklu": ["Normal", "DDoS", "DoS", "PortScan", "Botnet", "BruteForce", "WebAttack"]}
EGITIM_NORMAL = 15000   # egitimde Normal sinif bu sayiya indirilir; dogrulama/test DOKUNULMAZ


def etiketler(gorev):
    """(etiket dizisi, {kume: indeksler}). coklu gorevde 47 pencerelik Diger disarida."""
    m = np.load(os.path.join(VERI, "meta.npz"))
    y, kume = m["y"], m["kume"]
    if gorev == "ikili":
        e = (y != "Normal").astype(np.int64)
    else:
        ad = {s: i for i, s in enumerate(SINIFLAR["coklu"])}
        e = np.array([ad.get(s, -1) for s in y], np.int64)
    idx = {k: np.where((kume == k) & (e >= 0))[0] for k in ["egitim", "dogrulama", "test"]}
    rng = np.random.default_rng(42)
    tr = idx["egitim"]
    normal = tr[e[tr] == 0]
    if len(normal) > EGITIM_NORMAL:
        normal = rng.choice(normal, EGITIM_NORMAL, replace=False)
    idx["egitim"] = np.sort(np.concatenate([normal, tr[e[tr] != 0]]))
    return e, idx


def metrikler(gercek, tahmin, k):
    p, r, f, _ = precision_recall_fscore_support(gercek, tahmin, labels=range(k),
                                                 average=None, zero_division=0)
    cm = confusion_matrix(gercek, tahmin, labels=range(k))
    return {"accuracy": float(accuracy_score(gercek, tahmin)), "precision": float(p.mean()),
            "recall": float(r.mean()), "macro_f1": float(f.mean()),
            "fpr": float(cm[0, 1:].sum() / cm[0].sum()),   # Normal iken saldiri denen oran
            "sinif_f1": f.tolist(), "sinif_recall": r.tolist(), "cm": cm.tolist()}
