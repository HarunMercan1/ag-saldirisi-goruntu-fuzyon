"""Random Forest ve XGBoost: ayni pencerelerin sayisal ozellikleri (ortalama + std)."""
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ortak import SINIFLAR, SONUC, VERI, etiketler, metrikler

sys.stdout.reconfigure(encoding="utf-8")
T = np.load(os.path.join(VERI, "tablo.npy"))
cikti = []
for gorev in ["ikili", "coklu"]:
    e, idx = etiketler(gorev)
    for tohum in range(3):
        for ad, m in {
            "Random Forest": RandomForestClassifier(200, n_jobs=8, random_state=tohum),
            "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                     subsample=0.8, colsample_bytree=0.8, n_jobs=8,
                                     tree_method="hist", random_state=tohum)}.items():
            t = time.perf_counter()
            m.fit(T[idx["egitim"]], e[idx["egitim"]])
            te = time.perf_counter() - t
            t = time.perf_counter()
            th = m.predict(T[idx["test"]])
            tt = (time.perf_counter() - t) / len(th) * 1e3
            s = metrikler(e[idx["test"]], th, len(SINIFLAR[gorev]))
            cikti.append(dict(ad=ad, gorev=gorev, tohum=tohum, test=s, egitim_sn=te, tahmin_ms=tt))
            print(f"{gorev} | {ad} | {tohum} | acc={s['accuracy']:.4f} macroF1={s['macro_f1']:.4f} "
                  f"fpr={s['fpr']:.4f} | {te:.1f} sn", flush=True)
json.dump(cikti, open(os.path.join(SONUC, "klasik.json"), "w"))
