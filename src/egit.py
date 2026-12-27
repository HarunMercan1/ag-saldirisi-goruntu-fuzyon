"""Adim 3: CNN / fuzyon modellerini egitir.
  python src/egit.py --tohum 0                 tum deneyler, bir tohum
  python src/egit.py --rp-esik                 RP esigini dogrulama kumesinde sec
  python src/egit.py --sure                    egitim / tahmin suresi olcumu (tek basina calistir)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from modeller import DENEYLER, Model
from ortak import SINIFLAR, SONUC, VERI, etiketler, metrikler

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
EPOCH, PARTI, LR = 30, 32, 1e-3


def goruntu_yukle(rp_esik, adlar=("rgb", "gaf", "rp")):
    yol = {"rgb": "rgb.npy", "gaf": "gaf.npy", "rp": f"rp_{rp_esik:.2f}.npy"}
    return {a: torch.from_numpy(np.load(os.path.join(VERI, yol[a]))).to(CIHAZ) for a in adlar}


@torch.no_grad()
def tahmin(model, G, idx):
    model.eval()
    ps, ws = [], []
    for i in torch.from_numpy(idx).split(4096):
        i = i.to(CIHAZ)
        o, w = model({a: G[a][i].float() for a in model.kollar})
        ps.append(o.argmax(1))
        if w is not None:
            ws.append(w)
    return torch.cat(ps).cpu().numpy(), torch.cat(ws).cpu().numpy() if ws else None


def egit(ad, gorev, tohum, G, epoch=EPOCH):
    torch.manual_seed(tohum)
    kollar, fuzyon = DENEYLER[ad]
    e, idx = etiketler(gorev)
    k = len(SINIFLAR[gorev])
    et = torch.from_numpy(e).to(CIHAZ)
    tr = torch.from_numpy(idx["egitim"]).to(CIHAZ)
    model = Model(kollar, fuzyon, k).to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=CIHAZ == "cuda")
    kayip = nn.CrossEntropyLoss()
    en_iyi, durum, gecmis, sure = -1, None, [], 0.0
    for ep in range(epoch):
        t = time.perf_counter()
        model.train()
        toplam = torch.zeros((), device=CIHAZ)
        for i in tr[torch.randperm(len(tr), device=CIHAZ)].split(PARTI):
            o, _ = model({a: G[a][i].float() for a in kollar})
            l = kayip(o, et[i])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            toplam += l.detach() * len(i)
        ort = float(toplam) / len(tr)
        sure += time.perf_counter() - t
        f1 = metrikler(e[idx["dogrulama"]], tahmin(model, G, idx["dogrulama"])[0], k)["macro_f1"]
        gecmis.append([ort, f1])
        if f1 > en_iyi:           # test kumesine bakilmadan en iyi epoch secilir
            en_iyi, en_ep = f1, ep + 1
            durum = {a: b.clone() for a, b in model.state_dict().items()}
    model.load_state_dict(durum)
    return model, {"dogr_f1": en_iyi, "en_iyi_epoch": en_ep, "gecmis": gecmis,
                   "egitim_sn": sure}, e, idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--rp-esik", action="store_true")
    p.add_argument("--sure", action="store_true")
    p.add_argument("--epoch", type=int, default=EPOCH)
    a = p.parse_args()
    esik_yol = os.path.join(SONUC, "rp_esik.json")

    if a.rp_esik:
        s = {}
        for es in [0.05, 0.10, 0.20]:
            G = goruntu_yukle(es, ["rp"])
            _, b, _, _ = egit("RP + CNN", "coklu", 0, G, 10)
            s[f"{es:.2f}"] = b["dogr_f1"]
            print("RP esigi", es, "dogrulama macro F1 =", round(b["dogr_f1"], 4), flush=True)
        json.dump({"sonuc": s, "secilen": float(max(s, key=s.get))}, open(esik_yol, "w"))
        return

    G = goruntu_yukle(json.load(open(esik_yol))["secilen"])
    if a.sure:
        _, idx = etiketler("coklu")
        cikti = {}
        for ad in ["RGB + CNN", "GAF + CNN", "RP + CNN", "Adaptive Fusion"]:
            m, b, _, idx = egit(ad, "coklu", 0, G, 3)
            tahmin(m, G, idx["test"])                       # isinma
            t = time.perf_counter()
            for _ in range(5):
                tahmin(m, G, idx["test"])
            ms = (time.perf_counter() - t) / 5 / len(idx["test"]) * 1e3
            cikti[ad] = {"egitim_sn_30epoch": b["egitim_sn"] / 3 * EPOCH, "tahmin_ms": ms}
            print(ad, cikti[ad], flush=True)
        json.dump(cikti, open(os.path.join(SONUC, "sure.json"), "w"), indent=1)
        return

    klasor = os.path.join(SONUC, "kosular")
    os.makedirs(klasor, exist_ok=True)
    for gorev in ["ikili", "coklu"]:
        for ad in DENEYLER:
            kok = os.path.join(klasor, f"{gorev}_{ad.replace(' ', '')}_{a.tohum}")
            if os.path.exists(kok + ".json"):
                continue
            t = time.time()
            m, b, e, idx = egit(ad, gorev, a.tohum, G, a.epoch)
            th, w = tahmin(m, G, idx["test"])
            b["test"] = metrikler(e[idx["test"]], th, len(SINIFLAR[gorev]))
            b.update(ad=ad, gorev=gorev, tohum=a.tohum)
            np.savez(kok + ".npz", tahmin=th, agirlik=w if w is not None else [], idx=idx["test"])
            if ad == "Adaptive Fusion":
                torch.save(m.state_dict(), kok + ".pt")
            json.dump(b, open(kok + ".json", "w"))
            print(f"{gorev} | {ad} | tohum {a.tohum} | test acc={b['test']['accuracy']:.4f} "
                  f"macroF1={b['test']['macro_f1']:.4f} fpr={b['test']['fpr']:.4f} "
                  f"| {time.time() - t:.0f} sn", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
