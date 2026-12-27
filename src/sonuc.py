"""Adim 4: Kosulari toplar -> sonuclar/ozet.json ve rapor sekilleri (sonuclar/s*.png)."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import SINIFLAR, SONUC, VERI, etiketler

sys.stdout.reconfigure(encoding="utf-8")
RENK, KOYU = "#0f766e", "#1e3a5f"
UC = ["RGB", "GAF", "RP"]
UC_RENK = ["#2a78d6", "#eb6834", "#1baf7a"]


def oku(ad):
    return json.load(open(os.path.join(SONUC, ad), encoding="utf-8"))


def kaydet(fig, ad):
    fig.savefig(os.path.join(SONUC, ad), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def akis(kutular, ad):
    fig, ax = plt.subplots(figsize=(11, 1.3))
    ax.set_xlim(0, 11); ax.set_ylim(-0.65, 0.65); ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    y = [ax.text(0, 0, k, ha="center", va="center", fontsize=12, color=KOYU,
                 bbox=dict(boxstyle="round,pad=0.4", fc="#e6f2f1", ec=RENK, lw=1.3)) for k in kutular]
    fig.canvas.draw()
    w = [q.get_window_extent().width / fig.dpi + 2 * 0.4 * 12 / 72 for q in y]
    ara = (11 - 0.1 - sum(w)) / (len(y) - 1)
    assert ara > 0.15, ara
    x = 0.05
    for i, (q, g) in enumerate(zip(y, w)):
        q.set_x(x + g / 2)
        x += g
        if i < len(y) - 1:
            ax.annotate("", (x + ara, 0), (x, 0), arrowprops=dict(arrowstyle="->", color=KOYU,
                        lw=1.3, shrinkA=1, shrinkB=1))
        x += ara
    kaydet(fig, ad)


def ozetle():
    kosu = [json.load(open(f)) for f in glob.glob(os.path.join(SONUC, "kosular", "*.json"))]
    kosu += oku("klasik.json")
    oz = {}
    for gorev in ["ikili", "coklu"]:
        oz[gorev] = {}
        for ad in sorted({k["ad"] for k in kosu}):
            r = [k for k in kosu if k["ad"] == ad and k["gorev"] == gorev]
            if not r:
                continue
            d = {"n": len(r)}
            for m in ["accuracy", "precision", "recall", "macro_f1", "fpr"]:
                v = [x["test"][m] for x in r]
                d[m] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
            d["sinif_f1"] = np.mean([x["test"]["sinif_f1"] for x in r], 0).tolist()
            d["sinif_recall"] = np.mean([x["test"]["sinif_recall"] for x in r], 0).tolist()
            d["tohum_f1"] = {x["tohum"]: x["test"]["macro_f1"] for x in r}
            if "dogr_f1" in r[0]:
                d["dogr_f1"] = float(np.mean([x["dogr_f1"] for x in r]))
            else:
                d["egitim_sn"] = float(np.mean([x["egitim_sn"] for x in r]))
                d["tahmin_ms"] = float(np.mean([x["tahmin_ms"] for x in r]))
            oz[gorev][ad] = d
    # adaptif fuzyon agirliklari (3 tohum ortalamasi, test kumesi)
    e, idx = etiketler("coklu")
    y = e[idx["test"]]
    W = [np.load(f)["agirlik"] for f in
         sorted(glob.glob(os.path.join(SONUC, "kosular", "coklu_AdaptiveFusion_*.npz")))]
    oz["agirlik"] = {s: {"ort": np.mean([w[y == i].mean(0) for w in W], 0).tolist(),
                         "tohum": [w[y == i].mean(0).tolist() for w in W]}
                     for i, s in enumerate(SINIFLAR["coklu"])}
    json.dump(oz, open(os.path.join(SONUC, "ozet.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return oz


def cm_ciz(ax, cm, ad, baslik):
    cm = np.array(cm)
    o = cm / cm.sum(1, keepdims=True)
    ax.imshow(o, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(ad)):
        for j in range(len(ad)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9 if len(ad) > 2 else 12,
                    color="white" if o[i, j] > 0.5 else KOYU)
    ax.set_xticks(range(len(ad)), ad, rotation=40 if len(ad) > 2 else 0,
                  ha="right" if len(ad) > 2 else "center")
    ax.set_yticks(range(len(ad)), ad)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(baslik, fontsize=11)


def main():
    oz = ozetle()
    akis(["Zaman sıralı\nağ akışları", "32 akışlık\npencereler", "RGB / GAF / RP\ngörüntüleri",
          "Üç CNN\nkolu", "Adaptif\nfüzyon", "Normal /\nsaldırı türü"], "s1.png")
    akis(["Ham CSV\n(8 dosya)", "Eksik, sonsuz,\ntekrarlı kayıtlar", "Zaman sırası ve\n32'lik pencere",
          "5 dk'lık blokla\nküme ayrımı", "Ölçekleme\n(eğitimden)", "Görüntü\nüretimi"], "s2.png")
    akis(["32×32×C\ngirdi", "Conv 3×3\n16 filtre, ReLU", "Pool 2×2\n16×16×16",
          "Conv 3×3\n32 filtre, ReLU", "Pool 2×2\n8×8×32", "Flatten + FC\n32 özellik"], "s7.png")

    # tek pencerenin adim adim donusumu
    esik = oku("rp_esik.json")["secilen"]
    m = np.load(os.path.join(VERI, "meta.npz"))
    i = int(np.random.default_rng(1).choice(
        np.where((m["y"] == "DDoS") & (m["kume"] == "egitim"))[0]))
    rgb = np.asarray(np.load(os.path.join(VERI, "rgb.npy"), mmap_mode="r")[i], np.float32)
    gaf = np.asarray(np.load(os.path.join(VERI, "gaf.npy"), mmap_mode="r")[i, 0], np.float32)
    rp = np.asarray(np.load(os.path.join(VERI, f"rp_{esik:.2f}.npy"), mmap_mode="r")[i, 0])
    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    for a, g, c, t in zip(ax, [*rgb, None], ["Reds", "Greens", "Blues", None],
                          ["R: hacim", "G: zaman", "B: bağlantı", "RGB"]):
        a.imshow(g if g is not None else rgb.transpose(1, 2, 0), cmap=c, vmin=0, vmax=1,
                 interpolation="nearest")
        a.set_title(t); a.set_xlabel("Özellik sütunu"); a.set_xticks([]); a.set_yticks([])
    ax[0].set_ylabel("Akış sırası")
    kaydet(fig, "s4.png")
    for g, t, c, v, ad in [(gaf, "GAF", "coolwarm", -1, "s5.png"),
                           (rp, f"RP (ε={esik:.2f})".replace(".", ","), "gray_r", 0, "s6.png")]:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), width_ratios=[1.7, 1])
        ax[0].plot(range(1, 33), m["seri"][i], color=RENK, marker="o", ms=3)
        ax[0].set(xlabel="Akış sırası", ylabel="Ölçeklenmiş değer", ylim=(0, 1))
        ax[0].spines[["top", "right"]].set_visible(False)
        im = ax[1].imshow(g, cmap=c, vmin=v, vmax=1, interpolation="nearest")
        ax[1].set_title(f"{t} • 32×32"); fig.colorbar(im, ax=ax[1])
        kaydet(fig, ad)

    # gercek bir test orneginde adaptif agirliklar
    w0 = np.load(os.path.join(SONUC, "kosular", "coklu_AdaptiveFusion_0.npz"))
    cm2 = oku("kosular/ikili_AdaptiveFusion_0.json")["test"]["cm"]
    cm7 = oku("kosular/coklu_AdaptiveFusion_0.json")["test"]["cm"]
    e, idx = etiketler("coklu")
    dogru = np.where((w0["tahmin"] == e[idx["test"]]) & (e[idx["test"]] == 1))[0][0]
    w = w0["agirlik"][dogru]
    fig, ax = plt.subplots(figsize=(10, 3))
    kut = dict(boxstyle="round,pad=0.5", fc="#e6f2f1", ec=RENK, lw=1.3)
    for t, yy, ag in zip(UC, [1, 0, -1], w):
        ax.text(0, yy, f"{t} kolu\n32 özellik", ha="center", va="center", bbox=kut)
        ax.annotate("", (1.62, yy * 0.15), (0.38, yy), arrowprops=dict(arrowstyle="->", color=KOYU))
        ax.text(1.0, yy * 0.62 + 0.13, f"{ag:.2f}".replace(".", ","), ha="center", color=KOYU,
                fontsize=11, bbox=dict(fc="white", ec="none", pad=1))
    ax.text(2, 0, "Ağırlıklı\ntoplam (32)", ha="center", va="center", bbox=kut)
    ax.annotate("", (2.85, 0), (2.38, 0), arrowprops=dict(arrowstyle="->", color=KOYU))
    ax.text(3.2, 0, "Tahmin:\nDDoS", ha="center", va="center", bbox=kut)
    ax.set_xlim(-0.5, 3.7); ax.set_ylim(-1.5, 1.5); ax.axis("off")
    kaydet(fig, "s8.png")
    oz["ornek_agirlik"] = {"pencere": int(idx["test"][dogru]), "w": w.tolist()}
    oz["cm_ikili"], oz["cm_coklu"] = cm2, cm7
    json.dump(oz, open(os.path.join(SONUC, "ozet.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5), width_ratios=[1, 1.45])
    cm_ciz(ax[0], cm2, ["Normal", "Saldırı"], "İkili sınıflandırma")
    cm_ciz(ax[1], cm7, SINIFLAR["coklu"], "Çok sınıflı sınıflandırma")
    fig.tight_layout(); kaydet(fig, "s9.png")

    fig, ax = plt.subplots(figsize=(10, 3.6))
    s = SINIFLAR["coklu"][::-1]
    sol = np.zeros(len(s))
    for k in range(3):
        v = np.array([oz["agirlik"][a]["ort"][k] for a in s])
        b = ax.barh(s, v, left=sol, color=UC_RENK[k], label=UC[k], edgecolor="white", linewidth=2)
        ax.bar_label(b, [f"{x:.2f}".replace(".", ",") if x > 0.06 else "" for x in v],
                     label_type="center", color="white", fontsize=9)
        sol += v
    ax.set_xlim(0, 1); ax.set_xlabel("Ortalama ağırlık (3 tekrar)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    kaydet(fig, "s11.png")

    for g in ["ikili", "coklu"]:
        print("==", g)
        for ad, d in sorted(oz[g].items(), key=lambda t: -t[1]["macro_f1"][0]):
            print(f"{ad:22s} n={d['n']} acc={d['accuracy'][0]:.4f} P={d['precision'][0]:.4f} "
                  f"R={d['recall'][0]:.4f} F1={d['macro_f1'][0]:.4f}±{d['macro_f1'][1]:.4f} "
                  f"fpr={d['fpr'][0]:.4f} sinifF1={np.round(d['sinif_f1'], 2)}")
    for s_, d in oz["agirlik"].items():
        print(s_, np.round(d["ort"], 3), "tohumlar", np.round(d["tohum"], 2).tolist())


if __name__ == "__main__":
    main()
