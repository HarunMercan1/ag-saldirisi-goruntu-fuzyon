"""Gercek CICIDS2017 pencerelerinin RGB / GAF / RP goruntuleri (egitim kumesinden)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ortak import SINIFLAR, SONUC, VERI

sys.stdout.reconfigure(encoding="utf-8")
yol = os.path.join(SONUC, "rp_esik.json")
esik = json.load(open(yol))["secilen"] if os.path.exists(yol) else 0.10
m = np.load(os.path.join(VERI, "meta.npz"))
rgb = np.load(os.path.join(VERI, "rgb.npy"), mmap_mode="r")
gaf = np.load(os.path.join(VERI, "gaf.npy"), mmap_mode="r")
rp = np.load(os.path.join(VERI, f"rp_{esik:.2f}.npy"), mmap_mode="r")
rng = np.random.default_rng(1)
s = SINIFLAR["coklu"]
fig, ax = plt.subplots(3, len(s), figsize=(2 * len(s), 6.4))
for j, ad in enumerate(s):
    i = int(rng.choice(np.where((m["y"] == ad) & (m["kume"] == "egitim"))[0]))
    ax[0, j].imshow(np.asarray(rgb[i], np.float32).transpose(1, 2, 0), interpolation="nearest")
    ax[1, j].imshow(np.asarray(gaf[i, 0], np.float32), cmap="viridis", vmin=-1, vmax=1,
                    interpolation="nearest")
    ax[2, j].imshow(rp[i, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    ax[0, j].set_title(f"{ad}\npencere {i}", fontsize=10)
    print(ad, "pencere", i, m["grup"][i])
for k, t in enumerate(["RGB", "GAF", f"RP (ε={esik:.2f})"]):
    ax[k, 0].set_ylabel(t, fontsize=11)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(SONUC, "sekil_ornekler.png"), dpi=150)
