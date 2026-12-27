"""Her pencerenin kimligi, zaman blogu, sinifi ve kumesi -> sonuclar/bolme_listesi.csv"""
import os
import numpy as np
import pandas as pd
from ortak import SONUC, VERI
m = np.load(os.path.join(VERI, "meta.npz"))
pd.DataFrame({"pencere": range(len(m["y"])), "blok": m["grup"], "sinif": m["y"],
              "kume": m["kume"]}).to_csv(os.path.join(SONUC, "bolme_listesi.csv"), index=False)
