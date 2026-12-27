"""Adim 1: CICIDS2017 (GeneratedLabelledFlows) verisini okur, temizler,
zaman sirasina dizer ve 32 akislik pencereler olusturur.

Cikti: data/pencereler.npz
  X      : (N, 32, F) ham ozellik pencereleri (normalize EDILMEMIS)
  y      : (N,) pencere etiketi (string)
  grup   : (N,) pencerenin ait oldugu grup (gun dosyasi + zaman blogu) -> sizinti onleme
  ozellikler : ozellik adlari
"""
import glob
import os
import sys
import zipfile

import numpy as np
import pandas as pd

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "data")
PENCERE = 32

# Etiketleri taslaktaki kategorilere topla
ETIKET_HARITA = {
    "BENIGN": "Normal",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS", "Heartbleed": "Diger",
    "PortScan": "PortScan",
    "Bot": "Botnet",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack \x96 Brute Force": "WebAttack", "Web Attack \x96 XSS": "WebAttack",
    "Web Attack \x96 Sql Injection": "WebAttack",
    "Web Attack – Brute Force": "WebAttack", "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Infiltration": "Diger",
}

# Model girdisine VERILMEYECEK kimlik sutunlari (sadece gruplama/siralama icin)
KIMLIK = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Label"]


def csvleri_ac():
    z = os.path.join(VERI, "GeneratedLabelledFlows.zip")
    hedef = os.path.join(VERI, "csv")
    if not glob.glob(os.path.join(hedef, "**", "*.csv"), recursive=True):
        print("zip aciliyor...")
        zipfile.ZipFile(z).extractall(hedef)
    return sorted(glob.glob(os.path.join(hedef, "**", "*.csv"), recursive=True))


def oku(yol):
    df = pd.read_csv(yol, encoding="latin1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Label", "Timestamp"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    # Dosyada saatler 12'lik ve AM/PM yok; cekim 08:00-17:00 arasi oldugundan
    # 1-7 arasi saatler ogleden sonradir.
    ogleden_sonra = df["Timestamp"].dt.hour.between(1, 7)
    df.loc[ogleden_sonra, "Timestamp"] += pd.Timedelta(hours=12)
    df["gun"] = os.path.basename(yol).split(".")[0]
    return df


def main():
    dosyalar = csvleri_ac()
    print(len(dosyalar), "csv dosyasi")
    parcalar = []
    for d in dosyalar:
        df = oku(d)
        print(f"  {os.path.basename(d)}: {len(df)} satir")
        parcalar.append(df)
    df = pd.concat(parcalar, ignore_index=True)
    ham = len(df)

    df["Label"] = df["Label"].astype(str).str.strip()
    df["sinif"] = df["Label"].map(ETIKET_HARITA)
    # "Web Attack" etiketindeki tire karakteri dosyada bozuk olabiliyor
    df.loc[df["Label"].str.startswith("Web Attack"), "sinif"] = "WebAttack"
    bilinmeyen = df.loc[df["sinif"].isna(), "Label"].unique()
    if len(bilinmeyen):
        raise ValueError(f"taninmayan etiketler: {bilinmeyen}")

    # sayisal ozellikler
    ozellikler = [c for c in df.columns
                  if c not in KIMLIK + ["gun", "sinif", "Destination Port", "Protocol"]
                  and c != "Fwd Header Length.1"  # Fwd Header Length'in kopyasi
                  and pd.api.types.is_numeric_dtype(df[c])]
    # Protocol baglanti bilgisi olarak tutulur. Destination Port CIKARILDI: model
    # saldiri davranisi yerine port numarasini ezberleyebilir (kestirme ogrenme).
    ozellikler = ozellikler + ["Protocol"]
    df[ozellikler] = df[ozellikler].apply(pd.to_numeric, errors="coerce")
    df[ozellikler] = df[ozellikler].replace([np.inf, -np.inf], np.nan)
    eksik = df[ozellikler].isna().any(axis=1).sum()
    df = df.dropna(subset=ozellikler)

    # tekrarli kayitlar (ayni Flow ID + ayni zaman + ayni ozellikler)
    tekrar = df.duplicated(subset=["Flow ID", "Timestamp"] + ozellikler).sum()
    df = df.drop_duplicates(subset=["Flow ID", "Timestamp"] + ozellikler)

    # sabit (tek degerli) sutunlari cikar
    sabit = [c for c in ozellikler if df[c].nunique() <= 1]
    ozellikler = [c for c in ozellikler if c not in sabit]

    print(f"\nham satir={ham}, eksik/sonsuz atilan={eksik}, tekrar atilan={tekrar}")
    print(f"sabit sutun atilan={len(sabit)}: {sabit}")
    print(f"kalan satir={len(df)}, ozellik sayisi={len(ozellikler)}")
    print("\nAkis bazinda sinif dagilimi:")
    print(df["sinif"].value_counts().to_string())

    # Pencereleme: her gun dosyasi icinde zaman sirasina diz, ardisik 32 akis = 1 pencere.
    # Birden fazla SALDIRI turu iceren pencere atilir. Normal + tek saldiri turu karisik
    # pencerede etiket = o saldiri turu (saldiri akisi varsa pencere saldiri sayilir).
    X, y, grup, karisik = [], [], [], 0
    for gun, g in df.groupby("gun", sort=False):
        g = g.sort_values("Timestamp", kind="stable")
        arr = g[ozellikler].to_numpy(np.float32)
        sinif = g["sinif"].to_numpy()
        zaman = g["Timestamp"].to_numpy()
        for i in range(0, len(g) - PENCERE + 1, PENCERE):
            s = sinif[i:i + PENCERE]
            saldiri = set(s) - {"Normal"}
            if len(saldiri) > 1:
                karisik += 1
                continue
            etiket = saldiri.pop() if saldiri else "Normal"
            X.append(arr[i:i + PENCERE])
            y.append(etiket)
            # grup: gun + 5 dakikalik zaman blogu -> ayni blok ayni kumeye gider
            blok = pd.Timestamp(zaman[i]).floor("5min")
            grup.append(f"{gun}|{blok}")

    X = np.stack(X)
    y = np.array(y)
    grup = np.array(grup)
    print(f"\npencere sayisi={len(X)}  (birden fazla saldiri turu icerdigi icin atilan={karisik})")
    print("Pencere bazinda sinif dagilimi:")
    print(pd.Series(y).value_counts().to_string())

    np.savez_compressed(os.path.join(VERI, "pencereler.npz"),
                        X=X, y=y, grup=grup, ozellikler=np.array(ozellikler))
    print("\nkaydedildi: data/pencereler.npz", X.shape)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
