# Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespiti

BMT426 Görüntü İşleme dersi projesi (Proje 1a). CICIDS2017 ağ akışları 32'lik zaman
pencerelerine bölünür, her pencere RGB, GAF ve RP görüntülerine dönüştürülür, üç CNN
kolunun özellikleri adaptif olarak birleştirilir.

## Çalıştırma

1. `pip install -r requirements.txt` (ekran kartı için PyTorch'u
   `--index-url https://download.pytorch.org/whl/cu124` ile kurun)
2. CICIDS2017 `GeneratedLabelledFlows.zip` dosyasını `data/` klasörüne koyun
   (resmi sayfa: https://www.unb.ca/cic/datasets/ids-2017.html)
3. Sırayla:

```
python src/veri_hazirla.py        # temizleme ve pencereleme
python src/goruntu_uret.py        # küme ayrımı ve görüntüler
python src/klasik.py              # Random Forest, XGBoost
python src/egit.py --rp-esik      # RP eşiği (doğrulama kümesi)
python src/egit.py --tohum 0      # 1 ve 2 için tekrarlayın
python src/egit.py --sure         # süre ölçümü
python src/sekil_ornek.py
python src/sonuc.py               # tablolar ve şekiller
python src/bolme_listesi.py       # pencere kimlikleri ve küme listesi
```

Sonuçlar `sonuclar/` klasöründedir. Veri seti boyutu nedeniyle depoya eklenmemiştir.
