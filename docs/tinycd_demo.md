# TinyCD demosunu Mac üzerinde kurma ve açma

Demo ilk kurulum tamamlandıktan sonra çevrimdışı çalışır. Kurulum hazır olduğunda repo kökünden tek komutla başlat ve tarayıcıda **http://127.0.0.1:8501** adresini aç.

```sh
./run_tinycd_demo.sh
```

Terminali sunum boyunca açık tut. Kapatmak için terminalde **Ctrl+C** kullan.

## İlk kurulum ve yerel dosyalar

1. **Python ortamı:** Proje kökünde `.venv` içinde `requirements-train.txt` ve `torchvision` kurulu olmalıdır.

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements-train.txt torchvision
   ```

2. **Streamlit bağımlılıkları:** Mevcut proje ortamını bozmadan ayrı paket dizinine kur:

   ```sh
   .venv/bin/python -m pip install --target artifacts/tinycd/streamlit-deps \
     -c requirements.txt -r requirements-demo.txt
   ```

3. **Sabitlenmiş TinyCD model kaynakları:** `tinycd_demo.py` dosyası upstream commit `1696827ffb7473c448591aaaa4434d4d4934a1ba` altındaki üç dosyanın SHA-256 değerini her açılışta doğrular:
   - `artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/__init__.py` (boş dosya)
   - `artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/change_classifier.py`
   - `artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/layers.py`

   Dosyaları indirmek için:

   ```sh
   mkdir -p artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models
   touch artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/__init__.py
   curl -fsSL https://raw.githubusercontent.com/AndreaCodegoni/Tiny_model_4_CD/1696827ffb7473c448591aaaa4434d4d4934a1ba/models/change_classifier.py \
     -o artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/change_classifier.py
   curl -fsSL https://raw.githubusercontent.com/AndreaCodegoni/Tiny_model_4_CD/1696827ffb7473c448591aaaa4434d4d4934a1ba/models/layers.py \
     -o artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/layers.py
   ```

4. **Eğitilmiş ağırlık (`epoch_40-cae2a604.pt`):** Colab eğitim çıktısından (`change-detection-runs/stage1/tinycd-pilot-01/tinycd-training/checkpoints/epoch_40-cae2a604.pt`) indirilen dosyayı hash doğrulamasıyla yerleştir:

   ```sh
   .venv/bin/python tinycd_demo.py --install-checkpoint /dosya/yolu/epoch_40-cae2a604.pt
   ```

   Beklenen hedef yol `artifacts/tinycd/epoch_40-cae2a604.pt`, beklenen SHA-256 değeri `dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a`.

5. **Görüntüler:** Doğrulama görüntüleri `data/levir-cd/val/A/`, `data/levir-cd/val/B/` ve `data/levir-cd/val/label/` altında hazırdır. Yerelde `data/levir-cd/test/` klasörü de varsa üstteki bölüm seçicide `Test (128)` seçeneği otomatik görünür.

## Sunum sırasında

1. Varsayılan **Doğrulama (64)** bölümünde **val_56** sahnesi açık gelir. **Değişimi göster** düğmesine bas. Karar eşiği tüm ekran ve indirilen çıktılar için **`p > 0,5`** olarak sabitlenmiştir.
2. Üstteki dört kartta **Sahne F1** (`%91,68` ve `IoU %84,65`), **Precision / Recall**, **En az 16 piksellik değişim bölgeleri** (alt satırda küçük bileşenler dahil toplam tahmin alanı) ve **Çıkarım Süresi** görünür.
3. **Görünüm** seçicisinden dört görünüm arasında geçiş yapabilirsin:
   - **Tahmin Katmanı:** Sonra (T2) görüntüsü üzerinde mavi değişim tahmini.
   - **Hata Analizi:** Yeşil doğru yakalanan (TP), mor kaçırılan (FN) ve turuncu fazladan işaretlenen (FP) bölgeler.
   - **Olasılık Haritası:** Modelin piksel bazlı güven haritası ve `p > 0,5` eşik çizgisi.
   - **Piksel Farkıyla Kıyas:** Aynı sahnede klasik RGB piksel farkı (`eşik 30`) ile TinyCD yan yana.
4. **Katman opaklığı** kaydırıcısı yalnızca görsel katmanın saydamlığını değiştirir; sahne F1 skoru ve indirilen ikili maske aynı kalır.
5. **Örnek seç** listesinden **val_39** sahnesine geç. Önceki sonuç temizlenir; **Değişimi göster** düğmesine basınca sahne F1'i **%75,59** olarak hesaplanır. **Hata Analizi** ve **Olasılık Haritası** görünümlerinde kaçırılan mor bölgeleri gösterebilirsin.
6. Alttaki **Değişim maskesini indir (.png)** ve **Karşılaştırma görselini indir (.png)** düğmelerinden `1024x1024` siyah-beyaz maskeyi veya renk açıklamalı karşılaştırma PNG'sini indirebilirsin. Üst başlıktaki **%90,47** değeri 128 çiftlik resmi LEVIR-CD testine aittir.

Canlı gösterim kesilirse `artifacts/tinycd/stage4/val_56_karsilastirma.png` ve `artifacts/tinycd/stage4/val_39_karsilastirma.png` dosyalarını doğrudan açabilirsin.
