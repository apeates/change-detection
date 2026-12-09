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

6. **İsteğe bağlı Siamese U-Net ağırlığı (üçlü Yöntem Kıyası için):** Kilitli 30 epoch hafif Siamese U-Net ağırlığı doğrudan `runs/reference_inputs/siamese_best.pt` yolundan okunur (beklenen SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`). İkinci kopya veya ek kurulum komutu gerekmez. Model yalnızca **Yöntem Kıyası** ilk kez açıldığında yüklenip çalışır. Dosya yoksa veya hash uyuşmazsa uygulama hata verip kapanmaz; Piksel Farkı ve TinyCD panelleri kullanılabilir kalır.

## Sunum sırasında

1. Varsayılan **Doğrulama (64)** bölümünde **val_56** sahnesi açık gelir. **Değişimi göster** düğmesine bas. TinyCD karar eşiği tüm ekran ve indirilen çıktılar için **`p > 0,5`**, Siamese U-Net kararı **`logit > 0`** olarak sabitlenmiştir.
2. Üstteki dört kartta **Sahne F1** (`%91,68` ve `IoU %84,65`), **Precision / Recall**, **En az 16 piksellik değişim bölgeleri** (alt satırda küçük bileşenler dahil toplam tahmin alanı) ve **Çıkarım Süresi** görünür.
3. **Görünüm** seçicisinden dört görünüm arasında geçiş yapabilirsin:
   - **Tahmin Katmanı:** Sonra (T2) görüntüsü üzerinde mavi TinyCD değişim tahmini.
   - **Hata Analizi:** Yeşil doğru yakalanan (TP), mor kaçırılan (FN) ve turuncu fazladan işaretlenen (FP) bölgeler.
   - **Olasılık Haritası:** Modelin piksel bazlı güven haritası ve `p > 0,5` eşik çizgisi.
   - **Yöntem Kıyası:** Aynı sahnede **Piksel Farkı** (`eşik 30`), **Siamese U-Net** (`logit > 0`) ve **TinyCD** (`p > 0,5`) yan yana (`val_56` için Siamese `%81,62`, TinyCD `%91,68`; aynı binaya üç yöntemin verdiği tahmin doğrudan gösterilebilir).
4. **Katman opaklığı** kaydırıcısı yalnızca görsel katmanın saydamlığını değiştirir; sahne F1 skoru, indirilen ikili maske ve oturumdaki Siamese tahmini değişmez.
5. **Örnek seç** listesinden **val_39** sahnesine geç. Önceki sonuç temizlenir; **Değişimi göster** düğmesine basınca TinyCD sahne F1'i **%75,59** (Siamese U-Net **%65,67**) olarak hesaplanır. Kaçırılan mor bölgeleri göstermek için **Hata Analizi** veya **Yöntem Kıyası** görünümüne geç; modelin piksel bazındaki değişim skorunu (örneğin kaçırılan bir yapıda `0,5` eşiğinin altında kalan olasılığı) incelemek için **Olasılık Haritası** görünümünü kullan.
6. Son olarak doğrulama bölümünde **Rastgele örnek** düğmesine basarak açık sahne dışında rastgele bir doğrulama örneği seç ve **Değişimi göster** ile canlı tahmin al.
7. Alttaki **TinyCD değişim maskesini indir (.png)** ve **TinyCD karşılaştırma görselini indir (.png)** düğmelerinden `1024x1024` siyah-beyaz maskeyi veya renk açıklamalı karşılaştırma PNG'sini indirebilirsin. Üst başlıktaki **%90,47** değeri 128 çiftlik resmi LEVIR-CD testine aittir.

Canlı gösterim kesilirse `artifacts/tinycd/stage4/val_56_karsilastirma.png` ve `artifacts/tinycd/stage4/val_39_karsilastirma.png` dosyalarını doğrudan açabilirsin.
