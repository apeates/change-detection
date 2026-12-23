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

3. **Sabitlenmiş TinyCD model kaynakları:** `change_detection/inference/tinycd.py` (kök CLI uyumluluk katmanı `tinycd_demo.py`) upstream commit `1696827ffb7473c448591aaaa4434d4d4934a1ba` altındaki üç dosyanın SHA-256 değerini her açılışta doğrular:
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

4. **Varsayılan nihai ağırlık (`epoch_40-485be246.pt`, Temporal Swap):** Temporal Swap eğitiminin epoch 40 ağırlığını SHA-256 doğrulamasıyla yerleştir:

   ```sh
   .venv/bin/python tinycd_demo.py --install-checkpoint /dosya/yolu/epoch_40-485be246.pt
   ```

   Beklenen hedef yol `artifacts/tinycd/epoch_40-485be246.pt`, beklenen SHA-256 değeri `d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b`. Eski temel model (`artifacts/tinycd/epoch_40-cae2a604.pt`, SHA-256 `dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a`) araştırma ve yeniden üretilebilirlik amacıyla diskte korunur; varsayılan yükleyici tarafından kabul edilmez ve arayüzde model seçici yer almaz.

5. **LEVIR-CD görüntüleri:** Doğrulama görüntüleri `data/levir-cd/val/A/`, `data/levir-cd/val/B/` ve `data/levir-cd/val/label/` altında hazırdır. Yerelde `data/levir-cd/test/` klasörü de varsa üstteki **Veri bölümü** seçicisinde `Test (128)` seçeneği otomatik görünür.

6. **16 adet LEVIR dışı NAIP örneği (ilk kurulumda tek seferlik):** Kaynak görüntü hazırlama ile izlenen etiket geri yükleme adımları ayrıdır:

   ```sh
   .venv/bin/python -m pip install -r requirements-custom-scenes.txt
   MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python prepare_custom_scenes.py
   MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python stage25b_loss_eval.py
   .venv/bin/python -B stage25b_labeling.py --restore-annotations
   ```

   - İlk 7 sahne (`custom_scenes.json`) `artifacts/custom_scenes/<sahne>/` altında tutulur ve referans etiketi içermez.
   - Diğer 9 sahnenin görüntüleri (`stage25b_loss_eval.json`) `runs/stage25/labels/<sahne>/` altında tutulur. Etiketlerin tek doğruluk kaynağı Git'te izlenen `data/annotations/naip/<sahne>/` paketidir (`polygons.geojson`, `label.png`, `annotation.json`). `--restore-annotations` komutu paketi SHA-256, RFC 7946 yönü ve yeniden rasterleştirme ile doğruladıktan sonra `runs/stage25/labels/<sahne>/` altına güvenle geri yükler; yerel dosya aynıysa işlem yapmaz, farklıysa üzerine yazmadan farkı bildirir. Görüntü hazırlığı mevcut etiket metadata alanlarını korur.
   - Bu 9 sahne demo kataloğunda yer aldığı için proje içi manuel referans (`reviewed=false`) olarak sunulur; kör veya bağımsız benchmark değildir.
   - Tüm 16 sahne **USDA Farm Service Agency (NAIP)**, **Microsoft Planetary Computer** (`https://planetarycomputer.microsoft.com/dataset/naip`), **ABD Kamu Malı (U.S. Public Domain)** kapsamındadır (`0,6 m/piksel`). İlk kurulum tamamlandıktan sonra demo dış ağ isteği yapmadan tamamen çevrimdışı çalışır.

7. **İsteğe bağlı Siamese U-Net ağırlığı (üçlü Yöntem Kıyası için):** Kilitli 30 epoch hafif Siamese U-Net ağırlığı doğrudan `runs/reference_inputs/siamese_best.pt` yolundan okunur (beklenen SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`). Yalnızca **Yöntem Kıyası** ilk kez açıldığında yüklenir. Dosya yoksa veya hash uyuşmazsa uygulama kapanmaz; Piksel Farkı ve TinyCD panelleri kullanılabilir kalır.

## Sunum sırasında

1. Varsayılan **Doğrulama (64)** bölümünde **val_56** sahnesi açık gelir. **Değişimi göster** düğmesine bas. TinyCD karar eşiği tüm ekran ve indirilen çıktılar için **`p > 0,5`**, giriş sırası her zaman kronolojik **`T1 -> T2`**, Siamese U-Net kararı **`logit > 0`** olarak sabitlenmiştir.
2. Üstteki dört kartta **Sahne F1** (`%91,06`, `IoU %83,59`, TP `16.194`, FP `1.568`, FN `1.612`), **Precision / Recall** (`%91,17 / %90,95`), **En az 16 piksellik değişim bölgeleri** ve **Çıkarım Süresi** (Mac CPU'da 1024x1024 için yaklaşık `1,5 sn`, model yükleme ilk seferde yaklaşık `1,2 sn`) görünür.
3. **Görünüm** seçicisi etiketli LEVIR sahnelerinde doğrudan **Hata Analizi** ile açılır:
   - **Hata Analizi:** Yeşil doğru yakalanan (TP), mor kaçırılan (FN) ve turuncu fazladan işaretlenen (FP) bölgeler.
   - **Tahmin Katmanı:** Sonra (T2) görüntüsü üzerinde mavi TinyCD değişim tahmini.
   - **Olasılık Haritası:** Piksel bazlı değişim olasılığı ve `p > 0,5` eşik çizgisi.
   - **Yöntem Kıyası:** Piksel Farkı (`eşik 30`), Siamese U-Net (`logit > 0`, `val_56` için `%81,62`) ve TinyCD (`p > 0,5`, `val_56` için `%91,06`) yan yana.
4. **Katman opaklığı** kaydırıcısı yalnızca görsel saydamlığı değiştirir; sahne F1 skoru, indirilen ikili maske ve oturumdaki Siamese tahmini değişmez.
5. **Örnek seç** listesinden **val_39** sahnesine geç. Önceki sonuç temizlenir; **Değişimi göster** düğmesine basınca TinyCD sahne F1'i **%76,29** (TP `65.798`, FP `13.073`, FN `27.829`), Siamese U-Net **%65,67** olarak hesaplanır.
6. Doğrulama bölümünde **Rastgele örnek** düğmesiyle açık sahne dışında rastgele bir doğrulama örneği seçebilirsin.
7. **Veri bölümü** seçicisinden **LEVIR dışı örnekler** sekmesine geç:
   - **Senaryo kategorisi** seçicisinden 5 kategori arasında filtreleme yapabilir veya 16 örneğin tamamını görebilirsin:
     - **Yeni bina yapımı (4):** Irvine, Commerce City, Meridian, South Jordan (Daybreak) (etiketsiz).
     - **Küçük ölçekli bina kaybı (4):** Fargo (etiketsiz); Chicago, Kansas City, Cincinnati (manuel piksel referanslı).
     - **Orta ve büyük ölçekli yıkım (5):** Sacramento Twin Rivers (etiketsiz); Louisville, Atlanta, Richmond, Norfolk (manuel piksel referanslı).
     - **Karma değişim (yapım ve yıkım) (2):** Phoenix, Denver (manuel piksel referanslı).
     - **Değişim olmayan kontrol örnekleri (1):** South Jordan (Founders Park) (etiketsiz).
   - **Etiketsiz 7 sahnede:** Sahte F1/IoU veya Hata Analizi üretilmez; **Görüntü Boyutu**, **En az 16 piksellik değişim bölgeleri** ve **Çıkarım Süresi** (720x720 için yaklaşık `0,9 sn`) ile **Tahmin Katmanı**, **Olasılık Haritası** ve **Yöntem Kıyası** gösterilir.
   - **Manuel referanslı 9 sahnede:** Ek olarak **Referans Maskesi** ve **Hata Analizi** açılır. `1` (kayıp yapı) ve `2` (yeni yapı) sınıfları ikili değişim hedefi olarak birleştirilir; `255` (belirsiz) pikselleri hem tüm metriklerden hem hata sınıflandırmasından çıkarılır ve sarı katmanla ayrı gösterilir. Modelin kendisi ikili değişim tespiti yapar; yapım/yıkım renk ayrımı manuel referans maskesinden gelir. Bu metrikler proje içi manuel referanslara dayanır ve resmi LEVIR-CD test sonucu değildir; 9 sahne demo kataloğuna alındığı için kör/bağımsız test seti olarak sunulmaz.
8. Üst başlıktaki ve karşılaştırma alt yazısındaki **%90,42** değeri yalnızca yeni varsayılan TinyCD modelinin **LEVIR-CD resmi test F1'i** (128 çift, 2.048 parça) içindir; alttaki düğmelerden orijinal boyutlu ikili maske ve (referanslı sahnelerde) karşılaştırma PNG'si indirilebilir.
