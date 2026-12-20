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

5. **Görüntüler:** Doğrulama görüntüleri `data/levir-cd/val/A/`, `data/levir-cd/val/B/` ve `data/levir-cd/val/label/` altında hazırdır. Yerelde `data/levir-cd/test/` klasörü de varsa üstteki **Veri bölümü** seçicisinde `Test (128)` seçeneği otomatik görünür.

6. **LEVIR dışı NAIP örnekleri (isteğe bağlı, ilk kurulumda tek seferlik):** Önce NAIP pencere indirme bağımlılıklarını (`rasterio`, `certifi`) kur, ardından **Veri bölümü** seçicisindeki `LEVIR dışı örnekler` sekmesi için yedi yüksek çözünürlüklü NAIP ortofoto çiftini indirip `artifacts/custom_scenes/` altına hazırla:

   ```sh
   .venv/bin/python -m pip install -r requirements-custom-scenes.txt
   MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python prepare_custom_scenes.py
   ```

   Betik yalnızca gereken COG pencerelerini okur, iki tarihi aynı CRS ve `0,6 m/piksel` ızgaraya hizalar ve SHA-256 doğrulamasını geçici dosyalarda tamamlamadan mevcut dosyaların üzerine yazmaz; doğrulanmış dosyalar tekrar indirilmez. İlk kurulum tamamlandıktan sonra **LEVIR dışı örnekler** dahil tüm demo tamamen çevrimdışı çalışır ve dış ağ isteği yapmaz.

   - **Kaynak ve lisans:** **USDA Farm Service Agency (NAIP)**, **Microsoft Planetary Computer** üzerinden (`https://planetarycomputer.microsoft.com/dataset/naip`), **ABD Kamu Malı (U.S. Public Domain)**, atıf: `USDA Farm Service Agency (NAIP), hosted on Microsoft Planetary Computer`. Ayrıntılı metadata ve SHA-256 kayıtları [custom_scenes.json](../custom_scenes.json) ve [prepare_custom_scenes.py](../prepare_custom_scenes.py) dosyalarındadır.
   - **Irvine, Kaliforniya (Great Park):** `2016-06-02` -> `2020-04-24`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), yeni konut inşaatı.
   - **Commerce City, Colorado (Reunion):** `2019-08-03` -> `2021-07-28`, `768x640` (`460,8 m x 384,0 m`, `0,6 m/piksel`), yeni konut inşaatı.
   - **Meridian, Idaho (Boise Çevresi):** `2019-07-14` -> `2023-07-11`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), yeni konut inşaatı.
   - **South Jordan, Utah (Daybreak):** `2018-09-09` -> `2024-07-08`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), yeni konut inşaatı.
   - **Sacramento, Kaliforniya (Twin Rivers):** `2016-06-21` -> `2020-06-17`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), doğrulanmış konut yıkımı (SHRA 2021 City CAPER raporu, yıkımın 2019 yazında tamamlandığını doğrular).
   - **South Jordan, Utah (Founders Park):** `2018-09-09` -> `2024-07-08`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), sabit binalar, mevsim ve gölge farkı.
   - **Fargo, Kuzey Dakota (River Drive South):** `2017-06-21` -> `2019-07-02`, `720x720` (`432,0 m x 432,0 m`, `0,6 m/piksel`), ikinci tarihte görünmeyen yapılar (yaklaşık 60 yapının korunduğu yerleşik mahallede 4 müstakil konut).

7. **İsteğe bağlı Siamese U-Net ağırlığı (üçlü Yöntem Kıyası için):** Kilitli 30 epoch hafif Siamese U-Net ağırlığı doğrudan `runs/reference_inputs/siamese_best.pt` yolundan okunur (beklenen SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`). İkinci kopya veya ek kurulum komutu gerekmez. Model yalnızca **Yöntem Kıyası** ilk kez açıldığında yüklenip çalışır. Dosya yoksa veya hash uyuşmazsa uygulama hata verip kapanmaz; Piksel Farkı ve TinyCD panelleri kullanılabilir kalır.

## Sunum sırasında

1. Varsayılan **Doğrulama (64)** bölümünde **val_56** sahnesi açık gelir. **Değişimi göster** düğmesine bas. TinyCD karar eşiği tüm ekran ve indirilen çıktılar için **`p > 0,5`**, Siamese U-Net kararı **`logit > 0`** olarak sabitlenmiştir.
2. Üstteki dört kartta **Sahne F1** (`%91,68` ve `IoU %84,65`), **Precision / Recall**, **En az 16 piksellik değişim bölgeleri** (alt satırda küçük bileşenler dahil toplam tahmin alanı) ve **Çıkarım Süresi** görünür.
3. **Görünüm** seçicisi etiketli LEVIR sahnelerinde doğrudan **Hata Analizi** görünümüyle açılır; dört görünüm arasında geçiş yapabilirsin:
   - **Hata Analizi (varsayılan):** Yeşil doğru yakalanan (TP), mor kaçırılan (FN) ve turuncu fazladan işaretlenen (FP) bölgeler.
   - **Tahmin Katmanı:** Sonra (T2) görüntüsü üzerinde mavi TinyCD değişim tahmini.
   - **Olasılık Haritası:** Modelin piksel bazlı güven haritası ve `p > 0,5` eşik çizgisi.
   - **Yöntem Kıyası:** Aynı sahnede **Piksel Farkı** (`eşik 30`), **Siamese U-Net** (`logit > 0`) ve **TinyCD** (`p > 0,5`) yan yana (`val_56` için Siamese `%81,62`, TinyCD `%91,68`; aynı binaya üç yöntemin verdiği tahmin doğrudan gösterilebilir).
4. **Katman opaklığı** kaydırıcısı yalnızca görsel katmanın saydamlığını değiştirir; sahne F1 skoru, indirilen ikili maske ve oturumdaki Siamese tahmini değişmez.
5. **Örnek seç** listesinden **val_39** sahnesine geç. Önceki sonuç temizlenir; **Değişimi göster** düğmesine basınca TinyCD sahne F1'i **%75,59** (Siamese U-Net **%65,67**) olarak hesaplanır ve kaçırılan mor bölgeler doğrudan **Hata Analizi** görünümünde açılır. Üç yöntemi aynı ekranda kıyaslamak için **Yöntem Kıyası** sekmesine, modelin piksel bazındaki değişim skorunu (örneğin kaçırılan bir yapıda `0,5` eşiğinin altında kalan olasılığı) incelemek için **Olasılık Haritası** görünümüne geçebilirsin.
6. Doğrulama bölümünde **Rastgele örnek** düğmesine basarak açık sahne dışında rastgele bir doğrulama örneği seç ve **Değişimi göster** ile canlı tahmin al.
7. **Veri bölümü** seçicisinden **LEVIR dışı örnekler** sekmesine geç (**Rastgele örnek** düğmesi yalnızca `Doğrulama (64)` bölümünde aktiftir):
   - **Yer seç** listesi yalnızca temiz yer adlarını gösterir: **Irvine, Kaliforniya (Great Park)**, **Commerce City, Colorado (Reunion)**, **Meridian, Idaho (Boise Çevresi)**, **South Jordan, Utah (Daybreak)**, **Sacramento, Kaliforniya (Twin Rivers)**, **South Jordan, Utah (Founders Park)** ve **Fargo, Kuzey Dakota (River Drive South)**. Her iki görüntü **Önce (`<tarih>`)** ve **Sonra (`<tarih>`)** başlıklarıyla, altında yer, tarih, çözünürlük (`0,6 m/piksel`), alan, kaynak ve lisans bilgisiyle görünür.
   - Yerel `artifacts/custom_scenes/` dosyaları eksikse uygulama hata vermez; hazırlama komutunu (`MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python prepare_custom_scenes.py`) ekranda gösterir.
   - **Değişimi göster** düğmesine bas. Yer gerçeği etiketi olmadığı için **Hata Analizi** görünümü, **Sahne F1** ve **Precision / Recall** kartları gizlenir; üstte **Görüntü Boyutu** (`9 parça (256 x 256)` yansıtmalı parçalama ile, hem `720x720` hem kare olmayan `768x640` için), **En az 16 piksellik değişim bölgeleri** ve **Çıkarım Süresi** gösterilir. **Tahmin Katmanı** görünümünde sol sütunda temiz **Önce (`<tarih>`)** görüntüsü, sağ sütunda mavi maskeli **Sonra (`<tarih>`) · TinyCD Tahmini** görüntüsü yan yana açılır; **Olasılık Haritası** görünümünde de **Önce (`<tarih>`)** ile **Sonra (`<tarih>`) · Olasılık Haritası** yan yana gösterilir. **Yöntem Kıyası** görünümünde Piksel Farkı, Siamese U-Net ve TinyCD yan yana incelenebilir.
   - **Tahmin alanı ve görsel gözlem:** Bu sahneler etiketsizdir; aşağıda verilen piksel sayıları başarı ya da yanlış alarm oranı değil, yalnızca her yöntemin ürettiği ikili tahmin maskesinin boyutudur. Yeni konut inşaatı sahnelerinde TinyCD tahmin alanları: Irvine `140.293 px` (`95` bölge), Commerce City `47.837 px` (`87` bölge), Meridian `76.413 px` (`88` bölge), South Jordan Daybreak `87.339 px` (`93` bölge). Doğrulanmış konut yıkımı olan Twin Rivers sahnesinde TinyCD `2.710 px` (`16` bölge), Siamese `69.190 px` (`83` bölge), Piksel Farkı `264.728 px` (`297` bölge) üretir. Binaların sabit kaldığı ve mevsim/gölge farkı görülen Founders Park sahnesinde Piksel Farkı `236.598 px` (`635` bölge) işaretlerken hem TinyCD hem Siamese `0 px` (`0` bölge) üretir. Dört müstakil konutun ikinci tarihte görünmediği Fargo River Drive South sahnesinde TinyCD `400 px` (`2` bölge), Siamese `0 px` (`0` bölge), Piksel Farkı `155.157 px` (`820` bölge) üretir.
8. Alttaki **TinyCD değişim maskesini indir (.png)** düğmesinden sahnenin tam orijinal boyutunda (`1024x1024`, `720x720` veya `768x640`) siyah-beyaz ikili maskeyi indirebilirsin; etiketli LEVIR sahnelerinde **TinyCD karşılaştırma görselini indir (.png)** düğmesi de görünür. Üst başlıktaki ve karşılaştırma alt yazısındaki **%90,47** değeri yalnızca **LEVIR-CD resmi test F1'i** (128 çift) içindir.

Canlı gösterim kesilirse `artifacts/tinycd/stage4/val_56_karsilastirma.png` ve `artifacts/tinycd/stage4/val_39_karsilastirma.png` dosyalarını doğrudan açabilirsin.
