# LEVIR-CD BIT çapraz kontrolü ve OSCD pilotu

İki komut hazır ağırlıklarla çıkarım yapar. Önceki LEVIR test sonucumuz hafif Siamese U-Net için %77,64 F1, standart TinyCD için %90,47 F1, güncel varsayılan Temporal Swap TinyCD için %90,42 F1.

## LEVIR-CD

Colab notebook'unda GPU'yu aç, Drive'ı bağla ve 3. adımda yalnızca 128 test çiftini hazırla. Proje kökünden şu komutları çalıştır. BIT_CD deposunun sabit sürümü ve yayımlanan checkpoint dosyası çapraz kontrol betiğinde doğrulanır.

```bash
python -m pip install -r requirements-train.txt torchvision einops
git clone https://github.com/justchenhao/BIT_CD.git /content/BIT_CD
git -C /content/BIT_CD checkout adcd7aea6f234586ffffdd4e9959404f96271711

python -u levir_bit_crosscheck.py --device cuda --data-root /content/levir_cd_data \
  --upstream /content/BIT_CD --checkpoint /content/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
  --output-dir /content/levir_bit_crosscheck_smoke --smoke

python -u levir_bit_crosscheck.py --device cuda --data-root /content/levir_cd_data \
  --upstream /content/BIT_CD --checkpoint /content/BIT_CD/checkpoints/BIT_LEVIR/best_ckpt.pt \
  --output-dir /content/drive/MyDrive/change-detection-runs/levir_bit_crosscheck
```

Yerelde aynı komut `--device cpu` ile çalışır. Resmi değerlendirme sınıfının TP/FP/FN sayımları, yerel görüntü birleştirme hattının sayımları ve piksel uyuşmazlıkları `summary.json` ve `per_image.csv` dosyalarında yer alır. `report.md`, F1'i makaledeki %89,31 ile karşılaştırır. Uyuşmazlık varsa ilk farklı parçanın kimliği raporda görünür. Sonuç klasörü yeni bir yol olmalı. Mac CPU koşusunda 128 çiftin tamamında iki hat sıfır farklı tahmin pikseliyle eşleşti. İki hat da %89,9415 F1 verdi. Makaledeki değerle +0,6315 yüzde puan farkın kaynağı bu deneyde belirlenmedi.

[Resmi BIT kodu](https://github.com/justchenhao/BIT_CD) · [BIT makalesi](https://arxiv.org/abs/2103.00208)

## OSCD

OSCD'nin Images ve Train Labels ZIP arşivlerini yayıncının sayfasından indirip `runs/reference_inputs/oscd-images.zip` ve `runs/reference_inputs/oscd-train.zip` adlarıyla kaydet. Siamese için önceki ana testteki `siamese_v1_linear_e30/full/best.pt` dosyasını `runs/reference_inputs/siamese_best.pt` yoluna yerleştir.

```bash
python -m pip install -r requirements-train.txt rasterio==1.4.4
python oscd_pilot.py --images runs/reference_inputs/oscd-images.zip \
  --labels runs/reference_inputs/oscd-train.zip \
  --checkpoint runs/reference_inputs/siamese_best.pt --output-root runs/oscd_pilot
```

İlk tam çift Abu Dabi. Yayıncının hizalanmış T1 RGB bantları özgün T1 ile piksel piksel eşleşiyor. Bu eşleşmeyle kayıt ızgarası özgün T1 dosyasından alınıyor. Abu Dabi'nin TIFF etiketi 1 ve 2 kodlarını kullanıyor. Kodlar yayıncının PNG etiketiyle çapraz doğrulanıyor. Körlemesine koordinat ataması yapılmasını giriş denetimleri engelliyor.

Hazır `abudhabi.qgz` projesi ve `qgis_overlay.png` önizlemesi gerçek pilot çalıştırmasının çıktı klasöründedir. QGIS'te yeni bir proje açarsan aynı klasörden `t1_rgb.tif`, `t2_rgb.tif`, `reference.tif`, `cva_mask.tif` ve `siamese_mask.tif` katmanlarını aç. Harita `EPSG:32640` projeksiyonunda 10 m çözünürlükte. İkili maskelerde 0 değişimsiz, 1 değişim ve 255 NoData. `comparison.png` piksel hatalarını gösterir. OSCD etiketi bina dışındaki kentsel değişimleri de kapsar. Tek sahnenin F1'i keşif amaçlı bir ölçümdür. Veri arşivinde ayrı bulut maskesi bulunmadığı raporda kayıtlı.

[OSCD veri kaynağı](https://rcdaudt.github.io/oscd/)
