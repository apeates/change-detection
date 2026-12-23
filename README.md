# Uydu Görüntülerinden Otomatik Bina Değişimi Tespiti

Bu proje, aynı bölgenin iki farklı tarihte çekilmiş yüksek çözünürlüklü RGB görüntülerinden bina değişimlerini piksel düzeyinde tespit eder. TinyCD tek bir değişim maskesi üretir. Yapım ve kayıp ayrımı, varsa yön bilgisi içeren referans etiketlerinden gelir.

Ana uygulama **Building Change Detection Studio** (React ve FastAPI), ilk kurulumdan sonra yerel çalışır. Görüntüleri iki sırada da inceleyebilir, Piksel Farkı, Siamese U-Net ve TinyCD sonuçlarını aynı kadrajda karşılaştırabilir ve PNG indirebilirsiniz. Streamlit sürümü yedek olarak korunur.

## Veri ve Değerlendirme Protokolü

Ana kıyaslama [LEVIR-CD](https://justchenhao.github.io/LEVIR/) veri setinin resmi ayrımında yapıldı: **445 eğitim, 64 doğrulama ve 128 test görüntü çifti**. Her `1024x1024` görüntü kendi bölümü içinde 16 örtüşmesiz `256x256` parçaya bölündü.

TinyCD modeli (EfficientNet-B4 omurgalı yazar mimarisi), ImageNet başlangıcıyla projede **40 epoch** eğitildi ([train_tinycd.py](train_tinycd.py)). Karar eşiği eğitimden önce **`p > 0,5`** olarak sabitlendi. Standart eğitimde (`epoch_40-cae2a604.pt`) normal doğrulama F1'i `%90,39` iken görüntüler ters sırada (`B -> A`) verildiğinde doğrulama F1'i `%28,55`'e düştü. Bu yön bağımlılığını azaltmak için Aşama 2.5'te her eğitim çiftinde %50 olasılıkla A/B yer değiştiren **Temporal Swap Augmentation** uygulandı ([docs/tinycd_stage25.md](docs/tinycd_stage25.md)). Yeni **epoch 40** modeli (`epoch_40-485be246.pt`) normal doğrulamada **%90,87**, ters doğrulamada **%90,81** F1 elde etti ve uygulamanın varsayılan nihai modeli olarak seçildi.

Yeni model resmi LEVIR-CD test F1'inde eski modelin üzerinde değildir (`%90,42` ve `%90,47` neredeyse aynıdır); tercih gerekçesi görüntü sırasına karşı tutarlılık ve farklı değişim senaryolarındaki gözlemlerdir. Eski model araştırma ve yeniden üretilebilirlik amacıyla korunur ([docs/tinycd_models.md](docs/tinycd_models.md)).

Resmi test ayrımında eğitim alanıyla kısmen örtüşen iki çift (`test_9.png` ve `test_19.png`) bulunduğu için her iki TinyCD ağırlığında da **126 çiftlik** duyarlılık sonucu ayrıca raporlandı ([docs/levir_split_audit.md](docs/levir_split_audit.md)).

## Doğrulanmış Sonuçlar

Yüzdeler değişim sınıfına aittir. Makale referansı, hazır ağırlığın yerel ölçümü ve kendi eğitimlerimiz ayrı satırlarda verilmiştir.

| Yöntem | Veri bölümü | Ağırlık kaynağı | F1 | Ek metrikler | Kanıt / kayıt |
|---|---|---|---:|---|---|
| Sabit eşikli RGB piksel farkı (`eşik 30`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %10,22 | | [baseline_diff.py](baseline_diff.py), [research_summary.md](research_summary.md) |
| RGB farkı + Otsu (`doğrulama eşiği 60`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %11,49 | | [benchmark_levir.py](benchmark_levir.py), [research_summary.md](research_summary.md) |
| RGB CVA (`doğrulama eşiği 180`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %13,13 | | [benchmark_levir.py](benchmark_levir.py), [research_summary.md](research_summary.md) |
| Early Fusion U-Net (9. epoch, `eşik 0,35`) | LEVIR-CD test (128 çift) | Kendi eğitimimiz (10 epoch, 121.393 param) | %69,78 | | [early_fusion_unet.py](early_fusion_unet.py), [evaluate_test.py](evaluate_test.py), [research_summary.md](research_summary.md) |
| Siamese U-Net (30. epoch, `eşik 0,50`) | LEVIR-CD test (128 çift) | Kendi eğitimimiz (30 epoch, 121.177 param) | %77,64 | IoU %63,45, P %79,84, R %75,56 (126 çift: %77,86) | [early_fusion_unet.py](early_fusion_unet.py), [evaluate_test.py](evaluate_test.py), [research_summary.md](research_summary.md) |
| BIT (makale skoru) | LEVIR-CD test | Yayımlanmış makale referansı (Chen et al., 2022) | %89,31 | | [BIT makalesi](https://arxiv.org/abs/2103.00208) |
| BIT (çapraz kontrol) | LEVIR-CD test (128 çift, 2.048 parça) | Yayımlanmış ağırlık, bizim protokolümüzde, eğitim ve seçim geçmişi doğrulanmamış | %89,94 | IoU %81,72, iki değerlendiricide 0 farklı piksel | [levir_bit_crosscheck.py](levir_bit_crosscheck.py), [docs/bit_oscd_pilot.md](docs/bit_oscd_pilot.md) |
| TinyCD standart (epoch 40, `p > 0,5`, korunan temel) | LEVIR-CD test (128 çift, 2.048 parça) | Kendi eğitimimiz (ImageNet, 40 epoch, standart sıra) | %90,47 | IoU %82,60, P %92,28, R %88,73 (126 çift: %90,50; ters val: %28,55) | [results/tinycd/summary.json](results/tinycd/summary.json), [results/tinycd/per_image.csv](results/tinycd/per_image.csv) |
| **TinyCD Temporal Swap (epoch 40, `p > 0,5`, varsayılan)** | **LEVIR-CD test (128 çift, 2.048 parça)** | **Kendi eğitimimiz (ImageNet, 40 epoch, %50 Temporal Swap)** | **%90,42** | **IoU %82,51, P %91,86, R %89,03 (126 çift: %90,45; ters val: %90,81)** | [results/tinycd/temporal_swap/summary.json](results/tinycd/temporal_swap/summary.json), [results/tinycd/temporal_swap/per_image.csv](results/tinycd/temporal_swap/per_image.csv) |

Kayıtlı `results/tinycd/temporal_swap/per_image.csv` dosyasındaki 128 sahnenin piksel toplamları **TP 6.087.003, FP 539.524, FN 750.401** (`%90,42` F1); korunan standart modelin `results/tinycd/per_image.csv` toplamları **TP 6.067.116, FP 507.370, FN 770.288** (`%90,47` F1) değerlerini verir.

## Bilinen Sınırlar ve 16 LEVIR Dışı NAIP Örneği

### OSCD / Sentinel-2 Pilotu

Gerçek 10 m çözünürlüklü Sentinel-2 görüntüleri üzerinde bir keşif pilotu yapıldı ([oscd_pilot.py](oscd_pilot.py), [docs/bit_oscd_pilot.md](docs/bit_oscd_pilot.md)). LEVIR üzerinde eğitilen **Siamese U-Net**, Abu Dabi'deki tek görüntü çiftinde `0,50` eşiğinde boş tahmin üretti ve F1 **%0** oldu (aynı çiftte klasik RGB CVA `%13,96` F1 verdi). Çözünürlük (yaklaşık 0,5 m ile 10 m) ve etiket tanımı farkları bu davranış için olası açıklamalardır.

### 16 Yüksek Çözünürlüklü NAIP Demo Örneği

Uygulamadaki **LEVIR dışı örnekler** bölümü, Teksas dışındaki farklı ABD eyaletlerinden **USDA Farm Service Agency (NAIP)** ortofoto çiftlerinden oluşan toplam **16 hazır sahneyi** 5 kategori altında sunar (`0,6 m/piksel`, Microsoft Planetary Computer, ABD Kamu Malı).

- **7 etiketsiz sahne** ([custom_scenes.json](custom_scenes.json), `artifacts/custom_scenes/`): Irvine, Commerce City, Meridian, South Jordan (Daybreak), Sacramento (Twin Rivers), South Jordan (Founders Park), Fargo (River Drive South). Bu sahnelerde yer gerçeği yoktur; yalnızca görsel inceleme ve tahmin alanı gösterilir.
- **9 manuel piksel referanslı sahne** ([stage25b_loss_eval.json](stage25b_loss_eval.json), kaynak etiket paketi `data/annotations/naip/`, yerel çalışma kopyası `runs/stage25/labels/`): Chicago, Kansas City, Cincinnati, Louisville, Atlanta, Richmond, Norfolk, Phoenix, Denver. Tüm karede üretilmiş proje içi manuel referans maskeleri (`0` sabit, `1` kayıp yapı, `2` yeni yapı, `255` belirsiz / değerlendirme dışı; `reviewed=false`) ve RFC 7946 uyumlu GeoJSON çatı poligonları içerir ([docs/stage25b_loss_eval_protocol.md](docs/stage25b_loss_eval_protocol.md), [docs/stage25b_qa_report.md](docs/stage25b_qa_report.md)).

| Kategori | Sahneler (toplam 16) | Referans durumu |
|---|---|---|
| **Yeni bina yapımı (4)** | Irvine (CA), Commerce City (CO), Meridian (ID), South Jordan Daybreak (UT) | Etiketsiz (yalnız görsel) |
| **Küçük ölçekli bina kaybı (4)** | Fargo (ND); Chicago (IL), Kansas City (MO), Cincinnati (OH) | Fargo etiketsiz; diğer 3 sahne manuel piksel referanslı |
| **Orta ve büyük ölçekli yıkım (5)** | Sacramento Twin Rivers (CA); Louisville (KY), Atlanta (GA), Richmond (VA), Norfolk (VA) | Twin Rivers etiketsiz; diğer 4 sahne manuel piksel referanslı |
| **Karma değişim (yapım ve yıkım) (2)** | Phoenix (AZ), Denver (CO) | 2 sahne manuel piksel referanslı |
| **Değişim olmayan kontrol örnekleri (1)** | South Jordan Founders Park (UT) | Etiketsiz (kontrol) |

**Sınırlılık ve dürüst raporlama notu:** 9 etiketli sahnedeki referanslar proje içinde hazırlanmış manuel piksel maskeleridir; resmi LEVIR-CD test sonuçlarından ayrıdır ve demo kataloğuna dahil edildikleri için kör/bağımsız benchmark olarak sunulmazlar. Gerçek yeni model ile bu 9 sahnede büyük/parlak yıkım ve karma sahnelerde güçlü tespitler gözlenirken (ör. Atlanta `%84,75`, Denver `%81,01`, Richmond `%67,17`, Norfolk `%62,98`), küçük ölçekli veya koyu çatılı/gölgeli yıkımlarda modelin belirgin biçimde zorlandığı veya boş tahmin ürettiği (Chicago `%3,29`; Kansas City, Cincinnati, Louisville `%0,00`) açıkça kayıt altındadır.

## Mac Kurulumu ve Canlı Demo

Demo ilk kurulum tamamlandıktan sonra çevrimdışı çalışır. Doğrulama görüntüleri (`data/levir-cd/val/`) depoda hazırdır.

1. Python 3.11+ ile sanal ortam oluştur ve temel paketleri kur:

   ```sh
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements-train.txt torchvision
   ```

2. Streamlit arayüz bağımlılıklarını ayrı demo klasörüne kur:

   ```sh
   .venv/bin/python -m pip install --target artifacts/tinycd/streamlit-deps \
     -c requirements.txt -r requirements-demo.txt
   ```

3. Sabitlenmiş TinyCD kaynak dosyalarını (`1696827ffb7473c448591aaaa4434d4d4934a1ba`) yerel model klasörüne indir:

   ```sh
   mkdir -p artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models
   touch artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/__init__.py
   curl -fsSL https://raw.githubusercontent.com/AndreaCodegoni/Tiny_model_4_CD/1696827ffb7473c448591aaaa4434d4d4934a1ba/models/change_classifier.py \
     -o artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/change_classifier.py
   curl -fsSL https://raw.githubusercontent.com/AndreaCodegoni/Tiny_model_4_CD/1696827ffb7473c448591aaaa4434d4d4934a1ba/models/layers.py \
     -o artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/layers.py
   ```

4. Temporal Swap eğitiminden alınan varsayılan `epoch_40-485be246.pt` ağırlığını SHA-256 doğrulamasıyla kur (`d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b`):

   ```sh
   .venv/bin/python tinycd_demo.py --install-checkpoint /dosya/yolu/epoch_40-485be246.pt
   ```

5. İsteğe bağlı üçlü **Yöntem Kıyası** için kilitli hafif Siamese U-Net ağırlığını `runs/reference_inputs/siamese_best.pt` yolunda tut (SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`).

6. **LEVIR dışı örnekler (16 sahne):** Kaynak görüntü hazırlama ve izlenen etiket geri yükleme adımları ayrıdır:

   - Kaynak NAIP görüntü çiftlerini hazırla veya doğrula (`rasterio`, `certifi` gerekir):

     ```sh
     .venv/bin/python -m pip install -r requirements-custom-scenes.txt
     MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python prepare_custom_scenes.py
     MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python stage25b_loss_eval.py
     ```

   - 9 sahnenin izlenen etiket paketini (`data/annotations/naip/<id>/` -> `runs/stage25/labels/<id>/`) geri yükle ve doğrula (aynı dosyalar değişmez, yerelde farklı dosya varsa üzerine yazılmaz ve fark bildirilir):

     ```sh
     .venv/bin/python -B stage25b_labeling.py --verify-annotations
     .venv/bin/python -B stage25b_labeling.py --restore-annotations
     ```

7. **Studio kurulumu ve çalıştırma**. Node.js ve npm kurulu olmalı. Proje kökünde bağımlılıkları bir kez kur:

   ```sh
   .venv/bin/python -m pip install --target artifacts/studio/deps -r requirements-studio.txt
   npm --prefix studio/frontend ci
   ```

   İlk terminalde [yerel API'yi](docs/studio_api.md) başlat:

   ```sh
   ./run_studio_api.sh
   ```

   İkinci terminalde proje kökünden arayüzü başlat:

   ```sh
   npm --prefix studio/frontend run dev
   ```

   [Studio'yu aç](http://127.0.0.1:5173/). Katalogdan bir sahne seçip **Değişimi göster** düğmesine bas. **Kıyas** iki tarih arasında geçiş sağlar. **Yöntem kıyası** üç yöntemin sonucunu yan yana gösterir. Girdi sırası değiştiğinde yeniden tahmin başlat. **Görseli indir** menüsünde karşılaştırma, tahmin, olasılık haritası ve uygun referans varsa hata analizi bulunur.

Ayrıntılı sunum adımları için [docs/tinycd_demo.md](docs/tinycd_demo.md) dosyasına, yerel API sözleşmesi için [docs/studio_api.md](docs/studio_api.md) dosyasına, geçmiş deney kayıtları ve araçları için [research_summary.md](research_summary.md) ile [docs/tinycd_models.md](docs/tinycd_models.md) dosyalarına bak.

## Komut Ayrımı (Demo, API, Hazırlama, Araştırma)

- **Streamlit demosu (yedek):** `./run_tinycd_demo.sh` (varsayılan `epoch_40-485be246.pt`, çevrimdışı).
- **Yerel Studio API:** `./run_studio_api.sh` (`http://127.0.0.1:8000`, tek worker, 16 dış sahne ve yerelde bulunan LEVIR-CD bölümleri).
- **Veri hazırlama ve etiket kurtarma:** `prepare_custom_scenes.py`, `stage25b_loss_eval.py` (NAIP görüntüleri), `stage25b_labeling.py --restore-annotations` (izlenen 9 sahne etiketi).
- **Geçmiş deneyler ve denetim (tarihsel / araştırma):** `results/tinycd/` arşivleri, `tinycd_direction_audit.py` (açıkça eski `epoch_40-cae2a604.pt` doğrulama kaydı için sabitlenmiştir), `train_tinycd.py`, `train_unet.py`, `evaluate_test.py`, `benchmark_levir.py`, `levir_bit_crosscheck.py`, `oscd_pilot.py`.

## Testleri Çalıştırma

```sh
MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl PYTHONPATH=artifacts/studio/deps:artifacts/tinycd/streamlit-deps \
  .venv/bin/python -B -m unittest discover -s tests -v
```

## Proje Yapısı

- `studio/backend/`, `run_studio_api.sh`, `requirements-studio.txt`: Yerel FastAPI arka ucu (`127.0.0.1:8000`), sahne kataloğu, sıralı görüntü çiftleri, yöntem kıyası ve PNG çıktıları.
- `studio/frontend/`: React ve TypeScript ile görüntü inceleme, katmanlar ve eş zamanlı yöntem kıyası.
- `streamlit_tinycd.py`, `tinycd_demo.py`, `tinycd_demo_images.py`, `run_tinycd_demo.sh`: Ortak Temporal Swap TinyCD çıkarım/metrik çekirdeği (`64-2048 px` yansıtmalı parçalama, 255-hariç hata analizi) ve çalışan Streamlit yedek demosu.
- `prepare_custom_scenes.py`, `custom_scenes.json`: 7 etiketsiz LEVIR dışı NAIP sahnesi hazırlık betiği ve kataloğu.
- `data/annotations/naip/`: 9 NAIP sahnesi için Git'te izlenen taşınabilir etiket kaynak paketi (`polygons.geojson`, `label.png`, `annotation.json`; tek doğruluk kaynağı).
- `stage25b_loss_eval.py`, `stage25b_loss_eval.json`, `stage25b_labeling.py`: 9 manuel piksel referanslı NAIP sahnesi, hafif 16 sahnelik demo katalog yükleyicisi ve çatı poligonu / geri yükleme araçları.
- `train_tinycd.py`, `tinycd_data.py`, `build_temporal_notebook.py`, `tinycd_direction_audit.py`, `tinycd_loss_masks.py`: Standart ve Temporal Swap TinyCD eğitim, yön denetimi ve maske araçları.
- `results/tinycd/`: Standart model (`summary.json`, `per_image.csv`, `test_results.csv`) ve Temporal Swap nihai model (`temporal_swap/summary.json`, `temporal_swap/per_image.csv`) doğrulanmış LEVIR-CD test kayıtları.
- `baseline_diff.py`, `early_fusion_unet.py`, `train_unet.py`, `evaluate_test.py`, `benchmark_levir.py`: Klasik yöntemler ve küçük U-Net deneyleri.
- `docs/`: Model kayıtları (`tinycd_models.md`), demo kılavuzu (`tinycd_demo.md`), Aşama 2.5 protokol/QA belgeleri (`tinycd_stage25.md`, `stage25b_loss_eval_protocol.md`, `stage25b_qa_report.md`), ayrım denetimi (`levir_split_audit.md`) ve BIT/OSCD kılavuzu (`bit_oscd_pilot.md`).
- `tests/`: Model, çıkarım, 16 dış sahne, 255-hariç metrikler, Streamlit AppTest ve eğitim birim testleri.
