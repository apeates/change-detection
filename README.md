# Uydu Görüntülerinden Otomatik Bina Değişimi Tespiti

Bu proje, aynı bölgenin iki farklı tarihte çekilmiş yüksek çözünürlüklü RGB görüntüsünü karşılaştırarak yeni yapılan veya yıkılan binaları piksel düzeyinde tespit eder. Çalışma klasik fark yöntemlerinden kendi küçük U-Net modellerimize, ardından TinyCD mimarisinin kendi temiz eğitimine ilerler ve Mac üzerinde çalışan bir Streamlit arayüzü sunar.

## Veri ve Değerlendirme Protokolü

Ana kıyaslama [LEVIR-CD](https://justchenhao.github.io/LEVIR/) veri setinin resmi ayrımında yapıldı: **445 eğitim, 64 doğrulama ve 128 test görüntü çifti**. Her `1024x1024` görüntü kendi bölümü içinde 16 örtüşmesiz `256x256` parçaya bölündü.

TinyCD modeli (EfficientNet-B4 omurgalı yazar mimarisi), ImageNet başlangıcıyla projede **40 epoch** eğitildi ([train_tinycd.py](train_tinycd.py)). Karar eşiği eğitimden önce **`p > 0,5`** olarak sabitlendi. Checkpoint seçimi doğrulama bölümündeki global değişim F1 skoruyla yapıldı ve **epoch 40** (`%90,39` doğrulama F1) seçildi. Final testte 128 çiftteki örtüşmeyen **2.048** adet `256x256` parçadan gelen TP, FP ve FN piksel sayımları toplanarak global metrikler hesaplandı ([notebooks/evaluate_tinycd_final_colab.ipynb](notebooks/evaluate_tinycd_final_colab.ipynb)).

Resmi test ayrımında eğitim alanıyla kısmen örtüşen iki çift (`test_9.png` ve `test_19.png`) bulunduğu için aynı tahminlerden bu iki sahne çıkarılarak **126 çiftlik** duyarlılık sonucu da raporlandı ([docs/levir_split_audit.md](docs/levir_split_audit.md)).

## Doğrulanmış Sonuçlar

Yüzdeler değişim sınıfına aittir. Makale referansı, hazır ağırlığın yerel ölçümü ve kendi eğitimimiz ayrı satırlarda verilmiştir.

| Yöntem | Veri bölümü | Ağırlık kaynağı | F1 | Ek metrikler | Kanıt / kayıt |
|---|---|---|---:|---|---|
| Sabit eşikli RGB piksel farkı (`eşik 30`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %10,22 | | [baseline_diff.py](baseline_diff.py), [research_summary.md](research_summary.md) |
| RGB farkı + Otsu (`doğrulama eşiği 60`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %11,49 | | [benchmark_levir.py](benchmark_levir.py), [research_summary.md](research_summary.md) |
| RGB CVA (`doğrulama eşiği 180`) | LEVIR-CD test (128 çift) | Eğitimsiz klasik referans | %13,13 | | [benchmark_levir.py](benchmark_levir.py), [research_summary.md](research_summary.md) |
| Early Fusion U-Net (9. epoch, `eşik 0,35`) | LEVIR-CD test (128 çift) | Kendi eğitimimiz (10 epoch, 121.393 param) | %69,78 | | [early_fusion_unet.py](early_fusion_unet.py), [evaluate_test.py](evaluate_test.py), [research_summary.md](research_summary.md) |
| Siamese U-Net (30. epoch, `eşik 0,50`) | LEVIR-CD test (128 çift) | Kendi eğitimimiz (30 epoch, 121.177 param) | %77,64 | IoU %63,45, P %79,84, R %75,56 (126 çift: %77,86) | [early_fusion_unet.py](early_fusion_unet.py), [evaluate_test.py](evaluate_test.py), [research_summary.md](research_summary.md) |
| BIT (makale skoru) | LEVIR-CD test | Yayımlanmış makale referansı (Chen et al., 2022) | %89,31 | | [BIT makalesi](https://arxiv.org/abs/2103.00208) |
| BIT (çapraz kontrol) | LEVIR-CD test (128 çift, 2.048 parça) | Yayımlanmış ağırlık, bizim protokolümüzde, eğitim ve seçim geçmişi doğrulanmamış | %89,94 | IoU %81,72, iki değerlendiricide 0 farklı piksel | [levir_bit_crosscheck.py](levir_bit_crosscheck.py), [docs/bit_oscd_pilot.md](docs/bit_oscd_pilot.md) (yerel koşu: `runs/levir_bit_crosscheck/summary.json`) |
| **TinyCD (epoch 40, `p > 0,5`)** | **LEVIR-CD test (128 çift, 2.048 parça)** | **Kendi eğitimimiz (yazar mimarisi, ImageNet başlangıcı, 40 epoch)** | **%90,47** | **IoU %82,60, P %92,28, R %88,73** | [results/tinycd/summary.json](results/tinycd/summary.json), [results/tinycd/per_image.csv](results/tinycd/per_image.csv) |
| TinyCD duyarlılık (`test_9`, `test_19` hariç) | LEVIR-CD test (126 çift, 2.016 parça) | Aynı kilitli epoch 40 ağırlığı (`p > 0,5`) | %90,50 | IoU %82,66, P %92,29, R %88,78 | [results/tinycd/summary.json](results/tinycd/summary.json), [docs/levir_split_audit.md](docs/levir_split_audit.md) |

Kayıtlı `results/tinycd/per_image.csv` dosyasındaki 128 sahnenin piksel toplamları **TP 6.067.116, FP 507.370, FN 770.288** değerlerini verir (`2TP / (2TP + FP + FN) = %90,47`, LEVIR-CD resmi test F1'i).

## Bilinen Sınırlar ve LEVIR Dışı Gerçek Örnekler

### OSCD / Sentinel-2 Pilotu

Gerçek 10 m çözünürlüklü Sentinel-2 görüntüleri üzerinde bir keşif pilotu yapıldı ([oscd_pilot.py](oscd_pilot.py), [docs/bit_oscd_pilot.md](docs/bit_oscd_pilot.md)). LEVIR üzerinde eğitilen **Siamese U-Net**, Abu Dabi'deki tek görüntü çiftinde `0,50` eşiğinde boş tahmin üretti ve F1 **%0** oldu (aynı çiftte klasik RGB CVA `%13,96` F1 verdi). Çözünürlük (yaklaşık 0,5 m ile 10 m) ve etiket tanımı (tekil bina ile geniş kentsel değişim) farkları bu davranış için olası açıklamalardır.

### LEVIR Dışı Yüksek Çözünürlüklü NAIP Örnekleri

Modeli LEVIR-CD dışındaki gerçek dünya yüksek çözünürlüklü RGB hava fotoğraflarında sınamak için Teksas dışındaki beş farklı ABD eyaletinden (Kaliforniya, Colorado, Idaho, Utah, Kuzey Dakota) yedi **USDA Farm Service Agency (NAIP)** ortofoto çifti hazırlandı ([prepare_custom_scenes.py](prepare_custom_scenes.py), [custom_scenes.json](custom_scenes.json)). Görüntüler **Microsoft Planetary Computer** üzerinden `0,6 m/piksel` çözünürlükte pencere okumasıyla (COG) hizalanır; kaynak **ABD Kamu Malı (U.S. Public Domain)** kapsamındadır (`USDA Farm Service Agency (NAIP), hosted on Microsoft Planetary Computer`). Tüm sahneler model tahminine bakılmadan seçilmiştir.

| Yer adı | Tarihler | Boyut (`0,6 m/piksel`) | Gözlemlenen senaryo | Tahmin alanı özeti (etiketsiz; TinyCD `p > 0,5` / Siamese `logit > 0`) |
|---|---|---|---|---|
| **Irvine, Kaliforniya (Great Park)** | `2016-06-02` -> `2020-04-24` | `720x720` (`432,0 m x 432,0 m`) | Yeni konut inşaatı | TinyCD `140.293 px` (`95` bölge); Siamese `83.910 px` (`119` bölge). |
| **Commerce City, Colorado (Reunion)** | `2019-08-03` -> `2021-07-28` | `768x640` (`460,8 m x 384,0 m`) | Yeni konut inşaatı | TinyCD `47.837 px` (`87` bölge); Siamese `50.520 px` (`71` bölge). |
| **Meridian, Idaho (Boise Çevresi)** | `2019-07-14` -> `2023-07-11` | `720x720` (`432,0 m x 432,0 m`) | Yeni konut inşaatı | TinyCD `76.413 px` (`88` bölge); Siamese `72.988 px` (`63` bölge). |
| **South Jordan, Utah (Daybreak)** | `2018-09-09` -> `2024-07-08` | `720x720` (`432,0 m x 432,0 m`) | Yeni konut inşaatı | TinyCD `87.339 px` (`93` bölge); Siamese `54.489 px` (`86` bölge). |
| **Sacramento, Kaliforniya (Twin Rivers)** | `2016-06-21` -> `2020-06-17` | `720x720` (`432,0 m x 432,0 m`) | Doğrulanmış konut yıkımı (SHRA 2021 City CAPER, 2019 yazı) | TinyCD `2.710 px` (`16` bölge); Siamese `69.190 px` (`83` bölge); Piksel Farkı `264.728 px` (`297` bölge). |
| **South Jordan, Utah (Founders Park)** | `2018-09-09` -> `2024-07-08` | `720x720` (`432,0 m x 432,0 m`) | Sabit binalar, mevsim ve gölge farkı | TinyCD `0 px` (`0` bölge); Siamese `0 px` (`0` bölge); Piksel Farkı `236.598 px` (`635` bölge). |
| **Fargo, Kuzey Dakota (River Drive South)** | `2017-06-21` -> `2019-07-02` | `720x720` (`432,0 m x 432,0 m`) | İkinci tarihte görünmeyen yapılar (4 müstakil konut) | TinyCD `400 px` (`2` bölge); Siamese `0 px` (`0` bölge); Piksel Farkı `155.157 px` (`820` bölge). |

Bu yedi sahnede yer gerçeği maskesi olmadığı için demoda sahne F1, IoU veya Precision/Recall hesaplanmaz ve tahmin alanları başarı ya da yanlış alarm oranı olarak sunulmaz; `%90,47` yalnızca **LEVIR-CD resmi test F1'i** olarak gösterilir.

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

4. Eğitimden alınan `epoch_40-cae2a604.pt` ağırlığını SHA-256 doğrulamasıyla kur (`dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a`):

   ```sh
   .venv/bin/python tinycd_demo.py --install-checkpoint /dosya/yolu/epoch_40-cae2a604.pt
   ```

5. İsteğe bağlı üçlü **Yöntem Kıyası** için kilitli hafif Siamese U-Net ağırlığını `runs/reference_inputs/siamese_best.pt` yolunda tut (SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`). Bu dosya yoksa demo yine açılır ve Piksel Farkı ile TinyCD kıyası çalışmaya devam eder.

6. **LEVIR dışı örnekler** için NAIP hazırlık bağımlılıklarını (`rasterio`, `certifi`) kur, ardından yedi NAIP çiftini `artifacts/custom_scenes/` altına indir ve SHA-256 ile doğrula (mevcut doğrulanmış dosyalar tekrar indirilmez):

   ```sh
   .venv/bin/python -m pip install -r requirements-custom-scenes.txt
   MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python prepare_custom_scenes.py
   ```

   İlk kurulum tamamlandıktan sonra **LEVIR dışı örnekler** dahil tüm demo çevrimdışı çalışır ve dış ağ isteği yapmaz.

7. Demoyu başlat ve tarayıcıda **http://127.0.0.1:8501** adresini aç:

   ```sh
   ./run_tinycd_demo.sh
   ```

**Veri bölümü** seçicisinde `Doğrulama (64)`, yerel test klasörü varsa `Test (128)` ve harici NAIP çiftleri için `LEVIR dışı örnekler` yer alır. Doğrulama bölümünde **Rastgele örnek** düğmesiyle açık sahneyi hariç tutarak yeni bir örnek seçebilir, **LEVIR dışı örnekler** bölümünde **Yer seç** listesinden sahne seçerek **Önce (`<tarih>`)** / **Sonra (`<tarih>`)** görüntüleri üzerinde **Değişimi göster** ile tahmin alabilir ve **Yöntem Kıyası** görünümünde Piksel Farkı, Siamese U-Net ve TinyCD sonuçlarını yan yana görebilirsin. Etiketsiz dış sahnelerde **Görüntü Boyutu**, **En az 16 piksellik değişim bölgeleri** ve çıkarım süresi kartları gösterilir; orijinal boyuttaki maske **TinyCD değişim maskesini indir (.png)** düğmesiyle indirilebilir. Ayrıntılı sunum adımları için [docs/tinycd_demo.md](docs/tinycd_demo.md) dosyasına bak.

## Testleri Çalıştırma

```sh
MPLBACKEND=Agg MPLCONFIGDIR=artifacts/tinycd/mpl .venv/bin/python -B -m unittest discover -s tests -v
```

Yerel checkpoint ve `streamlit-deps` hazır olduğunda TinyCD birim testleri ve gerçek ağırlıkla arayüz kontrolü de bu komutla çalışır; dosyalar eksikse ilgili testler gerekçe vererek atlanır.

## Proje Yapısı

- `streamlit_tinycd.py`, `tinycd_demo.py`, `tinycd_demo_images.py`, `run_tinycd_demo.sh`: Yerel TinyCD çıkarım (64-2048 px yansıtmalı parçalama dahil) ve Streamlit demo uygulaması.
- `prepare_custom_scenes.py`, `custom_scenes.json`: LEVIR dışı NAIP ortofoto çiftlerini pencere okumasıyla indirip hizalayan ve SHA-256 ile doğrulayan hazırlık betiği ve katalog.
- `train_tinycd.py`, `tinycd_data.py`, `notebooks/train_tinycd_colab.ipynb`, `notebooks/evaluate_tinycd_final_colab.ipynb`: TinyCD Colab eğitimi ve kilitli final test akışı.
- `results/tinycd/`: Final LEVIR-CD test özeti (`summary.json`), tablo (`test_results.csv`) ve sahne bazlı piksel sayımları (`per_image.csv`).
- `baseline_diff.py`, `early_fusion_unet.py`, `train_unet.py`, `evaluate_test.py`, `benchmark_levir.py`: Klasik yöntemler, küçük Early Fusion / Siamese U-Net deneyleri ve kaydırma dayanıklılığı ölçümleri.
- `levir_bit_crosscheck.py`, `oscd_pilot.py`, `docs/bit_oscd_pilot.md`: BIT çapraz kontrolü ve Abu Dabi Sentinel-2 pilotu.
- `docs/`: Coğrafi ayrım denetimi (`levir_split_audit.md`), demo sunum rehberi (`tinycd_demo.md`) ve BIT/OSCD kılavuzu (`bit_oscd_pilot.md`).
- `tests/`: Veri yükleme, parçalama, model eğitimi, değerlendirme, OSCD pilotu ve TinyCD demo birim testleri.
