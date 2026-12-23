# Proje Mimarisi

Bu belge, `change-detection` deposundaki paket sınırlarını, bağımlılık yönünü, tek doğruluk kaynaklarını ve Colab yeniden üretilebilirlik sınırını özetler.

## 1. Modül Sınırları

- `change_detection/`: Ortak Python çekirdek paketi.
  - `paths.py`, `constants.py`: Standart kütüphane tabanlı kanonik yollar, eşikler, SHA-256 doğrulama özetleri ve ortak katman renkleri.
  - `data/`: LEVIR-CD, TinyCD, S2Looking ve karma veri yükleyicileri ile parçalama yardımcıları.
  - `models/`: Early Fusion / Siamese U-Net, BIT ve hafif U-Net çıkarım sarmalayıcısı (`unet_inference.py`).
  - `evaluation/`: Karışıklık matrisi, 255-hariç metrikler (`metrics.py`, `ReferenceSpec`) ve LEVIR / S2Looking değerlendirme betikleri.
  - `visualization/`: Ortak katman ve rapor PNG üretimi (`tinycd_demo_images.py`).
  - `inference/`: TinyCD (`tinycd.py`), Siamese U-Net (`siamese.py`) ve RGB piksel farkı (`baseline_diff.py`) çıkarım çekirdekleri.
  - `scenes/`: 16 sahnelik NAIP kataloğu (`external_catalog.py`), görüntü hazırlığı (`prepare_custom_scenes.py`, `stage25b_loss_eval.py`), kayıp maskeleri (`tinycd_loss_masks.py`) ve `labeling/` alt paketi (`geometry`, `review`, `package`, `cli`).
  - `training/`: TinyCD, U-Net ve karma eğitim betikleri.
  - `research/`: Yön denetimi, BIT çapraz kontrolü, OSCD pilotu ve sahne inceleme araçları.
- `studio/backend/`: Yerel FastAPI sunucusu (`app.py`, `runtime.py`, `scenes.py`, `uploads.py`, `rendering.py`, `payloads.py`).
- `studio/frontend/`: React ve TypeScript ön yüzü (`App.tsx`, `SceneSidebar`, `StageCanvas`, `MethodCompareView`, `StageLegend`, `InspectorPanel`, `InspectorMetrics`, `DownloadMenu`, ortak `useCameraPan` kancası ve birim testleri).
- `apps/streamlit/`: Yedek olarak korunan Streamlit demosu (`streamlit_tinycd.py`).
- `tools/`: Yeni paket ağacından izlenmeyen `artifacts/notebooks/` altına Colab çalışma paketi üreten `build_temporal_notebook.py` (`python -m tools.build_temporal_notebook`).
- Kök dizindeki 4 CLI uyumluluk katmanı: `tinycd_demo.py`, `prepare_custom_scenes.py`, `stage25b_loss_eval.py`, `stage25b_labeling.py`.

## 2. Bağımlılık Yönü

Bağımlılıklar yapraktan üst katmana doğru tek yönlü akar:

```text
paths.py, constants.py
  -> evaluation/metrics.py, scenes/external_catalog.py, models/unet_inference.py
  -> data/, models/, visualization/, scenes/
  -> inference/, training/, research/
  -> studio/backend/, apps/streamlit/, tools/
```

- **Hafif içe aktarım sınırı:** `change_detection.paths`, `change_detection.constants`, `change_detection.evaluation.metrics`, `change_detection.scenes.external_catalog`, `studio.backend.scenes` ve `studio.backend.uploads` içe aktarıldığında `torch`, `matplotlib`, `fastapi`, `streamlit` veya `rasterio` yüklemez.
- **Studio arka uç ayrımı:** `app.py` yönlendirme ve eşzamanlılık kilitlerini yönetir; `scenes.py` mtime/boyut tabanlı manifest önbelleğiyle sahne çözümünü, `uploads.py` girdi doğrulamasını, `rendering.py` katman/rapor PNG üretimini, `payloads.py` ise JSON yanıt kurulumunu üstlenir.
- **Ters bağımlılık yok:** `data/` modülleri `evaluation/` katmanını içe aktarmaz; çıkarım modülleri eğitim döngülerine bağlı değildir.

## 3. Tek Doğruluk Kaynakları

- **Kanonik yollar ve ortam geçersiz kılmaları:** `change_detection/paths.py` (`CUSTOM_SCENES_ROOT`, `STAGE25B_LABELS_ROOT`).
- **Sabit eşikler, SHA-256 değerleri ve katman renkleri:** `change_detection/constants.py` (`THRESHOLD = 0.5`, `PIXEL_BASELINE_THRESHOLD = 30`, `MIN_REGION_PIXELS = 16`, `SEMANTIC_COLORS_RGB`). Renkler `studio/frontend/src/designSystem.ts` ve `studio/frontend/src/styles/tokens.css` ile birebir eşleşir.
- **Resmi LEVIR-CD test özeti (`load_archived_benchmark` / `format_official_benchmark_note_tr`):** Aktif ve tarihsel TinyCD değerleri `results/tinycd/` JSON arşivlerinden dinamik okunur; Piksel Farkı ve Siamese U-Net 128 çiftlik test değerleri ise `change_detection/inference/tinycd.py` içinde kodda sabit tarihsel kayıtlardır. Test görüntü dizini taranmaz.
- **9 NAIP sahnesi manuel piksel etiketleri:** Git'te izlenen `data/annotations/naip/<id>/` paketi (`polygons.geojson`, `label.png`, `annotation.json`). Yerel `runs/stage25/labels/<id>/` çalışma kopyası buradan doğrulanır ve geri yüklenir.
- **Dış sahne manifestleri:** `custom_scenes.json` (7 etiketsiz sahne) ve `stage25b_loss_eval.json` (9 manuel piksel referanslı sahne).

### Skor Kaynakları ve Doğrulama Sınırı

Aşağıdaki tablo, API (`/api/benchmark`, `/api/results/{id}/compare`) ve arayüzde görünen skorların okunduğu gerçek kaynağı ve doğrulama sınırını ayırır. 128 çiftlik resmi test skoru, 126 çiftlik duyarlılık sonucu ve açık sahne F1'i ayrı kavramlardır; ters sıralı (`T2 -> T1`) sahne değerlendirmesi resmi test sonucu değildir.

| Yöntem / Skor | Kapsam | Okunduğu kaynak | Doğrulama sınırı |
|---|---|---|---|
| **TinyCD Temporal Swap** (`%90,42` F1, `%82,51` IoU, `%91,86` P, `%89,03` R; 126 çift `%90,45`) | 128 çift resmi test + 126 çift duyarlılık | `results/tinycd/temporal_swap/summary.json` (`official`, `sensitivity`) üzerinden dinamik okunur | Takip edilen makine okunabilir arşiv; `results/tinycd/temporal_swap/per_image.csv` piksel toplamlarıyla uyumlu |
| **TinyCD Standart** (`%90,47` F1, `%82,60` IoU, `%92,28` P, `%88,73` R; 126 çift `%90,50`) | 128 çift resmi test + 126 çift duyarlılık | `results/tinycd/summary.json` (`official`, `sensitivity`) üzerinden dinamik okunur | Takip edilen makine okunabilir arşiv; `results/tinycd/per_image.csv` ve `test_results.csv` ile uyumlu |
| **Siamese U-Net** (`%77,64` F1, `%63,45` IoU, `%79,84` P, `%75,56` R) | 128 çift tarihsel test | `change_detection/inference/tinycd.py` içinde kodda sabit tarihsel değerler | Depoda bağımsız makine okunabilir test JSON/CSV dosyası yok; önceki deney kaydına (`research_summary.md`) dayanır, bu turda yeniden üretilmedi |
| **Piksel Farkı (`eşik 30`)** (`%10,22` F1) | 128 çift tarihsel test | `change_detection/inference/tinycd.py` içinde kodda sabit tarihsel değer | Depoda test için bağımsız makine okunabilir JSON/CSV yok (`outputs/baseline_val_t30/summary.json` yalnız 64 çift doğrulama setidir); bu turda yeniden üretilmedi |
| **Açık sahne skoru (normal / ters sıra)** | Seçili tek sahne | O anki sahnenin geçerli referansı ile anlık hesaplanır | 128 çiftlik resmi testten ve 126 çiftlik duyarlılıktan ayrıdır; ters sırada yönlü sınıflar gizlenir ve resmi test sonucu olarak sunulmaz |

## 4. Colab Defterleri ve Yeniden Üretilebilirlik Sınırı

`notebooks/` altındaki dört tarihsel defter değiştirilmeden korunur; ancak hepsi sabit commit ile çalışmaz. `train_tinycd_colab.ipynb` ve `train_unet_colab.ipynb` varsayılan olarak `PROJECT_REF = "main"` kullanır ve eski düz kök dosya düzenini beklediği için güncel `main` üzerinde doğrudan çalışmaz.

| Defter | Kaynak alma şekli | Varsayılan `PROJECT_REF` | Beklenen eski dosyalar / çağrılar | Güncel `main` uyumu | Önerilen kullanım |
|---|---|---|---|---|---|
| `notebooks/train_tinycd_colab.ipynb` | `git sparse-checkout --no-cone` (`PROJECT_FILES`) | `"main"` | 8 kök dosya: `train_tinycd.py`, `tinycd_data.py`, `levir_data.py`, `levir_tiles.py`, `baseline_diff.py`, 3 `requirements*.txt` | **Uyumsuz** (5 `.py` `change_detection/` altına taşındı) | Colab kopyasında `PROJECT_REF` değerini düz kök uyumlu `3839d42e48fe792ca59961435cfde1d004fde05f` SHA'sına veya devam koşusundaki özgün manifest SHA'sına ayarla. |
| `notebooks/train_unet_colab.ipynb` | `git clone --depth 1 --filter=blob:none --sparse --branch main` (kök dosyalar) | `'main'` | Adına rağmen BIT akışını çalıştırır: `train_unet.py --model bit`, `evaluate_bit.py`, `evaluate_test.py`, `benchmark_levir.py`, `levir_bit_crosscheck.py` ve yerel importları (toplam 12 kök `.py` + `requirements-train.txt`) | **Uyumsuz** (12 `.py` `change_detection/` altına taşındı) | Colab kopyasında `PROJECT_REF` değerini `3839d42e48fe792ca59961435cfde1d004fde05f` SHA'sına veya önceki koşunun özgün commit SHA'sına ayarla. |
| `notebooks/train_tinycd_stage25_colab.ipynb` | Gömülü `SOURCE_JSON` + `SOURCE_SHA256` (`33f746828f91...`) | Yok | Kendi içine gömülü 8 eski kök dosyası | **Bağımsız** (GitHub `main` çekmez) | Tarihsel Aşama 2.5 gömülü paketi olarak dondurulmuştur; aynı koşuyu incelemek veya sürdürmek için olduğu gibi kullanılır. |
| `notebooks/evaluate_tinycd_final_colab.ipynb` | Sabit `PROJECT_COMMIT` üzerinden ham GitHub indirmesi + SHA-256 | Sabit `fa124d54...` | `levir_data.py`, `levir_tiles.py`, `baseline_diff.py` + sabit upstream TinyCD dosyaları | **Bağımsız** (`main` yerine sabit SHA indirir) | Standart TinyCD final test değerlendirme kaydı için olduğu gibi kullanılır. |

### Commit SHA ayrımı ve `PROJECT_REF` örneği

- **Düz kök düzeni doğrulanan aday SHA (`3839d42e48fe792ca59961435cfde1d004fde05f`):** Yerel `git ls-tree` ve `git show` ile hem `train_tinycd_colab.ipynb` içindeki 8 `PROJECT_FILES` dosyasının hem de `train_unet_colab.ipynb` alt süreç girişlerinin gerektirdiği 12 kök `.py` dosyasının (`baseline_diff.py`, `benchmark_levir.py`, `bit.py`, `early_fusion_unet.py`, `evaluate_baseline.py`, `evaluate_bit.py`, `evaluate_test.py`, `evaluate_unet.py`, `levir_bit_crosscheck.py`, `levir_data.py`, `levir_tiles.py`, `train_unet.py`) ve `requirements*.txt` dosyalarının bu commit'te kök dizinde eksiksiz yer aldığı doğrulandı. Bu kontrol yalnızca dosya düzeni ve import kapanışını doğrular; Colab üzerinde canlı GPU eğitimi bu turda çalıştırılmamıştır.
- **Kayıtlı test değerlendirme SHA'sı (`fa124d54b27fee6486614b279fa97a01289b52bb`):** `results/tinycd/summary.json` içindeki `project_commit` alanı ve `evaluate_tinycd_final_colab.ipynb` bu SHA'ya bağlıdır. Bu kayıt final test değerlendirmesine aittir; ek kanıt olmadan orijinal eğitim koşusunun commit'i olarak kabul edilmez.
- **Devam (resume) kuralı:** Mevcut bir eğitimi sürdürürken dosya düzeni uyumlu genel bir SHA yerine ilgili koşu manifestindeki özgün commit SHA'sı, aynı defter ve aynı kaynak kimliği kullanılmalıdır.
- **Colab çalışma kopyasında `PROJECT_REF` ayarı (defteri repoda değiştirmeden):**

```python
PROJECT_REF = "3839d42e48fe792ca59961435cfde1d004fde05f"
```

- **Yeni paket ağacından güncel Stage 2.5 defteri üretimi:** Tarihsel `notebooks/train_tinycd_stage25_colab.ipynb` dosyasından ayrı olarak, güncel `change_detection/` paketini paketleyen yeni bir defter üretmek için repo kökünden şu komut çalıştırılır (doğrudan `.venv/bin/python tools/build_temporal_notebook.py` çağrısı da `PYTHONPATH` olmadan çalışır):

```sh
.venv/bin/python -m tools.build_temporal_notebook
```

Varsayılan çıktı Git dışında tutulan `artifacts/notebooks/train_tinycd_stage25_colab.ipynb` yoluna yazılır; araç `notebooks/` altındaki izlenen tarihsel defterlerin veya kaynak defterin üzerine yazmayı reddeder.
