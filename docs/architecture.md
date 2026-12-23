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
- `tools/`: Yeni paket ağacından Colab çalışma paketi üreten `build_temporal_notebook.py`.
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
- **Resmi LEVIR-CD test özeti:** `results/tinycd/` arşiv dosyaları. API ve arayüz özet metinleri `format_official_benchmark_note_tr()` üzerinden bu kayıtlardan dinamik okunur; test görüntü dizini taranmaz.
- **9 NAIP sahnesi manuel piksel etiketleri:** Git'te izlenen `data/annotations/naip/<id>/` paketi (`polygons.geojson`, `label.png`, `annotation.json`). Yerel `runs/stage25/labels/<id>/` çalışma kopyası buradan doğrulanır ve geri yüklenir.
- **Dış sahne manifestleri:** `custom_scenes.json` (7 etiketsiz sahne) ve `stage25b_loss_eval.json` (9 manuel piksel referanslı sahne).

## 4. Colab Yeniden Üretilebilirlik Sınırı

- `notebooks/` altındaki mevcut defterler (`train_tinycd_colab.ipynb`, `train_tinycd_stage25_colab.ipynb`, `evaluate_tinycd_final_colab.ipynb`, `train_unet_colab.ipynb`) tarihsel deneylerin yeniden düzenleme öncesi commit SHA'larıyla birebir yeniden üretimi için dondurulmuştur ve değiştirilmez.
- Yeni paket yapısından güncel Colab paketi oluşturmak için `tools/build_temporal_notebook.py` kullanılır. Bu araç `change_detection/` altındaki geçişli modül bağımlılıklarını, paket `__init__.py` dosyalarını ve `requirements*.txt` dosyalarını yol doğrulamasıyla paketler.
