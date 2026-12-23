# TinyCD Model Kayıtları

Bu belge projedeki kilitli TinyCD ağırlıklarını, kalıcı yerel yollarını, SHA-256 doğrulama değerlerini ve doğrulanmış LEVIR-CD ölçüm sonuçlarını kaydeder. Model ağırlık dosyaları `.gitignore` içindeki `/artifacts/tinycd/` kuralı gereği Git sürüm takibine alınmaz.

## Kilitli Ağırlıklar

| Rol | Dosya yolu (kalıcı) | Eğitim yöntemi | Epoch | Karar eşiği | SHA-256 |
|---|---|---|---:|---|---|
| **Ana model (Aşama 2.5)** | `artifacts/tinycd/epoch_40-485be246.pt` | EfficientNet-B4 TinyCD, ImageNet başlangıcı, %50 olasılıklı Temporal Swap Augmentation (40 epoch) | 40 | `p > 0,5` | `d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b` |
| **Önceki temel model (Aşama 1)** | `artifacts/tinycd/epoch_40-cae2a604.pt` | EfficientNet-B4 TinyCD, ImageNet başlangıcı, standart sıralı eğitim (40 epoch) | 40 | `p > 0,5` | `dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a` |

- Sabitlenmiş upstream TinyCD model kaynakları: commit `1696827ffb7473c448591aaaa4434d4d4934a1ba` (`artifacts/tinycd/tinycd-1696827ffb7473c448591aaaa4434d4d4934a1ba/models/`).
- Her iki ağırlık dosyası da `artifacts/tinycd/` altında kalıcı olarak birlikte saklanır; uygulama `~/Downloads` dizinine bağımlı değildir.
- Aşama 2.5C kapsamında `epoch_40-485be246.pt` yerel Streamlit demosunun (`apps/streamlit/streamlit_tinycd.py`) ve ortak çıkarım çekirdeğinin (`change_detection/inference/tinycd.py`, kök CLI sarmalayıcısı `tinycd_demo.py`) varsayılan modeli yapıldı. Eski `epoch_40-cae2a604.pt` ağırlığı araştırma ve yeniden üretilebilirlik için korunur; varsayılan `change_detection.inference.tinycd.load_model()` eski ağırlığı reddeder, `change_detection/research/tinycd_direction_audit.py` ise tarihsel doğrulama kaydı için açıkça eski model kimliğini (`LEGACY_CHECKPOINT_NAME` / `LEGACY_CHECKPOINT_SHA256`) kullanır ve arayüzde model seçici bulunmaz.
- Yeni model resmi LEVIR-CD F1 skoru daha yüksek olduğu için değil (`%90,42` ile `%90,47` neredeyse aynıdır), görüntü sırasına karşı tutarlılığı (`%28,55 -> %90,81` ters doğrulama F1) ve farklı değişim senaryolarındaki gözlemler nedeniyle tercih edilmiştir. Bu tercih bağımsız bir yıkım benchmark kanıtı olarak sunulmaz.

## Doğrulanmış LEVIR-CD Karşılaştırması

| Metrik | Önceki TinyCD (`epoch_40-cae2a604.pt`) | Yeni TinyCD (`epoch_40-485be246.pt`) | Kayıt / Kanıt |
|---|---:|---:|---|
| Resmi test F1 (128 çift, 2.048 parça) | %90,47 | %90,42 | `results/tinycd/summary.json`, `results/tinycd/temporal_swap/summary.json` |
| Resmi test IoU / Precision / Recall | %82,60 / %92,28 / %88,73 | %82,51 / %91,86 / %89,03 | `results/tinycd/summary.json`, `results/tinycd/temporal_swap/summary.json` |
| Duyarlılık test F1 (126 çift, `test_9` ve `test_19` hariç) | %90,50 | %90,45 | `results/tinycd/summary.json`, `results/tinycd/temporal_swap/summary.json` |
| Normal doğrulama F1 (64 çift) | %90,39 | %90,87 | `runs/stage25/validation_baseline.json`, Aşama 2.5 doğrulama kaydı |
| Ters doğrulama F1 (64 çift, B -> A) | %28,55 | %90,81 | `runs/stage25/validation_baseline.json`, Aşama 2.5 doğrulama kaydı |

## Yerel Doğrulama Kaydı

- `artifacts/tinycd/epoch_40-485be246.pt` dosyası kaynak ve hedef SHA-256 eşleşmesiyle kopyalandı; `epoch_40-cae2a604.pt` dosyası ve orijinal indirme kopyası korundu.
- `torch.load(..., map_location="cpu", weights_only=True)` ile epoch `40` ve `ChangeClassifier` mimarisine `strict=True` yükleme uyumluluğu tahmin çalıştırmadan doğrulandı.
