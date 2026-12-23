# Studio Yerel FastAPI Kullanım Kılavuzu

Bu belge, MacBook üzerinde tek süreçle yerel olarak çalışan FastAPI arka ucunun (`studio/backend/`) kurulumunu, başlatma komutunu, uç noktalarını ve React ön yüzünün ihtiyaç duyduğu sözleşmeyi özetler. Mevcut Streamlit demosu (`./run_tinycd_demo.sh`) çalışan yedek olarak korunur.

## 1. Kurulum ve Çalıştırma

İzole API bağımlılıkları `requirements-studio.txt` içinde sabitlenmiştir (`fastapi`, `uvicorn`, `httpx`, `python-multipart`):

```sh
.venv/bin/python -m pip install --target artifacts/studio/deps -r requirements-studio.txt
```

İlk kurulum ve yerel ağırlık/örnek hazırlığı tamamlandıktan sonra sunucu çevrimdışı olarak tek komutla başlatılır:

```sh
./run_studio_api.sh
```

- Varsayılan adres: `http://127.0.0.1:8000` (yalnızca `127.0.0.1`, tek worker).
- Farklı yerel port için: `STUDIO_API_PORT=8001 ./run_studio_api.sh` (port kullanımdaysa betik açık hata ile çıkar).
- Etkileşimli OpenAPI şeması sunucu çalışırken `http://127.0.0.1:8000/openapi.json` ve `http://127.0.0.1:8000/docs` adreslerindedir.
- Geliştirme CORS izinleri yalnızca yerel Studio geliştirme adresleriyle (`http://127.0.0.1:5173`, `http://localhost:5173`, `http://127.0.0.1:4173`, `http://localhost:4173`) sınırlıdır.

## 2. Uç Noktalar

| Yöntem ve yol | Açıklama |
|---|---|
| `GET /api/health` | Model ve kaynak dosyalarının hazır olma durumu (çıkarım yapmaz; model eksikse `503`). |
| `GET /api/scenes?group=featured` | Varsayılan `featured` grubu 5 seçili dış örneği sıralı döndürür (`external_all` tüm 16 dış örnek; `levir_train`, `levir_val` ve `levir_test` izinli LEVIR-CD bölümleri). Varsayılan katalog, sağlık, eğitim, doğrulama ve benchmark uçları `test` dizinini taramaz. |
| `GET /api/scenes/{id}/images/{date}?max_size=112` | İzinli sahnenin `t1` veya `t2` ham RGB PNG görüntüsü. İsteğe bağlı `max_size` (`48-256` px) liste önizlemeleri için oran koruyarak küçültülmüş PNG döndürür. |
| `GET /api/benchmark` | Resmi 128 çiftlik LEVIR-CD test özeti: aktif ve tarihsel TinyCD değerleri `results/tinycd/` arşivinden dinamik okunur, Piksel Farkı ve Siamese U-Net tarihsel değerleri kodda sabittir (test görüntüleri okunmaz; arşiv eksik veya bozuksa `503 benchmark_archive_unavailable`). Kaynak ayrımı için [docs/architecture.md](architecture.md#skor-kaynakları-ve-doğrulama-sınırı) tablosuna bak. |
| `POST /api/predict` | `{"scene_id": "...", "direction": "forward" \| "reverse"}` ile elle başlatılan TinyCD tahmini (`p > 0,5`; `direction` eksikken `forward` = `T1 -> T2`, `reverse` = `T2 -> T1`). |
| `POST /api/predict/upload` | İki `multipart/form-data` görüntüsü (`t1`, `t2`, isteğe bağlı `title`) ile etiketsiz tahmin akışı. |
| `GET /api/results/{id}/layers/{layer}?alpha=0.55&format=blended` | Mevcut sonuçtan PNG katman (`prediction`, `probability`, varsa `reference`, `error`, kıyas sonrası `pixel_diff_*` ve `siamese_*`). Varsayılan `format=blended` ikinci girdiyle birleşik RGB, `format=rgba` kaynak `W x H` boyutunda lejant içermeyen ham şeffaf RGBA, `format=report` ise sabit rapor opaklıklı ve alt lejantlı indirilebilir tam çözünürlüklü PNG (`prediction`, `error`, `probability`) döndürür. |
| `POST /api/results/{id}/compare` | Mevcut TinyCD tahminini yeniden çalıştırmadan seçili görüntü sırasıyla Piksel Farkı (`eşik 30`) ve tembel yüklenen Siamese U-Net (`logit > 0`) ile üçlü kıyas. Benchmark arşivi eksik veya bozuksa dahi `HTTP 200` ile yöntemler, katmanlar, sahne skorları, yön ve sayısal değer içermeyen bilgilendirme notu (`official_benchmark_note_tr`) döner. |
| `GET /api/results/{id}/comparison.png` | Tek indirilebilir çok panelli karşılaştırma PNG'si (seçilen sıradaki iki kaynak, TinyCD tahmini ve uygun referans varsa Hata Analizi). |

### Ana Seçki (5 Dış Sahne)

`GET /api/scenes` varsayılan olarak 16 sahnelik katalogdan kopya oluşturmadan şu 5 sahneyi sırayla sunar:

1. `irvine_great_park_construction` (Yeni yapılaşma, referans yok)
2. `atlanta_forest_cove_med_loss` (Bina kaybı, proje içi manuel referans, `reviewed=false`)
3. `denver_sun_valley_mixed` (Yapım ve kayıp birlikte, proje içi manuel referans, `reviewed=false`)
4. `richmond_creighton_court_large_loss` (Kentsel dönüşüm, proje içi manuel referans, `reviewed=false`)
5. `norfolk_tidewater_gardens_large_loss` (Yoğun yapı kaybı, proje içi manuel referans, `reviewed=false`)

## 3. Örnek İstek ve Yanıt Yapısı

Hazır sahne tahmini:

```sh
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"scene_id": "irvine_great_park_construction"}'
```

Örnek yanıt alanları (kısaltılmış):

```json
{
  "result_id": "<rastgele-sonuc-kimligi>",
  "source_kind": "preset",
  "scene_id": "irvine_great_park_construction",
  "image": { "width": 720, "height": 720, "tile_size": 256, "tiles": 9 },
  "model": { "name": "TinyCD", "role": "default_temporal_swap", "epoch": 40, "threshold": 0.5, "decision": "p > 0.5", "direction": "T1 -> T2" },
  "elapsed_seconds": 0.9,
  "summary": { "changed_pixels": 145802, "total_pixels": 518400, "changed_ratio": 0.2813, "regions_min_pixels": 16, "region_count": 89, "filtered_region_pixels": 145714 },
  "reference": { "status": "none", "available": false, "coverage": "none", "reviewed": false, "is_official_benchmark": false, "scoring_state": null, "counts": null, "metrics": null },
  "available_views": ["prediction", "probability", "compare"],
  "layers": {
    "prediction": "/api/results/<id>/layers/prediction",
    "probability": "/api/results/<id>/layers/probability"
  },
  "compare_url": "/api/results/<id>/compare",
  "comparison_download_url": "/api/results/<id>/comparison.png"
}
```

## 4. Kurallar, Hata Kodları ve Bellek Yönetimi

- **Skor birimleri ve tanımsız oranlar:** Tüm oranlar JSON içinde `0` ile `1` arasındadır (`F1`, `IoU`, `Precision`, `Recall`, `changed_ratio`). Paydası sıfır olan oranlar `null` döner (`NaN`, `Infinity` veya sahte sıfır üretilmez). Piksel sayımları tam sayıdır; bağlı bölge sayısı "bina adedi" olarak sunulmaz.
- **Referans doğrulama:** Paketli dış sahnelerin beklenen SHA-256 özeti Git'te izlenen `data/annotations/naip/<id>/annotation.json` dosyasından okunur. Bozuk referans, eksik paket veya yerel metadata çelişkisinde tahmin çalışmaya devam eder; referans, hata katmanı ve doğruluk skorları kapatılır (`reference.available=false` ve açıklayıcı `reference.status`).
- **Yükleme kuralları:** Yalnızca gerçek 3 kanallı RGB (veya tamamen opak RGBA) PNG/JPEG çiftleri, her kenarı `64-2048 px`, birebir eş boyutlu ve tek dosya en fazla `16 MB` (toplam `32 MB`) kabul edilir. Yüklenen görüntüler diske kalıcı kaydedilmez, tarih uydurulmaz ve animasyonlu/bozuk/uyumsuz dosyalar model çalışmadan `400` veya `413` ile reddedilir.
- **Sonuç saklama süresi ve bellek sınırı:** Tek süreçte bellek içi LRU + TTL deposu en fazla `2` güncel sonucu en fazla `900` saniye (`15` dakika) tutar. Çıkarılan veya süresi dolan sonuç kimlikleri `410 Gone`, bilinmeyen kimlikler `404 Not Found` döner; eski kimlik başka sahneye yönlendirilmez.
- **Hata kodları:** Tüm hatalar `{"error": {"code": "...", "message_tr": "..."}}` biçiminde döner ve yerel dosya yolu veya Python izi içermez (`400` geçersiz istek/görüntü, `404` bulunamadı, `409` eksik sahne görüntüsü, `410` temizlenen sonuç, `413` boyut aşımı, `503` model hazır değil).
- **Görüntü sırası ve rapor indirme:** `POST /api/predict` gövdesinde `direction="reverse"` gönderildiğinde çıkarım gerçekten `(T2, T1)` sırasıyla çalışır, `input_order="T2 -> T1"` döner ve kronolojik yapım/yıkım sınıfları (`reference` katmanı, `lost_recall`, `new_recall`) gizlenerek yalnızca ikili değişim ve `255` hariç kuralları korunur. Dört rapor indirme bağlantısı (`downloads`: `comparison`, `prediction`, `error`, `probability`) yalnızca mevcut `StoredResult` üzerinden üretilir, sabit rapor opaklığı (`0,55` tahmin/hata, `0,75` olasılık) kullanır, sahne ve yön içeren güvenli dosya adıyla (`<sahne>_<t1-t2|t2-t1>_<tur>.png`) döner ve çıkarımı tekrarlatmaz.
- **Katman renk anlamları ve RGBA biçimi:** Mavi (`#38BDF8`) tahmin, yeşil (`#22C55E`) doğru yakalanan (TP), mor (`#A855F7`) kaçırılan (FN), turuncu (`#F97316`) fazladan işaretlenen (FP, yalnız tam kapsamda), sarı (`#F59E0B`) değerlendirme dışı (`255`). Varsayılan `format=blended` akışında `alpha` `[0.20, 0.90]` aralığındadır. İsteğe bağlı `format=rgba` akışı tüm katmanları kaynak `W x H` boyutunda, arka plansız ve gömülü lejant olmadan ham RGBA döndürür; tarayıcıda `0-100%` opaklık uygulandığında aynı etkin opaklıkta eski `blended` çıktısıyla kanal başına en fazla `1` birim 8-bit yuvarlama farkıyla örtüşür. Katman, kıyas ve indirme istekleri TinyCD çıkarımını tekrarlatmaz; `blended`, `rgba` ve `report` önbellek anahtarları ayrıdır.
