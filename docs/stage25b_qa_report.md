# Aşama 2.5B-2: Yerel Hizalama, Piksel Etiketleme ve Bağımsız QA Raporu

Bu belge, bağımsız bina kaybı değerlendirme veri setinin 9 onaylı sahnesi için Aşama 2.5B-2 kapsamında yürütülen yerel hizalama denetimini, piksel seviyesinde çatı poligonu etiketlemesini ve bağımsız QA denetim sonuçlarını kaydeder.

Bu aşamada hiçbir değişim tespit modeli (eski TinyCD, yeni TinyCD, Siamese U-Net, Piksel Farkı) çalıştırılmadı, hiçbir tahmin maskesi açılmadı ve `freeze.json` oluşturulmadı. Tüm etiketler ajan üretimi + bağımsız ajan QA denetiminden geçmiştir; insan incelemesi tamamlanana kadar bütün sahnelerde `reviewed=false` korunur.

## 1. Ek Yerel Hizalama Denetimi (Cincinnati, Atlanta, Richmond)

Etiketlemeye geçmeden önce `cincinnati_walnut_hills_lincoln_loss`, `atlanta_forest_cove_med_loss` ve `richmond_creighton_court_large_loss` sahnelerinde değişmeyen yol kesişimleri, kaldırım köşeleri ve düz zemin noktaları üzerinden yerel yer kontrol noktası (GCP) denetimi yapıldı:

| Sahne | Global FFT (önce) | Yerel GCP bulgusu | Uygulanan işlem | Global FFT (sonra) |
|---|---:|---|---|---:|
| `cincinnati_walnut_hills_lincoln_loss` | `1,194 px` | Düz zemin noktalarında `0,97-1,44 px` tutarlı güneydoğu kayması; batı kenardaki iki yüksek binada `~2,6 px` DEM paralaks eğimi ayrı ölçüldü | Orijinal `t2.png` (`a1ca849d...`) `runs/stage25/alignment_audit/originals/` altına yedeklendi; deterministik alt-piksel öteleme (`dx=+0,50`, `dy=+0,90`) uygulandı; yer GCP'leri `0,04-0,45 px` aralığına indi | `0,036 px` |
| `atlanta_forest_cove_med_loss` | `0,823 px` | 12 yer GCP medyanı `0,380 px`; temiz 2B yol kesişimleri `0,35-0,79 px`. Yüksek tek-yama NCC değerleri çapraz otoyol 1B kayması ve ağaç gölgesi olarak 3x dama tahtasında doğrulandı | Ek dönüşüm gerekmedi (geçti) | `0,823 px` |
| `richmond_creighton_court_large_loss` | `0,948 px` | Temiz 2B yol kesişimleri `0,68-1,03 px`. Yüksek tek-yama NCC değerleri otoyol şeridi, düz çimen ve çatı gölgesi kayması olarak 3x dama tahtasında doğrulandı | Ek dönüşüm gerekmedi (geçti) | `0,948 px` |

## 2. Etiketleme Özeti (9 Bağımsız Sahne)

Tüm maskeler `stage25b_labeling.py` ile düzenlenebilir RFC 7946 GeoJSON çatı poligonlarından (`runs/stage25/labels/<scene_id>/polygons.geojson`) kayıpsız 8-bit gri tonlama PNG (`label.png`, değerler `{0, 1, 2, 255}`) olarak üretildi ve `tinycd_loss_masks.read_mask` ile doğrulandı.

| Sahne | Kategori | Hizalama | Kaybolan (1) | Yeni (2) | Belirsiz (255) | Kaybolan px | Yeni px | Belirsiz % | Pozitif piksel payı | Durum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `chicago_roseland_lasalle_loss` | `small_loss` | `0,695 px` | 5 | 0 | 1 | 1.244 | 0 | `%0,06` | `%0,67` | `reviewed=false` |
| `kansas_city_north_blue_ridge_demolition` | `small_loss` | `0,538 px` | 4 | 1 | 6 | 1.442 | 158 | `%0,43` | `%0,86` | `reviewed=false` |
| `cincinnati_walnut_hills_lincoln_loss` | `small_loss` | `0,036 px` | 7 | 0 | 2 | 2.516 | 0 | `%0,11` | `%1,35` | `reviewed=false` |
| `louisville_beecher_terrace_med_loss` | `medium_loss` | `0,806 px` | 12 | 0 | 0 | 14.570 | 0 | `%0,00` | `%7,79` | `reviewed=false` |
| `atlanta_forest_cove_med_loss` | `medium_loss` | `0,823 px` | 10 | 0 | 1 | 16.539 | 0 | `%0,02` | `%8,85` | `reviewed=false` |
| `richmond_creighton_court_large_loss` | `large_loss` | `0,948 px` | 32 | 1 | 0 | 24.471 | 158 | `%0,00` | `%13,17` | `reviewed=false` |
| `norfolk_tidewater_gardens_large_loss` | `large_loss` | `0,876 px` | 59 | 0 | 2 | 50.854 | 0 | `%0,52` | `%27,20` | `reviewed=false` |
| `phoenix_edison_eastlake_mixed` | `mixed_change` | `0,445 px` | 26 | 10 | 3 | 35.847 | 15.416 | `%0,19` | `%27,42` | `reviewed=false` |
| `denver_sun_valley_mixed` | `mixed_change` | `1,037 px` | 8 | 4 | 0 | 8.814 | 14.910 | `%0,00` | `%12,69` | `reviewed=false` |
| **Toplam** | **9 sahne** | **<= 1,037 px** | **163** | **16** | **15** | **156.297** | **30.642** | **maks. %0,52** | **%100,00** | **Tümü `false`** |

Onaylı sahne kurallarının uygulanması:
- `kansas_city_north_blue_ridge_demolition`: Ağaç gölgesi ve örtüsü altındaki yapılar (`U01`-`U06`) `255`, yeni yüzme havuzu ve bahçe dağınıklığı `0` olarak işlendi.
- `denver_sun_valley_mixed`: Kuzeydoğudaki çatısız temel ve vinç alanı `0` olarak bırakıldı.
- `phoenix_edison_eastlake_mixed`: Parktaki 4 geçici etkinlik çadırı `0` olarak bırakıldı; kuzeydoğuda eski yapıyla örtüşen yeniden yapım parseli (`U03`) protokol gereği `255` (iç avlu hariç) olarak işaretlendi.

## 3. Bağımsız QA Denetimi ve Anlaşmazlık Özeti

Etiketleme ajanlarından (`labeler-small`, `labeler-medlarge`, `labeler-largemixed`) tamamen ayrı 3 bağımsız QA ajanı (`qa-small`, `qa-medlarge`, `qa-largemixed`) her sahneyi ham T1/T2 4 kadranı ve 6 inceleme görseli üzerinden 7 kriterle denetledi. Tüm 30 kayıt `runs/stage25/review/qa_disagreements.json` içinde saklandı.

### Düzeltilen QA Bulguları (16 poligon güncellemesi, 6x görsel doğrulama ile)

- `chicago_roseland_lasalle_loss`: Gözden kaçan arka sokak garajı `L05` (sınıf `1`) olarak eklendi.
- `kansas_city_north_blue_ridge_demolition`: Güneydoğuda yeni yapı `N01` (sınıf `2`), kuzeybatıda T2'de ağaç gölgesi altında kalan ev `U05` (`255`) ve kuzeydoğudaki belirsiz çatı eklentisi `U06` (`255`) eklendi.
- `richmond_creighton_court_large_loss`: `L10`, `L23`, `L24`, `L26` (2,5-3 px) ile `L28`, `L32` (1,5 px) üzerindeki kuzeybatı gölge taşmaları temizlendi.
- `norfolk_tidewater_gardens_large_loss`: `L15` (güneybatı çatı kenarı genişletildi), `L16` (çatı açısı gerçek çatı sırtına oturtuldu) ve `L03` (1,5 px güneydoğuya alındı) düzeltildi.
- `phoenix_edison_eastlake_mixed`: Batı kenarda kesilen kaybolan ev `L26` (sınıf `1`) ve kuzeydoğu yeniden yapım parseli `U03` (`255`) eklendi.
- `denver_sun_valley_mixed`: Kuzeydoğudaki yeni müstakil garaj `N04` (sınıf `2`, `[579..591, 134..152]`) eklendi.

### İnsan İncelemesine Bırakılan Karar Notları

1. `chicago_roseland_lasalle_loss`: `U01` (`10228 S La Salle St`, `255` vs `1`) ve gölge/ağaç altındaki iki arka garaj (`[189..203, 462..474]`, `[193..216, 136..151]`, `0` vs `255`).
2. `louisville_beecher_terrace_med_loss`: `L04` doğu kenarı ve `L10` batı kenarının kısmen ağaç altında kalan bölümleri (`1` vs `255`).
3. `richmond_creighton_court_large_loss`: `N01` küçük yeni yapı (`2` kalıcı kulübe/ofis vs `0`/`255` geçici şantiye konteyneri).
4. `phoenix_edison_eastlake_mixed`: `U01` kapalı yürüyüş yolu uzantısı (`255` vs `0`).

## 4. Çevrimdışı İnsan İnceleme Galerisi

Tüm sahnelerin 6 numaralı inceleme görseli (`01_t1_rgb.png` - `06_zoom_crops.png`) ve QA anlaşmazlık tablosu çevrimdışı tek sayfada birleştirildi:

- `runs/stage25/review/gallery.html`
- `runs/stage25/review/qa_disagreements.json`
