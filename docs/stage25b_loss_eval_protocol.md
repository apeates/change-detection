# Aşama 2.5B: Bağımsız Bina Kaybı Değerlendirme Veri Seti Protokolü

Bu belge, yüksek çözünürlüklü hava fotoğraflarında bina kaybı başarımını bağımsız biçimde ölçmek için hazırlanan değerlendirme veri setinin önceden kilitlenen seçim, dışlama, hizalama ve etiketleme kurallarını tanımlar. Bu aşamada hiçbir model çalıştırılmaz, tahmin maskesi üretilmez ve eşik ayarlanmaz.

## 1. Kapsam ve Hedef Dağılım

- **Hedef sahne sayısı:** 8-10 bağımsız görüntü çifti (kabul edilebilir minimum 5 kaliteli çift), toplam yaklaşık 30-50 veya daha fazla kaybolan yapı.
- **Coğrafi çeşitlilik:** En az 3 farklı şehir veya bağımsız coğrafi bölge; tek bir büyük kentsel dönüşüm sahnesi veri setine hakim olmamalıdır.
- **Önerilen senaryo dağılımı (esnek, kalite öncelikli):**
  - 4 küçük ölçekli bina kaybı (yerleşik mahallede 2-5 konutun kaybolması, çevrenin büyük ölçüde korunması)
  - 2-3 orta ölçekli bina kaybı (6-14 yapının kaldırılması, çevrede yeterli sabit yapı bulunması)
  - 1-2 büyük ölçekli bina kaybı (kentsel dönüşüm veya toplu konut yenileme, çevrede sabit referans bloklarıyla birlikte)
  - 1-2 karma değişim (aynı karede hem kaybolan hem yeni ortaya çıkan binalar)
- **Görüntü özellikleri:** Tercihen USDA NAIP `0,6 m/piksel` RGB ortofotolar (Microsoft Planetary Computer STAC / COG pencere okuması), `720x720` veya `1024x1024` kayıpsız RGB PNG, benzer mevsim ve aydınlatma koşulları, en az bulut ve yoğun gölge.

## 2. Kesin Dışlama ve Bilimsel Bağımsızlık Kuralları

1. **Model körlüğü:** Eski TinyCD, yeni TinyCD, Siamese U-Net ve Piksel Farkı dahil hiçbir yöntem seçim, kırpma veya etiketleme aşamasında çalıştırılmaz; tahmin maskeleri açılmaz.
2. **LEVIR-CD bağımsızlığı:** LEVIR-CD görüntüleri Teksas eyaletindeki 20 bölgeden gelir. Tüm Teksas eyaleti dışlanarak LEVIR-CD train/validation/test sahneleriyle sıfır coğrafi örtüşme metadata düzeyinde garanti edilir; LEVIR-CD test görüntüleri açılmaz.
3. **Mevcut 7 dış sahne ve önceki adayların dışlanması:**
   - Mevcut 7 dış sahne kullanılmaz: `irvine_great_park_construction`, `commerce_city_reunion_construction`, `meridian_subdivision_construction`, `south_jordan_daybreak_construction`, `sacramento_twin_rivers_demolition`, `south_jordan_founders_park_seasonal`, `fargo_river_drive_missing_structures`.
   - Önceki araştırmalarda incelenen konumlar kullanılmaz: Minot ND, Des Moines Fourmile Creek IA, Fargo Oak Grove ND, Midland MI, Baltimore Labyrinth Rd MD, Nashville Sevenmile/Mill Creek TN, Plum PA, Mesa Fiesta Mall AZ, Sacramento Land Park CA, Ann Arbor Burns Park MI.
4. **Hedef dışı olaylar:** Yangın, sel/kasırga enkazı, yalnız orman/tarım/arazi örtüsü değişimi, geçici araçlar, ekran görüntüsü ve sentetik/düzenlenmiş görüntüler kabul edilmez.
5. **Coğrafi gruplama:** Aynı bölgenin farklı kırpımları bağımsız sahne gibi sayılmaz; birbirine yakın sahneler aynı `group` altında kaydedilir.
6. **Doğrulama dili:** Yıkım izni tek başına yıkımın gerçekleştiğini kanıtlamaz. Bağımsız tamamlama kanıtı yoksa kesin yıkım yerine gözleme dayalı `"İkinci tarihte görünmeyen yapılar"` ifadesi kullanılır.

## 3. Hizalama ve Görüntü Hazırlama Kuralları

- İki tarih `prepare_custom_scenes.py` üzerinden `rasterio.vrt.WarpedVRT` (bilinear yeniden örnekleme) ile aynı UTM CRS, `0,6 m/piksel` çözünürlük ve 3,0 m katı piksel ızgarasına getirilir.
- Hizalama, değişmeyen yollar, kaldırım kenarları ve çatı sırtlarında hem 40 px dama tahtası görsel incelemesiyle hem Hanning pencereli FFT gradyan faz korelasyonuyla ölçülür.
- **Hedef:** `< 1,0 px` hizalama sapması. **Üst sınır:** `1,2 px` üzeri veya belirgin yerel kayma içeren adaylar düzeltilmeden kabul edilmez.

## 4. Piksel Seviyesinde Etiketleme Kuralları (Aşama 2.5B-2)

`tinycd_loss_masks.py` ile birebir uyumlu tek kanallı, kayıpsız, 8-bit PNG (`runs/stage25/labels/<scene_id>/label.png`) formatı kullanılır:

| Değer | Anlam |
|---:|---|
| `0` | Değişmeyen veya hedef dışı alan (sabit binalar, yollar, bahçeler, araçlar, gölgeler, boş arsalar) |
| `1` | İlk tarihte (`t1.png`) bulunan, ikinci tarihte (`t2.png`) kaybolan binanın `t1` görünür çatı sınırı |
| `2` | İkinci tarihte (`t2.png`) ortaya çıkan yeni binanın `t2` görünür çatı sınırı |
| `255` | Güvenilir biçimde değerlendirilemeyen alan (ağaç örtüsü, yoğun gölge, hizalama belirsizliği, belirsiz yapı değişimi) |

### Özel Durum Kuralları (Önceden Kilitlenen)

- **Aynı taban alanında yeniden yapım (T1'de bina var, T2'de belirgin biçimde farklı yeni bina yapılmış):** Çatılar doğrudan üst üste binip tek bir ikili kayıp/ekleme piksel koduna (`1` veya `2`) kesin ayrılamıyorsa, örtüşen belirsiz çekirdek veya tüm yeniden yapım alanı `255` (değerlendirme dışı) olarak işaretlenir; yalnız temiz ayrışan eski/yeni bölümler ilgili sınıfla etiketlenir. Seçim aşamasında tercihen eski ve yeni binaların ayrı parsellerde olduğu sahneler seçilir.
- **Kısmi yıkım veya çatı eki:** Yalnızca bir tarihte net biçimde yok olan kanat `1`, yeni eklenen kanat `2`, sınırın belirsiz kaldığı birleşim kuşağı `255` olarak işaretlenir; sabit kalan ana gövde `0` kalır.
- **Dikdörtgen sınırlayıcı kutular yasaktır:** Her bina çatı çokgeniyle çizilir ve düzenlenebilir GeoJSON poligon dosyası (`polygons.geojson`) sahne klasöründe ayrıca saklanır.
- **İnsan incelemesi kuralı:** Ajanların ürettiği maskeler kesin referans sayılmaz; insan incelemesi onaylanana kadar `metadata.json` içinde `"reviewed": false` kalır ve `freeze.json` oluşturulmaz.
- **Sahne özel kararları (onaylı):**
  - `kansas_city_north_blue_ridge_demolition`: Güvenilir biçimde değerlendirilemeyen ağaç gölgesi altındaki yapılar veya bölümleri `255`.
  - `denver_sun_valley_mixed`: Kuzeydoğudaki açıkça çatısız erken temel ve vinç alanı `0`.
  - `phoenix_edison_eastlake_mixed`: Parktaki geçici etkinlik çadırları `0`.
  - `255` sınıfı yalnızca gerçek belirsizlik durumlarında kullanılır; zor ancak değerlendirilebilir binalar dışlanmaz.

## 5. Değerlendirme ve Raporlama Kuralları (İleriki Ölçüm Aşaması)

`norfolk_tidewater_gardens_large_loss` dahil 9 sahnenin tamamı korunur. Değerlendirme aşamasında tek bir büyük kentsel dönüşüm sahnesinin genel tabloyu örtmesini önlemek için aşağıdaki metriklerin tamamı birlikte raporlanır:

- **Global piksel F1 ve IoU** (`0` ve `1|2` değişim sınıfı, `255` hariç).
- **Sahne bazlı makro ortalama** (tüm sahnelerin eşit ağırlıklı ortalaması).
- **Senaryo kategorisi bazlı makro ortalama** (`small_loss`, `medium_loss`, `large_loss`, `mixed_change` ayrı ayrı).
- **Norfolk hariç duyarlılık analizi** (8 sahne üzerinden karşılaştırmalı özet).
- **Kaybolan bina pikselleri (`label == 1`) için ayrı recall.**
- **Yeni bina pikselleri (`label == 2`) için ayrı recall.**
- **Her sahnenin toplam pozitif piksel sayısına katkısı** (yüzde ve piksel olarak).
- **İstatistiksel değerlendirme birimi:** Coğrafi sahnedir; aynı sahnedeki binalar birbirinden bağımsız deneyler gibi değerlendirilmez.
- **Tanımsız metrik kuralı:** Paydası sıfır olan metrikler (ör. yeni binası olmayan sahnede yeni bina recall'ı) sıfıra dönüştürülmez, `null` / tanımsız bırakılır.
