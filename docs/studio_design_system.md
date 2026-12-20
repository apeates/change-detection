# Bina Değişimi Web Stüdyosu: Tasarım Sistemi ve API Sözleşmesi

Bu belge, React + TypeScript + Vite ön yüzü ile FastAPI + Uvicorn arka ucundan oluşan yeni yerel web stüdyosunun kilitli görsel sistemini, yerleşim kurallarını, etkileşim durumlarını ve HTTP API sözleşmesini tanımlar. Mevcut Streamlit demosu (`streamlit_tinycd.py`, `./run_tinycd_demo.sh`) yedek uygulama olarak dokunulmadan korunur.

## 1. Tasarım İlkeleri ve Referanslar

- **Ana mekansal yapı:** Esri Calcite Shell ve Shell Panel düzeni (ince üst araç çubuğu, tam ekran orta görüntü sahnesi, daraltılabilir sol sahne paneli ve sağ sonuç denetçisi).
- **Görsel dil:** Apple HIG (macOS) nötr koyu/açık yüzeyler, sade tipografik hiyerarşi ve görüntü rengini bozmayan renksiz gri-grafit zemin.
- **Web etkileşim kuralları:** Vercel `web-design-guidelines` (`tabular-nums`, trackpad için `overscroll-behavior: none`, sürükleme sırasında metin seçim kilidi, klavye karşılıkları, `:focus-visible`, `aria-live="polite"`).
- **Ana tasarım sorusu:** Kullanıcı bir binayı işaret ettiğinde tarih değiştirme (`Önce`/`Sonra`/`Swipe`), katman açma (`Tahmin`/`Hata Analizi`/`Olasılık`) ve opaklık değişiminde o bina ekranda aynı piksel konumunda kalır.

## 2. Renk Sistemi (Varsayılan Koyu + Seçilebilir Açık)

| Rol | CSS Değişkeni | Koyu Tema (Varsayılan) | Açık Tema |
|---|---|---:|---:|
| Kanvas matı | `--bg-canvas` | `#111317` | `#E8EAEE` |
| Panel yüzeyi | `--bg-surface` | `#181B20` | `#F7F8FA` |
| Yükseltilmiş yüzey | `--bg-elevated` | `#21252C` | `#FFFFFF` |
| Kenarlık | `--border-subtle` | `#2C313A` | `#D6DAE2` |
| Güçlü kenarlık | `--border-strong` | `#3B424F` | `#BCC3CE` |
| Birincil metin | `--text-primary` | `#F3F5F8` | `#14171C` |
| İkincil metin | `--text-secondary` | `#A3ACB9` | `#525B69` |
| Pasif metin | `--text-muted` | `#6B7482` | `#7C8594` |
| Etkileşim ve odak | `--accent` | `#2F81F7` | `#0969DA` |
| Vurgu üzerine metin | `--accent-contrast` | `#FFFFFF` | `#FFFFFF` |
| Uyarı | `--status-warn` | `#D97706` | `#B45309` |
| Hata | `--status-err` | `#EF4444` | `#DC2626` |

### Korunan Bilimsel Anlam Renkleri

| Katman / Anlam | Renk (HEX) | Karar / Açıklama |
|---|---|---|
| İkili değişim tahmini | `#38BDF8` | TinyCD `p > 0,5`, Siamese `logit > 0`, Piksel Farkı `eşik 30` |
| Doğru yakalanan (TP) | `#22C55E` | Yalnızca yer gerçeği etiketi olan LEVIR sahneleri |
| Kaçırılan (FN) | `#A855F7` | Yalnızca yer gerçeği etiketi olan LEVIR sahneleri |
| Fazladan işaretlenen (FP) | `#F97316` | Yalnızca yer gerçeği etiketi olan LEVIR sahneleri |
| Olasılık haritası | `inferno` | Sahne altında ayrı yatay renk ölçeği (`0,00`, `0,50 eşik`, `1,00`) |

## 3. Tipografi (Tam Çevrimdışı)

- **Arayüz fontu:** Vite paketine gömülü yerel `@fontsource/inter` `.woff2` (Türkçe `ğüşıöçĞÜŞİÖÇ` tam destekli); yedek `-apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif`.
- **Teknik ve sayısal font:** Yerel `@fontsource/source-code-pro` `.woff2`; yedek `"SF Mono", ui-monospace, monospace`.
- **Sayısal hizalama:** Tüm metrikler, TP/FP/FN sayıları, piksel alanları ve zoom oranlarında `font-variant-numeric: tabular-nums`.

| Kullanım | Boyut | Ağırlık | Satır Yüksekliği |
|---|---:|---:|---:|
| Uygulama başlığı | `15 px` | `600` | `1,3` |
| Panel bölüm başlığı | `12 px` | `600` | `1,3` |
| Düğme ve kontroller | `13 px` | `500` | `1,25` |
| Gövde metni | `13 px` | `400` | `1,45` |
| Lejant ve yardımcı bilgi | `12 px` | `400` | `1,35` |
| Ana sahne F1 değeri | `24 px` | `600` | `1,15` |
| İkincil metrik değerleri | `14 px` | `600` | `1,25` |

## 4. Yerleşim, Ekran Boyutları ve Sunum Modu

- **Temel ızgara:** `8 px` birim, panel iç boşluğu `16 px`, eleman aralığı `8 px` / `12 px`, üçlü kıyasta paneller arası `1 px` ince ayırıcı.
- **Köşe yarıçapı:** Hava fotoğrafı sahnesi `0 px` (piksel kırpılmaz), düğme ve seçiciler `6 px`, yüzer HUD çipleri `8 px`.
- **Sıfır sayfa kaydırması (`100dvh`):** Üst çubuk `52 px` sabit yükseklikte kalır; içerik alanı kalan yüksekliği doldurur.
- **Ekran boyutlarına göre panel varsayılanları:**
  - `width >= 1400 px` (ör. `1440×900`): Sol sahne paneli `264 px` açık, sağ sonuç denetçisi `288 px` açık.
  - `width < 1400 px` (hem `1280×800` hem `1366×768`): Sol sahne paneli `240 px` açık, sağ sonuç denetçisi **varsayılan olarak kapalı** (üst çubuktan tek tıklamayla açılır).
  - `3'lü Yöntem Kıyası` modunda sağ sonuç denetçisi tüm genişliklerde otomatik kapanır ve üç panel ortak kamera ile tam genişliği paylaşır.
- **Sunum modu (`S`):** İki yan paneli tek tuşla gizler. Paneller gizliyken üst çubukta veya yüzer kontrol şeridinde **Değişimi göster** ve **Sunum modundan çık** eylemleri her zaman erişilebilir kalır.
- **Klavye kısayolları:** `S` sunum modu, `Space` `Önce/Sonra` geçişi, `←`/`→` swipe ayırıcı, `+`/`-` yakınlaştırma, `0` görünümü sıfırlama, `F` tam ekran. Odak bir `<input>`, `<select>`, `<textarea>` veya `contenteditable` elemanı üzerindeyken tüm tek tuş kısayolları yok sayılır.

## 5. Etkileşim, Durum ve Bellek Kuralları

- **Manuel tahmin:** Sahne seçilince yalnızca `Önce` ve `Sonra` görüntüleri yüklenir ve önceki tahmin/karşılaştırma verisi temizlenir. Model yalnız kullanıcı **Değişimi göster** düğmesine bastığında çalışır.
- **Yarış durumu (stale request) koruması:** Tahmin sürerken kullanıcı başka sahneye geçerse eski HTTP isteği `AbortController` ile iptal edilir ve gecikmiş yanıt istek kimliği kontrolüyle yok sayılır.
- **Tekrarlı çıkarımı önleme ve sınırlı önbellek:** Aynı sahne için eşzamanlı yinelenen çıkarımlar tek isteğe birleştirilir. Sunucu tarafı sahne çıkarım önbelleği sınırlı LRU yapısında (en fazla `6` sahne) tutulur; böylece MacBook Air M2 8 GB üzerinde bellek sınırsız büyümez.
- **Kamera sabitliği:** Aynı sahnede tahmin geldiğinde veya katman/opaklık değiştiğinde `{ scale, tx, ty }` kamera durumu korunur. Doğrulama yalnızca `getBoundingClientRect()` ile değil, zoom ve pan sonrası bir görüntü piksel koordinatının `(ix, iy)` tüm geçişlerde aynı ekran koordinatına `(sx, sy)` düşmesiyle yapılır.
- **Değişimsiz ve etiketsiz sahne kuralları:**
  - Etiketsiz dış sahnelerde F1, IoU, Precision, Recall ve yanlış alarm oranı üretilmez; tahmin alanı ve `En az 16 piksellik değişim bölgeleri` gösterilir (asla "bina sayısı" denmez).
  - Gözlemlenen sahne senaryosu (`Yeni yapılaşma`, `Doğrulanmış yıkım`, `İkinci tarihte görünmeyen yapılar`, `Sabit binalar, mevsim ve gölge farkı`) modelin ikili değişim maskesinden (`p > 0,5`) açıkça ayrı gösterilir.
  - Değişimsiz etiketli sahnelerde (ör. `test_108`) yanlış alarm piksel sayısı sabit metin olarak değil, her yöntemin gerçek tahmin maskesinden hesaplanır.

## 6. Performans ve Doğrulama Hedefleri `[Hedef]`

Aşağıdaki değerler ölçülmüş sonuç değil, Aşama 7'de gerçek tarayıcı ve yerel süreç ölçümleriyle sınanacak hedeflerdir:

- Katman, tarih ve opaklık geçişinde görüntü konum ve koordinat sapması: `0 px`.
- `1440×900`, `1280×800` ve `1366×768` boyutlarında sayfa kaydırması: `scrollHeight === innerHeight`, metrik taşması: `0`.
- Swipe, opaklık ve üçlü senkron zoom/pan kare hızı hedefi: `60 FPS` (medyan kare süresi `<= 16,7 ms`).
- İlk kurulum sonrası tarayıcı ağ günlüğünde harici istek: `0`.
- Toplam yerel bellek (Python + Uvicorn + tarayıcı) hedefi: `<= 1,5 GB`.

## 7. HTTP API Sözleşmesi (`studio/api/`)

Tüm uçlar mevcut `tinycd_demo.py`, `tinycd_demo_images.py`, `baseline_diff.py`, `levir_data.py` ve `custom_scenes.json` varlıklarını yeniden kullanır. Sabit karar eşikleri (`TinyCD p > 0,5`, `Siamese logit > 0`, `Piksel Farkı 30`) ve SHA-256 checkpoint doğrulamaları korunur.

| Yöntem ve Yol | Açıklama |
|---|---|
| `GET /api/health` | Kurulum, model durumu, mevcut bölümler ve çevrimdışı hazır olma bilgisi |
| `GET /api/scenes` | `val`, `test` (varsa) ve `custom` sahne listesi, senaryo etiketleri, NAIP meta verisi ve resmi 128 çiftlik LEVIR test tablosu |
| `GET /api/scenes/random?split=val&exclude=<id>` | Açık sahneyi hariç tutarak `val` havuzundan eşit olasılıklı rastgele sahne (`val` dışında `400`) |
| `GET /api/scenes/{split}/{scene_id}/image/{before\|after}` | Ham RGB PNG (gömülü lejant yok, özgün çözünürlük) |
| `POST /api/scenes/{split}/{scene_id}/predict` | Manuel TinyCD çıkarımı; sahne metrikleri (etiketliyse TP/FP/FN/F1/IoU/P/R, etiketsizse yalnız tahmin alanı ve `>=16 px` bölge) + saf katman URL'leri |
| `POST /api/scenes/{split}/{scene_id}/compare` | Tembel üçlü kıyas (`Piksel Farkı`, SHA-256 doğrulamalı `Siamese U-Net`, `TinyCD`); eksik/bozuk Siamese ağırlığında 2 yöntemle geriye düşme + kısa Türkçe uyarı + ayrı teknik detay |
| `GET /api/scenes/{split}/{scene_id}/layer/{kind}` | Sahneyle birebir aynı piksel boyutunda şeffaf RGBA PNG katman (`tinycd_mask`, `tinycd_error`, `tinycd_prob`, `siamese_mask`, `siamese_error`, `diff_mask`, `diff_error`) |
| `GET /api/scenes/{split}/{scene_id}/export/{kind}` | Yalnızca indirme istendiğinde üretilen PNG (`mask`, etiketlide `comparison`, etiketsizde `overlay`) |
