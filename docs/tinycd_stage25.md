# TinyCD görüntü sırası deneyi

Amaç, tarihler yer değiştirince oluşan kaybı azaltmak ve gerçek bina kaybını ayrı bir örneklemde incelemek. Aşama 3 ve resmî test değerlendirmesi bu çalışmanın dışında.

## Pilot

1. `notebooks/train_tinycd_stage25_colab.ipynb` dosyasını Colab'a yükle. Eğitim kaynakları gömülüdür. İlk çalıştırmada model kaynakları, ImageNet ağırlığı, konum bilgileri, gerekli paketler ve auto seçiliyse train/val arşivleri için internet gerekir.
2. Varsayılan review kipinde iki hücreyi çalıştır. Bu kontrol yalnız gömülü kaynakları doğrular. T4 seç. MODE değerini pilot, RUN_ID değerini benzersiz bir ad yap. Aynı defteri ve aynı kimliği koru.
3. Eğitimde her örnekte renk ve geometri dönüşümlerinden sonra bağımsız %50 olasılıkla A ve B yer değiştirir. İkili etiket aynı kalır. Her epoch 7.120 parça, batch 8, AdamW, BCE, ImageNet başlangıcı ve 40 epoch kosinüs takvimi kullanılır. Değişim azınlık sınıfı olduğu için seçim ölçütü global değişim F1'idir.
4. Drive altında `change-detection-runs/stage25/<RUN_ID>/tinycd-training` klasöründen pilot_summary.json, pilot_curves.png, checkpoints.json ve resume_probe.json dosyalarını incele. Pilotun ilk üç kontrol adımı atılır. Dokuzuncu epoch sonrası yeni süreç, onuncu epoch'un ilk üç batch'ini doğrular. Kesintide aynı kipte yeniden çalıştır. Devam onayından sonra continue ile epoch 11–40'a geç.
5. Eğitim kodu değişirse yeni deney için `python build_temporal_notebook.py` ile defteri yeniden üret. Eski deneyde önceki defter kopyasını koru. OpenCV gereken yerel testlerde requirements-tinycd.txt ve PyTorch gerekir.

## Karar

`python tinycd_direction_audit.py` eski epoch 40 ağırlığıyla yalnız 64 doğrulama çiftini ölçer. Karşılaştırma kaydı runs/stage25/validation_baseline.json altında tutulur. Eski kod sürümü f77e1ff7cafe53ab4b4dbecb182314784c036588. Doğrulama görüntüleri ve ağırlık için SHA-256 değerleri raporda bulunur.

Aynı epoch için normal F1 en az 4998778 / 5530056 - 0,01, ters F1 en az 0,88 ve mutlak fark en fazla 0,02 olmalı. Önce koşulları sağlayanlar, sonra iki yöndeki düşük F1, normal F1 ve erken epoch tercih edilir. Eşik her yönde p > 0,5. Final özetinde demo_method alanı seçimi bildirir. Hiçbiri geçmezse yeni aday yalnız araştırma içindir. Demoda tüm sahnelerde eski modelin iki maskesi VEYA ile birleştirilir. Bu yöntem sıra bağımsızdır, yanlış pozitifleri artırabilir. Eski %90,47 resmî test F1'i çift yönlü tahmine veya yeni modele aktarılmaz.

## Bina kaybı için bağımsız etiketleme

- Hedef, farklı yerleşimlerden daha önce görülmemiş 5–10 çift ve yaklaşık 30–50 kaybolan yapı. Eski yedi sahneyi, daha önce incelenen adayları ve örtüşen alanları kullanma. Coğrafi sınırları ve benzer tarihli kopyaları insan incelemesiyle denetle. Seçimi tahminlere bakmadan yap. Seçilen ve elenen konumları gerekçeleriyle kaydet.
- Aynı mevsimde, benzer çözünürlükte, aynı piksel ızgarasına oturtulmuş görüntüler kullan. Çevredeki sabit kenarlarda kaymayı ölç. Hizalama, gölge, ağaç veya yapı durumu nedeniyle güvenilir sınır çizilemiyorsa belirsiz olarak işaretle. Kaybolan bir yapıyı bağımsız belge olmadan kesin yıkım diye adlandırma.
- Her sahne için runs/stage25/labels/<sahne>/ altında RGB t1.png, t2.png, tek kanallı 8 bit label.png ve metadata.json hazırla. Görüntülerin boyutu aynı olmalı. Maskeyi yeniden boyutlandırma. Tüm karede ilk tarihteki kayıp çatıları 1, ikinci tarihteki yeni çatıları 2, diğer değişmeyen alanları 0, belirsiz alanları 255 ile doldur. Yolları, bahçeleri, gölgeleri ve arsayı çatıya katma. Tahmin maskelerini çizim için kullanma.
- metadata.json alanları source, license, bbox (batı, güney, doğu, kuzey), t1_date, t2_date (YYYY-MM-DD), alignment, reviewer ve group (mahalle). Ayrıca piksel boyutu, kaynak kimlikleri ve inceleme notlarını sakla. İki tarihle üst üste kontrol yapan kişi onayladığında reviewed değerini true yap.
- `python tinycd_loss_masks.py runs/stage25/labels --freeze` ile listeyi sabitle. Yazdırılan özeti deney kaydına ekle. Bu işlem insan incelemesinin yerini tutmaz. Seçim kararını sabitlemeden bağımsız maskelerde ölçüm yapma.
- Üç yöntem için ayrı dizinlere sahne adıyla 0/255 tek kanallı tahmin PNG'lerini kaydet. Her biri için `python tinycd_loss_masks.py runs/stage25/labels --predictions TAHMIN_KLASORU` çalıştır. Çıktıdaki F1 ve IoU her iki değişim türünü birlikte ölçer. loss_recall yalnız kaybolan çatı piksellerinin yakalanma oranıdır. Belirsiz alanlar dışlanır. Tanımsız oranlar null döner.
- Sahne ve mahalle bazında farkları raporla. Az sayıda seçilmiş mahalleden genel bir yıkım başarı iddiası çıkarma. Dış skorları eşik veya ağırlık seçmek için kullanma.
