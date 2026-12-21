# Bina ve kentsel değişim tespiti: deney özeti

## Güncel durum (TinyCD ve Aşama 2.5 Temporal Swap)

14 Kasım 2026 tarihli devir notundaki ana hedef, LEVIR-CD testinde hafif Siamese U-Net'in **%77,64 F1** sonucunu aşmaktı. Bu hedef için yayımlanmış **TinyCD** yazar mimarisi (EfficientNet-B4 omurga, ImageNet başlangıcı) projede önce standart kronolojik sırayla, ardından Aşama 2.5 kapsamında giriş sırasına karşı tutarlılığı artırmak için **%50 olasılıklı Temporal Swap Augmentation** ile **40 epoch** eğitildi ([train_tinycd.py](train_tinycd.py), [notebooks/train_tinycd_stage25_colab.ipynb](notebooks/train_tinycd_stage25_colab.ipynb), [docs/tinycd_stage25.md](docs/tinycd_stage25.md)).

- **Standart TinyCD (önceki temel model, `epoch_40-cae2a604.pt`):** SHA-256 `dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a`. Resmi 128 çift LEVIR-CD testinde **%90,47 F1**, **%82,60 IoU**, **%92,28 precision**, **%88,73 recall** (TP 6.067.116, FP 507.370, FN 770.288; 126 çift duyarlılık F1 **%90,50**). Doğrulama bölümünde normal F1 **%90,39**, ters sıra (B -> A) F1 **%28,55** oldu ([results/tinycd/summary.json](results/tinycd/summary.json)).
- **Temporal Swap TinyCD (nihai varsayılan uygulama modeli, `epoch_40-485be246.pt`):** SHA-256 `d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b`. Sabit **`p > 0,5`** eşiğiyle resmi 128 çift LEVIR-CD testinde **%90,42 F1** (`%89,48` - `%91,18` %95 bootstrap aralığı), **%82,51 IoU**, **%91,86 precision**, **%89,03 recall** (TP 6.087.003, FP 539.524, FN 750.401; 126 çift duyarlılık F1 **%90,45**). Doğrulama bölümünde normal F1 **%90,87**, ters sıra F1 **%90,81** olarak ölçüldü ([results/tinycd/temporal_swap/summary.json](results/tinycd/temporal_swap/summary.json)).
- **Tercih gerekçesi:** Yeni model resmi LEVIR-CD test F1'inde eski modelin önünde değildir (`%90,42` ile `%90,47` arasında `-0,05` puan fark); ancak görüntü sırasına bağımlılığı neredeyse sıfırlaması (`%28,55 -> %90,81`) ve farklı dış sahnelerdeki gözlemler nedeniyle varsayılan uygulama modeli olarak seçilmiştir. Bağımsız bir yıkım benchmark kıyaslaması bu aşamada ertelenmiştir.
- Mac CPU üzerinde çalışan yerel Streamlit demosu yeni varsayılan modele geçirildi ([streamlit_tinycd.py](streamlit_tinycd.py), [docs/tinycd_demo.md](docs/tinycd_demo.md)); `val_56` için **%91,06** (TP 16.194, FP 1.568, FN 1.612) ve `val_39` için **%76,29** (TP 65.798, FP 13.073, FN 27.829) sahne F1 skorlarıyla doğrulandı. Demo ayrıca 7 etiketsiz ve 9 proje içi manuel piksel referanslı olmak üzere toplam **16 LEVIR dışı NAIP örneği** içerir.

---

## 14 Kasım 2026 tarihli devir bağlamı

14 Kasım 2026 aşamasındaki başlangıç hedefi, kendi eğittiğimiz daha güçlü bir modelle LEVIR-CD'de **%77,64** test F1'i aşmak ve gerçek uydu görüntülerinde ölçülebilir bir temel oluşturmaktı. Hesap bütçesi geliştirme için yaklaşık 10 epoch, seçilen final koşusu için 30-50 epoch olarak planlandı. Aşağıdaki bölüm hem o dönemin tüm ölçümlerini hem de güncel TinyCD final sonucunu bir arada tutar.

## 1. Doğrulanmış proje ölçümleri

Yüzdeler değişim sınıfına aittir. LEVIR-CD resmi ayrımı **445 eğitim / 64 doğrulama / 128 test** görüntü çiftidir. Her `1024x1024` çift, kendi veri bölümünde 16 örtüşmesiz `256x256` parçaya ayrıldı. F1, görüntülerin TP, FP ve FN sayımları toplandıktan sonra hesaplandı. Test eşikleri doğrulamada veya eğitim öncesinde kilitlendi. [LEVIR-CD veri kaynağı](https://justchenhao.github.io/LEVIR/)

| Yöntem / kayıt | Veri ve koşul | F1 | Ek bilgi |
|---|---|---:|---|
| Sabit eşikli RGB piksel farkı | LEVIR test, 128 çift, eşik 30 | %10,22 | Klasik referans |
| RGB farkı + Otsu | LEVIR test, 128 çift | %11,49 | Doğrulama fark histogramından eşik 60 |
| RGB CVA | LEVIR test, 128 çift | %13,13 | Doğrulama F1'inden eşik 180 |
| Hafif Early Fusion U-Net | LEVIR test, 128 çift, 9. epoch kaydı, eşik 0,35 | %69,78 | Kendi 10 epoch koşumuz, 121.393 parametre |
| Hafif Siamese U-Net | LEVIR test, 128 çift, 30. epoch kaydı, eşik 0,50 | %77,64 | Kendi 30 epoch koşumuz; IoU %63,45, precision %79,84, recall %75,56, 121.177 parametre |
| Hafif Siamese U-Net (duyarlılık) | LEVIR test, iki örtüşme çıkarıldı, 126 çift | %77,86 | Aynı checkpoint ve eşik |
| Yayımlanmış BIT checkpoint'i | LEVIR test, 128 çift, 2.048 parça, Colab Tesla T4 | %89,94 | Yayımlanmış ağırlık, bizim protokolümüzde, eğitim ve seçim geçmişi doğrulanmamış; IoU %81,72 |
| TinyCD (standart 40 epoch, eski temel model) | LEVIR test, 128 çift, 2.048 parça, `p > 0,5` | %90,47 | IoU %82,60, precision %92,28, recall %88,73; 126 çift: %90,50; ters val F1: %28,55 ([summary.json](results/tinycd/summary.json)) |
| **TinyCD (Temporal Swap 40 epoch, nihai model)** | **LEVIR test, 128 çift, 2.048 parça, `p > 0,5`** | **%90,42** | **IoU %82,51, precision %91,86, recall %89,03; 126 çift: %90,45; ters val F1: %90,81** ([summary.json](results/tinycd/temporal_swap/summary.json)) |
| RGB CVA | OSCD Abu Dabi, tek çift, geçerli pikseller | %13,96 | IoU %7,50, precision %8,12, recall %49,67 |
| LEVIR Siamese U-Net, doğrudan aktarım | OSCD Abu Dabi, tek çift, eşik 0,50 | %0,00 | 23.437 etiketli değişim pikseli; tahmin maskesi boş |

- Ana LEVIR testinde hafif Siamese U-Net, Early Fusion'dan **7,86 yüzde puan** öndeydi (görüntü çifti düzeyinde eşleştirilmiş %95 bootstrap aralığı `[+6,07, +10,08]`). Bu iki checkpoint farklı eğitim bütçelerinden geliyor. Eşit **10 epoch** bütçeli ve ortak `0,50` eşikli doğrulama kayıtlarında Early Fusion **%68,07**, Siamese **%74,81** verdi. Siamese'in 30 epoch koşusundaki doğrulama skoru **%78,35** oldu. Eğitim koşuları tek seed kullandı.
- Early Fusion temel doğrulama eşiği taramasında en iyi **%68,27 F1** (`0,35`), döndürme/yansıtma deneyinde **%58,57 F1** (`0,35`) aldı (fark `-9,70` puan, %95 aralık `[-13,30, -6,29]`).
- Kendi eğittiğimiz **BIT uyarlamasının** doğrulama F1'i 1. epoch'ta **%63,05**, 12. epoch'ta **%34,24** oldu ve koşu 42.720 güncellemede durduruldu. Bu uyarlama tek kanal, Adam, BCE+Dice ve `[0,1]` RGB kullanıyordu; resmi referans iki kanal, SGD ve farklı RGB normalizasyonu kullanıyor. Hazır BIT'in `%89,94` sonucu bizim eğitimimiz değil.
- Hazır BIT, Mac CPU'da da **%89,9415 F1** verdi. Her cihazda resmi ve yerel değerlendirici arasında **0 farklı piksel** vardı; CPU ile T4 arasında toplam **1 FP** farkı görüldü. Her iki koşuda F1, makaledeki `%89,31` değerinden `+0,63` puan yüksek çıktı ve farkın nedeni doğrulanmadı ([docs/bit_oscd_pilot.md](docs/bit_oscd_pilot.md)).
- Sağa 4 piksel kaymada ortak geçerli alanda **Piksel farkı %10,22 -> %10,44**, **Otsu %11,50 -> %12,01**, **CVA %13,14 -> %13,64**, **Early Fusion %69,81 -> %65,54**, **Siamese %77,67 -> %72,33** oldu. Sıfır kaymada da soldaki dört sütun dışarıda kaldığı için tam görüntü skoru farklıdır. Tesla T4'te medyan ileri geçiş Early Fusion **24,78 ms/çift**, Siamese **31,59 ms/çift**, tepe GPU belleği ikisinde de yuvarlanmış **49,85 MiB** ölçüldü.
- LEVIR Siamese'in eski **doğrudan S2Looking test** sonucu **%10,08 F1** oldu. Karma LEVIR + S2Looking koşusu yarım kaldı (18. epoch doğrulaması LEVIR %70,95 / S2Looking %9,58, 19. epoch %66,03 / %13,52) ve durduruldu.
- OSCD Abu Dabi pilotunda **623.472** geçerli piksel ve **23.437** pozitif etiket vardı. Ortak 10 m UTM 40N ızgarası ve QGIS katmanları doğrulandı; veri arşivi ayrı bulut maskesi sağlamadı. LEVIR üzerinde eğitilen **Siamese U-Net**, Abu Dabi'deki tek görüntü çiftinde boş tahmin üretti ve F1 **%0** oldu. Çözünürlük (yaklaşık 0,5 m ile 10 m) ve etiket tanımı (tekil bina ile geniş kentsel değişim) farkları bu durum için olası açıklamalardır.

### Değerlendirme sınırları

LEVIR resmi testinde `test_9.png` ve `test_19.png` eğitim alanlarıyla kısmen örtüşür. 126 çiftlik alt ölçüm bu iki örneğe duyarlılığı gösterir ([docs/levir_split_audit.md](docs/levir_split_audit.md)). Tüm ana eğitim koşuları tek seed kullandı. Salt mimari etkisini ayırmak için aynı eğitim bütçesi ve birden fazla seed gerekir. Yeni model, eşik veya veri hazırlama ayarı seçilirken test skoru kullanılmaz.

## 2. İncelenen modeller ve yayımlanmış kaynaklar

Aşağıdaki dış skorlar, yazarların tablolarında bildirdiği **LEVIR-CD değişim F1** sonuçlarıdır. Doğrudan kıyas için eğitim, veri hazırlama ve checkpoint koşulları ayrıca eşleştirilmelidir.

| Model / aile | Bulgular ve çalıştırma durumu |
|---|---|
| **Early Fusion U-Net / FC-EF** | İki RGB tarih girişte birleştirilir. Bizim küçük Early Fusion testte %69,78. BIT makalesi FC-EF için %83,40 bildirir. [FC-Siam makalesi](https://arxiv.org/abs/1810.08462) · [Yazar kodu](https://github.com/rcdaudt/fully_convolutional_change_detection) |
| **Siamese U-Net / FC-Siam-Diff ve Conc** | Bizim model paylaşılan encoder ve mutlak özellik farkı kullanıyor. BIT makalesinde Diff %86,31, Conc %83,69 bildirilir. [Yerel mimari](early_fusion_unet.py) · [FC-Siam Diff kaynak kodu](https://github.com/rcdaudt/fully_convolutional_change_detection/blob/master/siamunet_diff.py) |
| **TinyCD** | EfficientNet-B4 omurga ve hafif maske dikkat blokları. Standart 40 epoch eğitiminde %90,47 (ters val %28,55), Temporal Swap 40 epoch eğitiminde %90,42 F1 (ters val %90,81) verdi. [Eğitim kodu](train_tinycd.py) · [Temporal Swap sonuçları](results/tinycd/temporal_swap/summary.json) |
| **BIT** | CNN özelliklerini token'larla işler. Makalede %89,31; yayımlanan ağırlık bizim protokolümüzde %89,94 verdi. [Makale](https://arxiv.org/abs/2103.00208) · [Resmi repo](https://github.com/justchenhao/BIT_CD) |
| **STANet** | LEVIR'i tanıtan zaman-mekan dikkat modeli. BIT makalesinin tablosu %87,26 bildirir. Projede eğitim/test koşusu yapılmadı. [Yazar deposu](https://github.com/justchenhao/STANet) |
| **SNUNet-CD** | Siamese, yoğun U-Net++ bağlantıları ve kanal dikkati. BIT makalesi %88,16 bildirir. Projede LEVIR koşusu doğrulanmadı. [Yazar deposu](https://github.com/likyoo/Siam-NestedUNet) |
| **ChangeFormer / ScratchFormer** | Transformer tabanlı alternatifler (makale referansları %90,40 ve %91,68). Projede çalıştırılmadı. [ChangeFormer](https://arxiv.org/abs/2201.01293) · [ScratchFormer](https://github.com/mustansarfiaz/ScratchFormer) |

## 3. Checkpoint ve doğrulama kayıtları

| Checkpoint | Konum ve doğrulama |
|---|---|
| **TinyCD Temporal Swap, 40 epoch (nihai varsayılan model)** | Yerel `artifacts/tinycd/epoch_40-485be246.pt`. SHA-256 `d449e610c97c9d222f63e5b4b7f7169f2b35d61eec46b6360d13415080622a5b`. Upstream commit `1696827ffb7473c448591aaaa4434d4d4934a1ba`. |
| **TinyCD standart, 40 epoch (korunan temel model)** | Yerel `artifacts/tinycd/epoch_40-cae2a604.pt`. SHA-256 `dc5eca2b1ed9fa0a37fdf23993f111b9c6b06e71bb33bbcd1e6d5f3bdf64ba2a`. Upstream commit `1696827ffb7473c448591aaaa4434d4d4934a1ba`. |
| **Bizim hafif Siamese, 30 epoch** | Drive `change-detection-runs/siamese_v1_linear_e30/full/best.pt`, yerel `runs/reference_inputs/siamese_best.pt`. SHA-256 `9ea5ebb4ac896b708576f5e6fa169d29ac846f5b0420b421995e1a64ef1df5f9`. |
| **Bizim Early Fusion, 9. epoch** | Drive `change-detection-runs/early_fusion_v2_linear/full/best.pt`. SHA-256 `7ac53745a9322b8c33de2e7570305c2f9a63ed26c3cd6b821b135955ad84544f`. |
| **Resmi BIT LEVIR** | [GitHub checkpoint](https://github.com/justchenhao/BIT_CD/blob/master/checkpoints/BIT_LEVIR/best_ckpt.pt), upstream commit `adcd7aea6f234586ffffdd4e9959404f96271711`. SHA-256 `c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b`. |
