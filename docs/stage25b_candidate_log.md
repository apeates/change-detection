# Aşama 2.5B-1: Aday Sahne Araştırma ve Eleme Kaydı

Bu kayıt, Aşama 2.5B-1 kapsamında tamamen model-kör biçimde incelenen tüm USDA NAIP aday sahnelerini, kabul edilen 9 değerlendirme sahnesini, yedekte tutulan 2 adayı ve elenen tüm adayların gerekçelerini saklar. Hiçbir adayda eski TinyCD, yeni TinyCD, Siamese U-Net veya Piksel Farkı çalıştırılmamıştır.

## 1. Özet İstatistikler

- **Toplam incelenen aday sahne / kırpım:** 92 (küçük ölçekli: 43, orta ve büyük ölçekli: 28, karma değişim: 21)
- **Kabul edilen ana değerlendirme seti:** 9 sahne (9 farklı şehir, 8 eyalet, 6 UTM bölgesi)
  - Küçük ölçekli bina kaybı (`small_loss`): 3 sahne (Chicago IL, Kansas City MO, Cincinnati OH)
  - Orta ölçekli bina kaybı (`medium_loss`): 2 sahne (Louisville KY, Atlanta GA)
  - Büyük ölçekli bina kaybı (`large_loss`): 2 sahne (Richmond VA, Norfolk VA)
  - Karma değişim (`mixed_change`): 2 sahne (Phoenix AZ, Denver CO)
- **Bağımsız denetim sonrası yedekte tutulanlar:** 2 sahne (`cleveland_kamms_w179_demolition`, `camden_ablett_village_med_loss`)
- **Elenen adaylar:** 81 aday (başlıca eleme nedenleri: `> 1,2 px` hizalama sapması veya yerel kayma, dikiş çizgisi, orman yangını dumanı/pus, mevsim uyuşmazlığı, yıkımın T1'den önce tamamlanmış olması, yerinde yeniden yapım örtüşmesi, yetersiz bina sayısı veya karo sınırı kesişimi).

## 2. Kabul Edilen 9 Sahne (`stage25b_loss_eval.json`)

| Sahne Kimliği | Şehir, Eyalet | Senaryo | Tarihler (Gün Farkı) | Kanonik FFT | Tahmini Kayıp / Yeni Bina | Kanıt Sınıfı |
|---|---|---|---|---:|---:|---|
| `chicago_roseland_lasalle_loss` | Chicago, Illinois | Küçük kayıp | `2019-08-02` -> `2023-07-10` (23g) | `0,695 px` | `5 / 0` | Gözlemsel (izin kaydı) |
| `kansas_city_north_blue_ridge_demolition` | Kansas City, Missouri | Küçük kayıp | `2016-06-22` -> `2020-06-07` (15g) | `0,538 px` | `4 (+2 gölgeli) / 0` | KCMO tamamlanmış yıkım kaydı |
| `cincinnati_walnut_hills_lincoln_loss` | Cincinnati, Ohio | Küçük kayıp | `2019-08-29` -> `2021-09-10` (12g) | `1,194 px` | `5 / 0` | Gözlemsel (kapanmış izin) |
| `louisville_beecher_terrace_med_loss` | Louisville, Kentucky | Orta kayıp | `2016-06-18` -> `2020-06-12` (6g) | `0,806 px` | `9-10 / 0` | LMHA / HUD doğrulamalı |
| `atlanta_forest_cove_med_loss` | Atlanta, Georgia | Orta kayıp | `2023-10-08` -> `2025-10-11` (3g) | `0,823 px` | `10 / 0` | Atlanta Belediyesi doğrulamalı |
| `richmond_creighton_court_large_loss` | Richmond, Virginia | Büyük kayıp | `2021-09-10` -> `2023-10-13` (33g) | `0,948 px` | `~20 / 0` | RRHA doğrulamalı |
| `norfolk_tidewater_gardens_large_loss` | Norfolk, Virginia | Büyük kayıp | `2018-10-01` -> `2023-10-09` (8g) | `0,876 px` | `~34 / 0` | Norfolk / NRHA doğrulamalı |
| `phoenix_edison_eastlake_mixed` | Phoenix, Arizona | Karma değişim | `2019-06-14` -> `2025-06-07` (7g) | `0,445 px` | `~16-17 / 7-8` | Gözlemsel karma (Soluna ve Krohn doğrulamalı; okul kanadı gözlemsel) |
| `denver_sun_valley_mixed` | Denver, Colorado | Karma değişim | `2019-08-03` -> `2021-08-13` (10g) | `1,037 px` | `7-8 / 2` | DHA doğrulamalı |

## 3. Bağımsız Denetim Sonrası Yedekte Tutulan Adaylar (2)

- **`cleveland_kamms_w179_demolition` (Cleveland, OH, `2021-06-05` -> `2025-06-02`, `0,911 px`):** T2 görüntüsünde belirgin mavi atmosferik pus (`B` kanalı ortalaması `+42,2 DN`, kontrast `-31%`), 7-8 evle küçük ölçek yerine orta ölçek sınırında olması, Lorain Ave köşesindeki ticari binanın aynı taban alanında yeniden çatı yenilemesi olması ve sağdaki alışveriş merkezinde beyaz->siyah çatı rengi değişimi nedeniyle ana setten çıkarıldı.
- **`camden_ablett_village_med_loss` (Camden, NJ, `2023-07-28` -> `2025-07-04`, `0,962 px`):** 10 binada gözlemsel kayıp mevcut; ancak T1'de hafif yaz pusu ve ters yönlü çatı gölgeleri nedeniyle Louisville ve Atlanta arkasında yedek bırakıldı.

## 4. Elenen Adaylar ve Gerekçeleri

### 4.1 Küçük Ölçekli Araştırma Eleme Özeti (39 elenen)
- **Kansas City, MO (18 aday):** `kc_wendell_phillips_wabash` (yeni 4 şeritli bulvar inşaatı), `kc_oak_park_benton` (`2,54 px`), `kc_lykins_10th` (`1,78 px`), `kc_oak_park_college_16_20` (`2,21 px`), `kc_blue_valley_28th_20_22` (`2,75 px`), `kc_blue_hills_woodland_20_22` (`4,00 px`), `kc_demo_01/02/03` (`1,62-2,87 px`), `kc_demo_04/05/07` (`1,54-2,18 px` yerel kayma veya yoğun ağaç örtüsü), `kc_key_coalition_27th_20_22` (`9,89 px` SW kayma), `kc_oak_park_indiana_20_22` (asfalt yenileme + yalnız 2 ev), `kc_south_indian_mound_20_22` (`2,42 px` SW), `kc_east_comm_24th_20_22` ve `kc_sheffield_8th_20_22` (yalnız 2 küçük yapı), `kc_demo_00/06` (US-24 asfalt yenileme; güneye kaydırılarak `kansas_city_north_blue_ridge_demolition` kabul edildi).
- **Chicago, IL (8 aday):** `chicago_austin_ferdinand_19_25/21_25`, `chicago_fuller_park_princeton_19_25`, `chicago_ashland_1200_23_25` (2025 Kanada orman yangını duman pusu veya `7,68 px` kayma), `chicago_austin_ferdinand_19_23` (`>2 px` yerel kayma + otoyol/ray), `chicago_englewood_normal_19_23` (`12,89 px`), `chicago_wenglewood_70th/justine` (`4,09-7,87 px` yerel kayma), `chicago_wpullman_yale_19_23` (ağaç örtüsü Roseland'a göre daha yoğun).
- **Cleveland, OH (4 aday):** `cleveland_union_miles_e140` (`1,26 px`), `cleveland_mt_pleasant_e121` (`1,45 px`), `cleveland_union_miles_e123` (`6,09 px` SE), `cleveland_mt_pleasant_e147` (dağınık ağaç altı yıkımlar).
- **Cincinnati, OH (5 aday):** `cinci_avondale_dana` (`5,23 px` SE + evler T2'de ayakta), `cinci_mt_auburn_bigelow` (`4,22 px`), `cinci_northside_chambers` (`1,52-3,06 px` yerel), `cinci_east_price_hill_lasalle` (`2,21 px`), `cinci_millvale_moosewood` (`1,31 px`, `13,42 px` SW).
- **St. Paul, MN ve Columbus, OH (4 grup / 12 alt aday):** `stpaul_grand_lincoln/cleveland_laurel` (karo sınırı), `stpaul_james/rome/colvin` (102 gün mevsim farkı + `1,48-2,02 px`), `stpaul_marshall/fuller` (`1,2-3,28 px`), `stpaul_case_ave` (yalnız 2 ağaçlı ev + yük garı); `columbus_clarendon/grove/seymour/wilson` (yeni büyük binalar, otoyol kavşağı, `1,56 px` kayma veya pus).

### 4.2 Orta ve Büyük Ölçekli Araştırma Eleme Özeti (23 elenen)
- **Hizalama sınırını aşanlar (`> 1,2 px`):** `newport_news_ridley_circle_v2` (`4,90 px`), `norfolk_tidewater_2018_2021` (`1,34 px`), `louisville_beecher_20_22_ky` (`3,29 px`), `lexington_uk_kirwan_blanding_16_22` (`1,28 px`), `boone_appstate_dorms` (`5,82 px`), `newhaven_church_st_south` (`1,31-2,28 px`), `hartford_westbrook_village` (`1,69-3,09 px`), `springfield_marble_st` (`16,24 px`), `boston_orient_heights_16_23` (`6,33 px`), `buffalo_perry_homes` (`2,09 px`), `durham_liberty_st` (`1,85-1,92 px`), `detroit_delray_ghib_18_22` (`18,78 px`), `camden_ablett_19_22/19_25` (`1,49-2,14 px`).
- **Mevsim, zamanlama veya senaryo uyumsuzluğu:** `knoxville_austin_homes` (166 gün fark veya T1 öncesi yıkım), `chattanooga_harriet_tubman` (2013 öncesi yıkım), `memphis_foote_homes` ve `charlotte_strawn_cottages` (ilk `0,6 m` NAIP öncesi yıkım), `boston_old_colony` (yerinde yeniden yapım), `pittsburgh_allegheny/bedford_dwellings` (132 gün fark), `winston_salem_cleveland` (zamanlama dışı), `bowling_green_wku_barnes` (yalnız 1-2 yüksek yurt), `detroit_delray_ghib_18_20` (ağırlıklı depo/boş arsa), `camden_ablett_19_23` (yıkım öncesi).

### 4.3 Karma Değişim Araştırma Eleme Özeti (19 elenen)
- **Hizalama / dikiş çizgisi (`> 1,2 px`):** `seattle_yesler_terrace` (`1,23 px`, NW/NE `2,32-3,06 px`), `orlando_creative_village` (SE `1,54 px`), `phoenix_edison_eastlake_west/1024` (dikiş çizgisi `5,29-5,42 px`; doğu `720x720` ile çözüldü), `tampa_west_river_actual` (NE/SE `2,01-4,61 px`), `stpete_jordan_park` (`1,79 px`), `portland_lents` (NW `2,54 px`), `oakland_brooklyn_basin` (`1,30 px`), `sanjose_winchester_20_22` (`7,9-9,1 px`), `jax_beach_waves` (`2,82 px`), `portland_slabtown` (`3,14-3,47 px`), `sf_sunnydale` (`1,57-2,09 px`), `sf_potrero` (`1,63 px`), `alameda_point` (SW `2,02 px`).
- **Senaryo veya karo uyumsuzluğu:** `tempe_apache`, `tampa_west_river`, `oakland_macarthur`, `denver_mariposa` (yetersiz kayıp/ekleme sayısı), `phoenix_edison_eastlake_21_23` (yıkım öncesi), `sandiego_pacific_village` (örtüşen taban alanında yarım ahşap inşaat), `sanjose_winchester_22_24` (saf inşaat), `jax_brooklyn` (karo sınırı), `slc_granary` (51 gün mevsim farkı), `seattle_othello` (Phoenix ve Denver sonrası gerek kalmadı).
