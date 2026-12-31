# TK3D araştırma komutları

Bu belge [README](../README.md)'nin devamıdır: kaydı denetlemek, kuralları sınamak ve uzman formlarını hazırlamak için kullanılan araçları anlatır. Bir kaydı
çözümlemek için gerekmez. Komutlar depo klasöründe ve kurulu `.venv312` ile çalışır; `<...>` yazan yerleri kendi değerinizle değiştirin.

> **Uzmanın kör değerlendirmesi bitmeden bu belgeyi uzmana göstermeyin:** sistemin sınırlarını ve ölçüm paylarını yazar.
> Buradaki hiçbir çıktı puan değildir; insan işaretleri ve gerçek görüntü içeren dosyalar `outputs\` altında kalır, Git'e ve internete girmez.

1. [Telefon hizalamasını adım adım çalıştırmak](#1-telefon-hizalamasını-adım-adım-çalıştırmak)
2. [Hareketler ve fazlar nasıl bulunur](#2-hareketler-ve-fazlar-nasıl-bulunur)
3. [Ek ölçümler: durma ve örtülen noktalar](#3-ek-ölçümler-durma-ve-örtülen-noktalar)
4. [Elle konan işaretlerle karşılaştırma](#4-elle-konan-işaretlerle-karşılaştırma)
5. [Paketteki kaydı baştan işlemek ve ek çıktılar](#5-paketteki-kaydı-baştan-işlemek-ve-ek-çıktılar)
6. [Kural sınırlarının kaynağı](#6-kural-sınırlarının-kaynağı)
7. [Kural kataloğu PDF'i ve uzman formu](#7-kural-kataloğu-pdfi-ve-uzman-formu)
8. [Dönen uzman formunu karşılaştırma](#8-dönen-uzman-formunu-karşılaştırma)
9. [Kılavuz resimlerinin kör ikinci okuması](#9-kılavuz-resimlerinin-kör-ikinci-okuması)
10. [Otomatik bölütleme tezgahı](#10-otomatik-bölütleme-tezgahı)
11. [Zamanlamayı hareket yakalamayla sınamak](#11-zamanlamayı-hareket-yakalamayla-sınamak)
12. [Kural sonuçlarının ölçüm gürültüsüne duyarlılığı](#12-kural-sonuçlarının-ölçüm-gürültüsüne-duyarlılığı)
13. [Saklanan yapay kural sonuçlarını yenilemek](#13-saklanan-yapay-kural-sonuçlarını-yenilemek)

## 1. Telefon hizalamasını adım adım çalıştırmak

`scripts/align_cameras.py` bu adımların hepsini kendisi yapar ([README, 1. bölüm](../README.md#1-telefonla-çekim-ve-analiz)). Aşağıdaki iki komut aynı adımları
tek tek çalıştırmak içindir; bunlarda oturum ve ayar dosyasını siz yazarsınız.

### 1.1 Farklı telefon veya kameralarla kalibrasyon

`scripts/calibrate_cameras.py` lensi, çözünürlüğü, kare hızı ve başlama anı farklı kameraları dama tahtası videosundan kalibre eder. Tahtayı
bütün kameraların birlikte görmesi gerekmez; 1-2, 2-3, 3-4 gibi ikili görüşler zinciri kurmaya yeter (OpenCV `calibrateMultiview`).

- Tahta 10 × 7 kare (9 × 6 iç köşe), düz, mat ve çevresi beyaz boşluklu olmalıdır. 5 metre için kare kenarı 5-8 cm önerilir; gerçek ölçü
  `square_size_m` alanına, kendi kameranızın adı `world_origin_camera` alanına yazılır.
- Her kameraya tahtayı ayrıca yakından, 15-20 farklı eğimde gösterin. Lens bu görüntülerden bulunur.
- Sonra tahtayı hareket alanında gezdirin; her yerde yaklaşık 2 saniye sabit tutun. Her komşu çift için 8-10 farklı yer hedefleyin.
- En sonda tahtayı yere yatırın, 5 saniye bekleyin; bunu hareket alanında 3 ayrı yerde yapın. Tahtanın yerde olduğu anları ayar dosyasında
  `extrinsics.floor_board_times_sec` listesine, saniye olarak ortak zamanla yazın. Yukarı yönü ve yerin yüksekliği buradan bulunur.
- Kameralar arası başlama farkı oturum dosyasında `sync.offsets_sec` ile verilir. Elle ölçmek gerekmez; [1.2](#12-başlama-farkını-bulma) bölümündeki komut bulur.
- `frame_stride`, en yavaş kameranın kare sayısıyla ölçülen ortak okuma aralığıdır.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe scripts\calibrate_cameras.py --session "<oturum.yaml>" --config "<kalibrasyon_ayari.yaml>"
```

Çıktı `outputs\<session_id>\calibration\` altındadır. `calibration_report.json` içindeki `camera_positions` her çiftin kaç ortak görüntüye
dayandığını ve kaç görüntünün tutarsız olduğu için atıldığını yazar. Zincire bağlanamayan kamera adıyla bildirilir; kamera yerleri ortak
görüntülerle 5 pikselden fazla çelişirse `cameras.json` yazılmaz. Yerdeki tahtalar birbiriyle 3 dereceden ya da 3 santimetreden fazla
çelişirse de dosya yazılmaz. Yer anı verilmezse yukarı yönü referans kameranın kendi yönüdür: kamera eğik duruyorsa ölçümler de o kadar
eğik çıkar ve rapor bunu uyarı olarak yazar. Yöntem benzetimle sınandı, gerçek telefon kaydıyla henüz denenmedi.

### 1.2 Başlama farkını bulma

Telefonlar aynı anda kayda başlamaz. Bütün telefonlar kayda girince sporcu bir elini hızla başının üstüne kaldırıp indirir; kayıt
durdurulmadan tahta gösterilir ve poomsae yapılır. En sonda el bir kez daha kaldırılırsa telefon saatlerinin kayması da ölçülür.
Bu iki anda görüntüde yalnız sporcu olmalıdır.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe scripts\find_start_offsets.py --session "<oturum.yaml>" --window 0 60 --run-id baslama-YYYYMMDD-01
```

`--window` her videonun kendi saatiyle aranacak saniyelerdir; sondaki el için ikinci bir `--window` eklenir. Bu komut 30 saniyeden büyük
başlama farkını aramaz; telefonlar daha uzun arayla başladıysa `--max-offset-sec 60` ekleyin. Komut, çıktı klasörüne
`session_synced.yaml` yazar: aynı oturum, bulunan `sync.offsets_sec` ile. Kalibrasyon ve analiz bu dosyayla çalıştırılır.

Kalibrasyondan sonra fark daha ince ölçülür. Modeli yeniden çalıştırmamak için ilk koşunun okumaları kullanılır:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe scripts\find_start_offsets.py --session "<oturum.yaml>" --poses "<ilk koşu>\json\start_time_poses.npz" --calibration "<cameras.json>" --run-id baslama-YYYYMMDD-02
```

Aynı hareket sürekli tekrar ediyorsa, sporcu görünmüyorsa ya da kamera çiftleri birbiriyle çelişiyorsa komut fark yazmaz ve nedenini
söyler. İnce ayar güvenilmezse ilk fark kullanılır ve uyarı verilir.

Kare hızı kayıt boyunca değişen telefon videoları da kullanılabilir: her karenin zamanı videonun içinden okunur. Kameraların kareleri tam
aynı ana denk gelmediği için eklemler 3B hesaptan önce komşu iki kareden ortak ana taşınır; ham 2B ölçümler ve bindirme videosu değişmez.
Bir kamerada o ana ait görüntü yoksa (kare düşmüşse) o kamera o an için kullanılmaz. Koşunun ekran çıktısı ve
`vitpose_session_3d.json` içindeki `frame_times` bölümü her kamera için bunları bildirir.

Okuma ve yumuşatma pencereleri 60 kare/sn'de seçildi; 30 karelik kayıtta aynı süreye çevrilir (`src\frame_windows.py`). 30 karede her pencerede daha az
örnek vardır: nokta kaybı daha çok satırı "ölçülemedi" yapar ve bir hareketin bitişi genellikle bir kare, bazen üç dört kare geç bulunur. Telefonlar destekliyorsa 60 kare çekin.

## 2. Hareketler ve fazlar nasıl bulunur

Varsayılan profil (`poomsae1_trimmed`,
`timeline_source: automatic`) hareket sınırlarını ve fazları elle etiket
kullanmadan, pose'tan kendisi bulur:

| Faz | Otomatik tanım |
|---|---|
| Hazırlık (hareket başı) | Önceki tekniğin bitişinden sonraki en durgun andan vücut hareketinin kalıcı olarak ayrıldığı ilk kare |
| Dönüş | Pelvis yaw dönüş hızının yükselmeye başladığı kare |
| Adım | Yer değiştiren ayağın hızının yükselmeye başladığı kare |
| Ağırlık aktarımı | Dönüş bittikten sonra adım atan ayağın yere bastığı kare |
| Tekme (çıkış, tepe, geri çekme, iniş) | Tekme ayağının yerden kalktığı, en yükseğe çıktığı, inmeye başladığı ve zemine döndüğü kareler |
| Uygulama | Aktif elin son vuruş/blok hareketinin en hızlı anı (gövde dönüşünden arındırılmış el hızı) |
| Sabitleme | İki elin de kendi tepe hızının %35'ine düştüğü an (teknik bitişi) |

Kayıtta kaç hareket olduğu ve hangisinin hangisi olduğu etiketsiz bulunur: hareket
parçaları, her tekniğin bitişindeki üç ipucuyla poomsae tanımına dinamik
programlama ile hizalanır — gövde yönü (hazır duruşa göre, ±45°), öndeki ayak ve
tekniği bitiren (öndeki) el. Bir hareket birden çok parçaya bölünmüşse (tekme +
yumruk, hazırlık + vuruş) parçalar birleştirilir; kayıt başındaki/sonundaki
rastgele hareketler ve aradaki kısa gürültü parçaları atlanır; duraklamasız akan
hareketler el hızının çukurlarından ayrılır. Otomatik zaman çizelgesi koşunun
`config\movement_timeline.yaml` dosyasına yazılır (`label_source: automatic`,
etiketler `provisional`; bir ipucu çelişirse rapor bunu gösterir), elle etiketli
çizelge yalnız karşılaştırma için `config\reference_movement_timeline.yaml`
olarak korunur. Zaman çizelgesi incelenmemiş sayıldığı için kural sonuçları
inceleme adayı olarak kalır, kesinti üretilmez. Elle etiketli eski davranış için
`--profile poomsae1_trimmed_manual` kullanılır.

Hareketler hiç duraksamadan birbirine bağlanıyorsa program, atlanan hareketi elin bittiği yükseklikten (alt blok, yumruk, yüz bloğu) ayırt etmeye çalışır;
yine de kaçabilir.

Paketteki kaydın eski ve yeni referans pozunda elle işaretlenmiş hareket sınırları aynıdır; yalnız poz bağı farklıdır.

### Faz etiketli video

İki kamerayı yan yana gösterir; her karede hareket adı ve Türkçe faz (Hazırlık,
Dönüş, Adım, Ağırlık aktarımı, Uygulama, Sabitleme) yazılır, altta renkli faz
zaman çizelgesi ve imleç bulunur. Fazlar yalnız zaman çizelgesindeki etiket
karelerinden gelir: her etiket bir sonrakine kadar sürer, sabitleme segment
sonuna kadar sürer. Ölçüm veya puan içermez.

```powershell
.\.venv312\Scripts\python.exe scripts\render_phase_video.py --timeline config\scoring\timelines\poomsae1_zed2i_refined_calibration_20261113_draft.yaml --poomsae config\scoring\poomsae\taegeuk_1_jang_v0_draft.yaml --camera zed_35151067=data\poomsae_1_zed2i_20260731_trimmed\videos\zed_35151067.avi --camera zed_37137479=data\poomsae_1_zed2i_20260731_trimmed\videos\zed_37137479.avi --run-id phase-video-YYYYMMDD-01
```

Çıktılar `outputs\<session_id>\runs\<run_id>\videos\` altına yazılır:
`poomsae_phases.mp4` (gerçek hız), `poomsae_phases_slow4x.mp4` (aynı kareler,
4 kat yavaş) ve `poomsae_phases_manifest.json` (faz aralıkları ve hash'ler). Var
olan run'ın üzerine yazılmaz.

## 3. Ek ölçümler: durma ve örtülen noktalar

### Bitişten sonra durma

Her koşu, sporcunun her bitişten sonra durup durmadığını iki kameranın piksel
hareketinden ölçer. Sonuç konsolda, inceleme ekranının teknik ayrıntılarında **Bitişten
sonra durma** başlığında ve `fixation_quality\image_hold.json` dosyasındadır. "Durdu"
demek için eller, ayaklar ve gövde iki kamerada birlikte en az 0,10 saniye yavaş
kalmalıdır. Sınırın yarısı ile bir buçuk katı arasında kalan sonuç "emin değil", ölçülemeyen bölüm
"görüntü yetersiz" yazılır; bu pay hareket yakalamayla ölçülen hatadır.
Düz renkli giysi hareketi gizleyebilir. Sınırlar uzman onaylı değildir; hata veya puan üretmez.

Eller tam durmadan yavaşlayıp yeniden hızlanıyorsa konsol ve inceleme ekranı o hareket için
"bitiş anı belirsiz" yazar ve bitişin olabileceği kareleri gösterir. O harekette bir hata ancak okunan
bütün bitişlerde görülüyorsa hata adayı olur; yalnız birinde görülüyorsa "sınırda" yazılır, videoda kontrol edin.

### Örtülen ayak ucu, çekilen el ve avuç yönü

Bir kamerada ayak ucu, kameraya yakın diğer ayağın arkasında kalıyorsa model o noktayı tahmin eder ve
yine yüksek güven yazar. Bu durumda ayak yönü kuralları (AS-02, AS-03, AG-02, AG-03, HZ-02) "ölçülemedi"
olur ve nedeni yazılır. Denetim kameraların yerini pozun kendi kalibrasyon dosyasından okur; dosya bulunamazsa
konsol uyarır ve raporda `toe_visibility` alanı `camera_positions_unknown` olur. Kural ayak ucunu en az iki
kameranın görmesini ister; hesaba göre iki kamerayı yükseltmek ya da ayırmak bu durumu gidermiyor.

Aynı denetim geri çekilen el için de yapılır: bilek ve yumruk bir kamerada gövdenin arkasında kalıyorsa çekilen
bileğin yeri (AM-06, MA-08, EM-06, JR-08) "ölçülemedi" olur. Yumruk gövdenin kenarından görünüyorsa ölçüm korunur.

Yumrukta parmak kökleri görüntüde birbirine çok yakın durabilir. Avuç dar ölçüldükçe avuç yönünün (JR-03) payı
büyür; 2,8 santimetrenin altında yön "ölçülemedi" olur, çünkü 1 santimetrelik nokta hatası onu tek başına 45° döndürebilir.

## 4. Elle konan işaretlerle karşılaştırma

### Otomatik sabitlemeleri gözden geçirme

İnceleme ekranındaki **Otomatik sabitleme incelemesi** bölümünde bütün hareket
kümeleri kronolojik gösterilir. El, ayak, pelvis ve gövde için güvenilir iki
kamera/3B poz kanıtı ile en az kısa bir ortak kararlılık aralığı bulunursa zaman
önerilir. Hareket yavaşladıysa ama bütün gerekli kanıt bulunmadıysa tamamlanma
adayı ve eksik kanıt ayrı gösterilir. Kayıt sonu, eksik eklem, yüksek reprojection
ve stride ile üretilmiş tekrar kareler sabitlenme kanıtı sayılmaz.

Elle yazılmış timeline yalnız ayrı bir **uyum karşılaştırması** olarak okunur;
otomatik işaretleri veya eşikleri belirlemez ve bu etiketlerin doğru olduğu
varsayılmaz. Otomatik adayın hareket kimliği de kesin olarak tanınmış sayılmaz.
Her adayı iki kamerada açıp kareyi değiştirerek **kabul et / seçtiğim kareyi
kaydet / sabitleme yok / belirsiz** kararlarından birini kaydedebilirsiniz.
Hareket kimliğini isteğe bağlı seçip sabitleme incelemesini JSON olarak indirin.
Bu JSON öneriyi değiştirmez; otomatik olarak bir doğrulanmış timeline veya puan
üretmez. Aynı raporda JSON tekrar yüklenebilir. Yerel tarayıcı kaydı geçici
olabileceğinden saklamak için JSON indirilmelidir.

Mevcut referans pose ve iki kamera videosuyla yeni, benzersiz bir inceleme koşusu:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$runId = "fixation-review-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
.\.venv312\Scripts\python.exe -m scripts.run_poomsae_scoring --profile poomsae1_trimmed --run-id $runId
if ($LASTEXITCODE -ne 0) { throw 'Poomsae inceleme koşusu başarısız oldu.' }
$review = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId\review\poomsae_scoring_review.html"
Write-Host "İnceleme sayfası: $((Resolve-Path $review).Path)"
```

Etiketsiz yeni bir pose için `scripts.build_poomsae_automatic_segmentation`
komutu `--reference-timeline` olmadan da JSON, kare-sinyali CSV ve isteğe bağlı
`--output-html` üretir. `--camera NAME=VIDEO` ile eklenecek tarayıcı uyumlu
MP4/WebM videoların kaynak pose ile kare sayısı ve FPS'i aynı olmalıdır.
Videolar verilirse hash'leri, HTML üretilmese de inceleme kaynak bağına yazılır.
Kamera kullanılmadığında inceleme ekranı kare numaralarını gösterir ancak
görüntüyle doğrulama yapılamaz. Çıktılar yeni run klasörüne yazılmalı;
komut var olan dosyanın üzerine yazmayı reddeder. Algoritmanın `confidence`
değeri kalibre edilmiş doğruluk olasılığı değildir.

### Bitiş anlarını kare şeridinde işaretlemek

Her Poomsae koşusu `fixation_quality\end_moment_strips.html` sayfasını üretir; inceleme
ekranında **Bitiş anlarını işaretle** bağlantısıyla açılır. Her hareket için vuran ya da
bloklayan elin yakın plan kareleri iki kamerada alt alta durur. Tekniğin bittiği ilk
kareyi tıklayın: el son yerine varmıştır, artık ilerlemez. Sağ/sol okla kare kare
ilerleyebilir, emin değilseniz Shift ile aralık seçebilirsiniz. Sayfa otomatik sonucu
göstermez. Kodunuzu yazıp **İşaretleri JSON indir** deyin; sonra farkları görün:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$run = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\KOSU_ADI"
$isaret = "$env:USERPROFILE\Downloads\bitis_anlari_KOD_tur-1.json"
.\.venv312\Scripts\python.exe -m scripts.build_fixation_quality_workspace --report "$run\json\automatic_segmentation_report.json" --end-moment-labels $isaret
```

Komut yeni bir klasör açar ve `quality_report.html` yolunu yazar. Artı fark, otomatik
bitişin işaretten geç olduğunu gösterir. Aynı kayıt yeniden analiz edilse de işaret
dosyası geçerli kalır. İşaretler insan okumasıdır; otomatik sonucu ve puanı değiştirmez.

### Bağımsız işaretleme, kanıt denetimi ve sürüm karşılaştırması

Ana inceleme sayfasında elle oluşturulmuş çizelge düğmeleri **Elle işaret**,
diğer çizelgeler **Çizelge etiketi** olarak gösterilir. İnceleme kaydı durumu
ayrıca belirtilir; etikette beyan edilen güven doğruluk yüzdesi değildir.
**Otomatik sabitlemeler** bağlantısı yeni dedektörün önerilerine gider.
Hareketten çıkış, ortak kararlı aralık ve bileşen zamanları ayrı açılabilir.

Otomatik rapordaki `fixation_timing_diagnostics`, ilk önerilen kararlı aralığı
ek hız yumuşatması olmadan tekrar kontrol eder. En az mevcut minimum süreyi
sağlayan ilk ortak aralık ve onay karesi raporlanır. Bu kontrol ilk aralığın
dışındaki daha geç bir düzeltmeyi benimsemez, asıl öneriyi otomatik değiştirmez.
Kaynak 3B pose önceden filtrelenmiş olabilir; kontrol bağımsız görüntü kanıtı
değildir. Eller için mutlak hız ve kalçaya göre hızın ölçülebilirliği ayrı
gösterilir. Kalça eksikken mutlak el hızı ortak sabitlemeyi onaylamaz.

Yeni Poomsae koşuları ayrıca `fixation_quality/` üretir. Ana inceleme ekranından
kanıt raporuna ve bağımsız işaretleme ekranına geçilebilir. `quality_report.html`
otomatik adayları ve kaynak ret nedenlerini gösterir. Bağımsız inceleyen kişi
doğrudan **`blind_annotation.html`** açmalıdır; bu dosya önceki timeline'ı,
otomatik adayları veya başka inceleyenin etiketlerini içermez.

Tamamlanma, kararlı duruş başlangıcı ve bitişi ayrı olaylardır. Emin olunmayan
an tek kareye zorlanmadan bir aralıkla işaretlenir. İnceleyen/sporcu/oturum kodu
girilir; incelenen kapsam ve tamamlanma beyanı kaydedilir. Tarayıcı destekliyorsa
görüntüden kare alma çözümlenen video karesinin zaman damgasını kullanır.
Her inceleyenin JSON'u ayrı indirilir. Başka inceleyen için **Yeni inceleme başlat**
kullanılır. İnceleyen kimliği ve bağımsızlık beyanı uygulama tarafından doğrulanmaz.

Tek inceleyen varsa **İşaretleme turu** alanıyla aynı kayıt farklı zamanlarda
`tur-1`, `tur-2` olarak yeniden işaretlenebilir. Her tur boş başlatılır; önceki
JSON yüklenmeden video yeniden incelenir. İnceleyen, sporcu ve oturum kodları
aynı kalır. Aynı kişinin turları `intra_rater_repeatability`, farklı kişilerin
incelemeleri `inter_rater_agreement` olarak raporlanır. İki tur iki uzman sayılmaz.
Tur başına ayrı tarayıcı kaydı ve JSON dosyası vardır. Sürüm 2 JSON tur kodunu
zorunlu kılar; eski sürüm 1 dosyalar `legacy-1` turuyla okunur.

Var olan kaynak-bağlı V1 raporuyla yeni bir kalite paketi üretmek için
`$sourceRunId` değerini kendi makinenizde daha önce tamamlanmış bir Poomsae
koşusunun kimliğiyle değiştirin (örneğin yukarıdaki komutun yazdığı `$runId`):

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$sourceRunId = '<tamamlanmış-poomsae-run-id>'
.\.venv312\Scripts\python.exe -m scripts.build_fixation_quality_workspace --report "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$sourceRunId\json\automatic_segmentation_report.json"
```

Komut benzersiz `$env:USERPROFILE\Desktop\tk3D\outputs\<session_id>\runs\fixation-quality-<id>\`
klasörünü ve içindeki HTML/JSON dosyalarının tam yollarını yazdırır. Eski run
değiştirilmez. `fixation_audit.json` kaynak kalite, kamera sayısı, reprojection,
ret bitleri, kaynak triangulation puanı, ortak gözlem/düşük hareket süreleri ve
varsa dışa aktarılmış 2B CSV'nin kamera bazlı ölçümlerini içerir. Bu CSV'deki
geçerlilik ve güven değerleri bağımsız görüntü kanıtı olarak yeniden onaylanmaz.

`fixation_sensitivity.json` aynı pose, hareket kümeleri, filtre ve kalite kapısı
üzerinde bekleme süresini %75/%100/%125 ve hareket eşiklerini %80/%100/%120
oranlarında deneyerek karar duyarlılığını gösterir. Geçersiz parametreler
atlanır ve ayrı listelenir. İnsan etiketleri bu deneye girmez; deney sayısı
bir doğruluk olasılığı, gözlenen kare aralığı da istatistiksel güven aralığı
değildir. Araç parametre seçmez veya runtime varsayılanını değiştirmez.

İndirilen JSON dosyaları sonraki çalıştırmada `--annotation 'C:\tam\yol\inceleyen-a.json'`
ile eklenir; her inceleyen için bu seçenek tekrarlanabilir. `--compare-report`
aynı videolara ve zaman tabanına sahip başka dedektör raporunu aynı işaretlerle
karşılaştırır. Bağımsız işaretlerin kimliği video hash'leri ve zaman tabanına
bağlıdır; farklı pose/dedektör sürümleriyle kullanılabilir. Pose hash'i ayrıca
denetim provenance'ında korunur.

`fixation_benchmark.json` olayları bire bir eşleştirir; fazladan ve kaçırılan
olaylar, precision/recall/F1, eşleşen olayların etiket aralığına kare/ms uzaklığı,
belirsiz bırakılan adaylar ve inceleyenler arası uyuşmazlıklar ayrı raporlanır.
Varsayılan 50/100/200 ms toleransları betimleyici deney ayarlarıdır; uzman onaylı
kabul sınırı değildir. İnceleme tamamlanmadıysa metrik üretilmez; insan JSON'u
yokken durum `awaiting_independent_annotations` olur. Otomatik etkinleştirme ve
puanlama onayı bu raporla verilmez.

İsteğe bağlı `--split-plan` JSON'u `schema_version: 1` ve `recordings` listesi
taşır. Her satır `recording_id`, `athlete_id`, `session_id`, `split` alanlarını
içerir; `split` değeri `development`, `validation` veya `test` olur. Aynı sporcu,
oturum veya kayıt farklı bölümlere taşındığında araç değerlendirmeyi reddeder.
Bu grupların ayrılması tek başına dış doğruluk kanıtı değildir.

## 5. Paketteki kaydı baştan işlemek ve ek çıktılar

### Yalnız 3B (741 kare)

Tam koşu GPU'da uzun sürebilir. Her seferinde benzersiz `run_id` kullanılır;
var olan bir run'ın üzerine yazılmaz.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$runId = "full-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-multiview `
  --session config\sessions\poomsae1_zed2i_trimmed.yaml `
  --stride 1 `
  --run-id $runId
$runPath = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId"
Write-Host "Tam koşu çıktısı: $((Resolve-Path $runPath).Path)"
```

Kalite kapısı başarısızsa tanısal dosyalar korunur, run `failed` olur ve önceki
başarılı `latest_run.json` değiştirilmez. `stride > 1` yalnız inference
örneklemesidir; çıktı zaman çizelgesi kaynak videonun süresini korur.

### 3B ve ardından kural analizi

Videodan 3B pose'u yeniden üretip ardından analiz etmek için:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$runId = "poomsae-full-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-poomsae --profile poomsae1_trimmed --process-video --run-id $runId
Write-Host "Poomsae tam çıktı: $((Resolve-Path "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId").Path)"
```

### Düzeltilmiş kalibrasyonla baştan işlemek

Seçilen kalibrasyonla 3B ve Poomsae analizi (`tk3d-multiview` de aynı `--calibration` seçeneğini kabul eder):

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$runId = "refined-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-poomsae --profile poomsae1_trimmed --process-video --run-id $runId `
  --calibration "outputs\poomsae_1_zed2i_20260731_trimmed\calibration\cameras_keypoint_refined_20261113.json"
Write-Host "Çıktı: $((Resolve-Path "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId").Path)"
```

### Sporcu sayfasının resimlerini başka kameradan almak

Resimler, olayın vücut noktalarını en iyi gören kameradan alınır. Başka kamera istiyorsanız:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$kosu = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\<run-id>"
.\.venv312\Scripts\python.exe scripts\build_athlete_page.py --run "$kosu" --picture-camera zed_37137479 --output "$kosu\review\sporcu_sonuc_kamera2.html"
```

## 6. Kural sınırlarının kaynağı

`config\scoring\technique_rules\taegeuk_1_technique_rules_v1.yaml` Taegeuk 1'in 95
kuralını kaynağı ve dayanağıyla tutar. 35 kural inceleme adayı üretebilir: 6'sı
kaynaktaki sayıyı (`limit`), 11'i açık hatayı (`detection`: yanlış ayak, el, yön
veya bölge gibi), 18'i kılavuzun −0,1 hata resmini (`picture`) denetler. Resimli
kural ancak ölçüm payıyla birlikte resimden de kötüyse aday gösterir. Yalnız değer
kötüyse sonuç "sınırda" olur. Resim kadar kötü değilse "uygun" demez, yalnız ölçümü
gösterir. Kaynakta toleransı olmayan
ya da uzman kararı bekleyen 32 kural yalnız ölçüm gösterir (`measure`); 12 kural bu
katmanda ölçülmez (`none`, nedeni yazılıdır). Öneri ve eğitim kaynakları aday üretemez. Hiçbir sonuç puan
veya kesinti taşımaz. Ölçüm paylarının çoğu mühendislik tahminidir; aşağıda sayılan birkaçı Vicon ile karşılaştırılarak ölçüldü.

Resimlerden okunan sınırlar elle yazılmaz. Çizimde işaretlenen noktalar
`config\scoring\technique_rules\guideline_picture_readings.yaml` dosyasındadır.
`src\poomsae_scoring\picture_readings.py` kuralın ölçüsünü çizimden hesaplar, okuma
payını dışa doğru ekler ve sporcunun lehine yuvarlar (üç bağımsız okuması olan AS-01
ayrıca yuvarlanmaz). Test, kataloğun sınırlarını bu noktalardan yeniden hesaplar;
doğru çizim bir sınırı geçerse dosya yüklenmez. Uzunluklar çizimle karşılaştırılırken
sporcunun kendi gövde boyuna (omuz–kalça) bölünür.

On altı kural ise yalnız **sapma** gösterebilir (`deviation`): kaynak doğru biçimi
tarif eder ama hatayı veya kesintiyi yazmaz. Sapma hata adayı değildir. Sınırı
kayıttan seçilmez, başka bir kaynaktan ya da geometriden gelir:

| Kural | Ne ölçer? | Sınır nereden geliyor? |
|---|---|---|
| SQ-10 | İki ayak yerleştikten sonra elin durmasına kadar geçen süre (en çok 0,20 sn); yerleşme 3, 4 ve 5 cm eşikle okunur, fark paya eklenir | Kukkiwon gösterisinde okunan 8 hareketteki en uzun fark (0,13 sn) ve iki okuma karesi |
| G-12 | Başın hazır duruşa göre aşağı eğimi (en çok 15°; göz ölçülmez) | Rahat bakış çizgisi (MIL-STD-1472D, ikincil kaynak) |
| AM-06, MA-08, EM-06, JR-08 | Çekilen bileğin kalça ekleminden öne uzaklığı (en çok 8 cm) | Leğenin ön noktasının kalça eklemine uzaklığı (Hara ve ark. 2016) ve pay |
| HZ-03, AS-04, AG-09 | Düz durması gereken diz (en az 160°) | Kılavuzun bükülü diz resmi (AC-06) |
| HZ-06 | Hazır duruşta bilek (en çok 35°) | Kılavuzun bükük bilek resmi (JR-06) |
| AS-02, AG-02 | Ön ayağın yönü (45° içe ile 50° dışa arası) | Kılavuzun dönük ayak resimleri (HZ-02) |
| MA-03 | Blok yapan elin orta çizgiye uzaklığı | Kılavuzun orta çizgi dışındaki yumruk resimleri (JR-05) |
| AC-11 | Tekmede gövde eğimi (en çok 30°) | Kılavuzun eğik gövde resmi (AG-06) |
| JR-03, AC-07 | Avucun yönü (en çok 45°); tekmeden sonra dizin bükülmesi (en çok 90°) | Geometri: aşağı ile yanın ortası; dik açı |

Değer sınırı geçer ama ölçüm payı yetmezse sonuç "sınırda" olur. Değer sınırın
içindeyse pay ne kadar geniş olursa olsun yalnız ölçüm gösterilir. Bu, resimli
kurallarda da geçerlidir.

Dirsek açısı (MA-05, AM-04: ±18°), çekilen bilek (±8 cm), dirsek yüksekliği (MA-07: ±4 cm) ve diz–ayak ucu (AG-08: ±6 cm) payları
Vicon ile karşılaştırılarak ölçüldü: 9 kişi, iki kamera, günlük hareketler; taekwondo duruşu ölçülmedi. MA-05 bu payla "uygun" diyemez, yalnız
72° altını ve 138° üstünü aday gösterir. Sistem çekilen bileği yaklaşık 5 cm geride okur; "açık sapma yok" yazması yumruğun belde olduğunu
göstermez. Bu farklar değerden çıkarılmaz.

`tests\test_rule_error_coverage.py` kuralları yapay veride sınar. Kaynaklara göre
düzeltilmiş ideal sporcuda (`tests\ideal_athlete.py`) hiçbir kural uyarmamalıdır. Uyarı
verebilen 51 kuralın her biri, kendi hatası eklendiğinde onu bulmalıdır; listesi eksik
kalırsa test başarısız olur. İki taraflı sınırların öbür tarafı da, bedenin yapabileceği bir
hatayla ayrıca denenir. Bu denemede hiç hata gösteremediği görülen iki sınır kaldırıldı:
MA-06 artık yalnız ölçer, EM-03 yalnız fazla uzak bileği denetler. AM-03'ün alçak tarafı en
çok "sınırda" olur. Bu kuralların ölçüm payı, her eklemin 1 cm (tekmede 2 cm)
yanlış yerde olmasını karşılamalıdır. Bunlar kural testidir, gerçek kayıtta doğruluk
kanıtı değildir.

Normal analizin **tek kural katmanı** budur; `technique_rule_catalogue` profilde
zorunludur. v2 profili yalnız ölçüm sağlar (sınırsız ve adaysız). Yön referansının kalite
ayarları `config\scoring\engineering\athlete_direction_reference_v1.yaml` dosyasındadır.
Eski teknik teşhis (v3), hareket/duruş kimliği, teknik uygunluk ve kaynak-bağlı kesinti
katmanları 21 Aralık 2026'da kaldırıldı. Eski profillerdeki `accuracy_diagnostic_profile`
satırı yeni ayar dosyasıyla değiştirilerek okunur. Çıktılar koşu klasöründedir:

| Çıktı | İçerik |
|---|---|
| `json\technique_rules_report.json` | Her kuralın değeri, payı, durumu, kaynağı ve birleştirilmiş adaylar |
| `csv\technique_rules.csv` | Aynı sonuçların tablo hâli |
| `csv\form_findings.csv` | Atlanan, tekrarlanan, öbür elle ya da tekmesiz yapılan hareketler |
| `review\technique_rules\M01.png` … | Teknik bitiş karesinde kameraların kendi 2B noktaları ve kural sonuçları |
| `review\poomsae_scoring_review.html` | Hata adayları, sapmalar ve gözle bakılacaklar (Doğru/Yanlış/Belirsiz), hareket hareket bütün sonuçlar ve kaynak kodları |
| `review\sporcu_sonuc.html` | Sporcu için sade sayfa: hareket hareket sonuç, nerede ne görüldü, doğrusu, videodaki an |
| `json\decision_evidence_events.json` | Video ve inceleme ekranındaki olaylar: aynı kökten gelenler tek olay, sınırdaki sonuçlar hareket başına tek kart |
| `videos\poomsae_scoring_annotated.mp4` | Hata adayı (kırmızı), sapma (turuncu) ve "Gözle bakın" (mavi) kartları olan iki kameralı video; kartı olan her hareketin bitişinde bir kez durur |

Bir aday için ölçüm aralığının tamamı sınırın dışında olmalıdır; aralık sınırla
kesişirse sonuç "sınırda" olur. Aynı hareketteki aynı kökten gelen adaylar
birleşir. Beklenen ayak önde değilse ön/arka ayağa bağlı ölçümler durur.

Ayak boyu kuralları (HZ-01, AS-01, AS-05, AG-01, AG-05) için sporcunun ayak boyunu profildeki
`athlete_foot_length_m` alanına metre olarak yazın: cetvelle ölçülen tek değer
(`0.265`) ya da ayakkabı numarasından bulunan, pay bırakılmış bir aralık
(`[0.26, 0.28]`). Aralıkta bu kurallar yalnız aralığın tamamı aynı sonucu verirse
karar verir. Sporcu değişince değeri de değiştirin; bilinmiyorsa `null` yazın, o zaman yalnız
santimetre gösterilir. Ayak boyu iskeletten alınmaz: gerçek kayıtta yöne göre 21-29 cm
değişti. AS-01, iskeletin parmak ve topuk payı birbirini götürsün diye iki ayağın
başparmakları arasını ölçer (boşluk + ön ayak; doğrusu 2 ayak boyu). Sınırları
(1,29-3,07) kaynakta yazmaz, kılavuzun hata resimlerinden okundu.

## 7. Kural kataloğu PDF'i ve uzman formu

`scripts\build_rule_catalogue_pdf.py` iki PDF üretir: kurallar, kararlar, kaynaklar
ve sistemin sonuçlarıyla **tam katalog**; yalnız işaretsiz resimler ve sorularla
**uzman formu**. Kurallar doğrudan katalogdan ve `PoomsaeSpec`ten okunur; açıklama
metinleri `config\scoring\technique_rules\taegeuk_1_document_text.yaml` dosyasındadır.
Metin katalogla uyuşmazsa betik durur. Onay gereken bir karar ya da projenin kendi
koyduğu bir sınır (sapma kuralları gibi) formda sorulmamışsa da durur. Bu sınırlar
sorulurken sistemin sayısı yazılmaz. Form, sistemin sonuçlarını okumadan üretilir;
uzmana önce yalnız form gönderilmelidir. `--output-form-videos` aynı klasöre formdaki
adlarla `Kamera_1.mp4` ve `Kamera_2.mp4` yazar: bütün kareler korunur, köşede yalnız
kamera adı ve formdaki resimlerle aynı süre yazar. Formda ve videolarda sporcunun yüzü
göründüğü için paylaşmadan önce izin alın.

`--output-rule-check`, hakemin kuralları tek tek kontrol edeceği **kural formunu** yazar.
Formda yalnız sistemin ölçtüğü kurallar var (ses, ağırlık gibi ölçülemeyenler yok). Her
bölüm hareketin nasıl yapıldığını anlatır. Duruşlarda kuşbakışı ayak şeması (arka ayağın
açısı yayla); yumruk, alt blok, içe orta blok, yüz bloğu ve ön tekmede önden ve yandan
şematik çizim; sıra bölümünde 18 hareketin planı vardır. Hepsi betikte, yazılı ölçülerden
çizilir; kılavuzun resimleri kopyalanmaz. Her kuralda
doğrusu, hatası, kaynağa göre kaç puan kesildiği, sistemin neyi ölçtüğü ve kodun kullandığı
sınır yazar. Hakem her kuralda üç şeyi ayrı işaretler: kural doğru mu, kesinti ne olmalı (yok,
−0,1, −0,3, diğer) ve sınır uygun mu (değilse doğru sayı). Açık hata arayan kurallarda gerçek bir eşik varsa (ör. bakış
yönünde 45°, arka topukta 5 cm) o da sorulur. Kaynağın sınır vermediği kurallarda
hakeme bir hata sınırı gerekip gerekmediği, sistemin biriminde (cm, °, %, sn) sorulur. Sistemin
ölçüsü kuraldaki ölçüden farklıysa (ör. AS-01'de toplam uzunluk yerine iki ayak ucu arası) kartta
bir **Dikkat** satırı doğru duruştaki karşılığı söyler. Başta terimler sözlüğü, sıra bölümünde 18
hareketin yön, duruş, teknik ve el tablosu vardır. Hakemin dili
`config\scoring\technique_rules\taegeuk_1_referee_text.yaml` dosyasındadır; ölçülen bir
kural orada yoksa betik durur. Kesintiler güncel WT kuralına göredir. Formda bir kaydın
sonucu yoktur, ama sınırları gösterdiği için hakeme değerlendirme formundan **sonra**
verilir. Her çıktı ayrı istenebilir; yalnız bu form için başka girdi gerekmez:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv312\Scripts\python.exe scripts\build_rule_catalogue_pdf.py --output-rule-check "output\pdf\taegeuk1_kural_formu_hakem_$stamp.pdf"
Write-Host "Kural formu: $((Resolve-Path "output\pdf\taegeuk1_kural_formu_hakem_$stamp.pdf").Path)"
```

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe -m pip install -e ".[docs]" -c constraints.txt
$runId = '<tamamlanmış-poomsae-run-id>'
$data = 'data\poomsae_1_zed2i_20260731_trimmed'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv312\Scripts\python.exe scripts\build_rule_catalogue_pdf.py `
  --technique-rules "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId\json\technique_rules_report.json" `
  --camera "zed_35151067=$data\videos\zed_35151067.avi" `
  --camera "zed_37137479=$data\videos\zed_37137479.avi" `
  --keypoints-2d "$data\reference\csv\vitpose_keypoints_2d_flat.csv" `
  --output-catalogue "output\pdf\taegeuk1_kural_katalogu_$stamp.pdf" `
  --output-form "output\uzman_paketi_$stamp\taegeuk1_uzman_formu.pdf" `
  --output-form-videos "output\uzman_paketi_$stamp"
Write-Host "Uzman paketi: $((Resolve-Path "output\uzman_paketi_$stamp").Path)"
```

## 8. Dönen uzman formunu karşılaştırma

`scripts\compare_expert_form.py`, 4. sürüm uzman formunun yanıtlarını önceden sabitlenmiş koşunun
kural sonuçlarıyla karşılaştırır. Ölçüt, eşleme tablosu ve hedef sayılar form dönmeden yazıldı:
`config\scoring\technique_rules\taegeuk_1_expert_form_comparison.yaml`. Puan vermez, kural değiştirmez;
yalnız öneri listesi çıkarır. **Bu dosyalar, doldurulmuş form geri gelmeden uzmana gösterilmez.**

`template` boş yanıt dosyasını (`yanit_bos.yaml`), okunur ölçüt ve eşlemeyi, bir de kural listesini yazar.
Kâğıttaki yanıtı aynen geçirin; serbest metindeki hatanın kuralını siz seçin, emin değilseniz `belirsiz`
yazın. Yanıtlar kişisel veridir: araç yalnız `outputs\` altını kabul eder ve ad yerine kod ister. Uydurma
yanıtla deneme:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$klasor = "outputs\uzman_karsilastirma\$stamp"
.\.venv312\Scripts\python.exe scripts\compare_expert_form.py template --sample --output "$klasor"
.\.venv312\Scripts\python.exe scripts\compare_expert_form.py compare --answers "$klasor\yanit_ornek.yaml" --output "$($klasor)_ornek_rapor"
Write-Host "Rapor: $((Resolve-Path "$($klasor)_ornek_rapor\karsilastirma.md").Path)"
```

Gerçek formda `yanit_bos.yaml` dosyasını doldurup `--answers` ile o dosyayı verin.

## 9. Kılavuz resimlerinin kör ikinci okuması

Resimli kuralların sınırları, 2014 kılavuzundaki hata resimlerine işaretlenen
noktalardan hesaplanır (`guideline_picture_readings.yaml`). Bu noktaları bir kişi
okudu. `scripts\picture_second_reading.py` aynı resimleri ikinci bir kişiye, ilk
okumayı göstermeden yeniden okutur.

- **`page`:** tek dosyalık bir işaretleme sayfası (`ikinci_okuma.html`) üretir. Sayfada
  yalnız kılavuz resmi, işaretlenecek noktaların sırası ve tarifi var; ilk okumanın
  koordinatı, değeri ya da sınırı yok. Tarifler
  `config\scoring\technique_rules\picture_second_reading.yaml` dosyasında. Okuyan
  kişi sayfayı tarayıcıda açar, noktaları tıklar ve yanıtları bir JSON dosyası olarak
  indirir. Yanıtlar o tarayıcıda kendiliğinden saklanır.
- **`compare`:** yanıtları ilk okumanın yanına koyar. Her resim için iki değeri, her
  kural için iki okumanın verdiği sınırı, farkı (adım olarak) ve doğru çizimin
  sınırların içinde kalıp kalmadığını yazar. Hiçbir sınırı değiştirmez.

Elle bulunmuş değerleri olan AS-01 ve AG-05 işaretlenemez; raporda ayrıca yazılır.
İkinci okumayı, ilk okumayı ve kataloğun 3.11 bölümünü görmemiş biri yapmalıdır.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv312\Scripts\python.exe scripts\picture_second_reading.py page --output "output\ikinci_okuma_$stamp"
Write-Host "İşaretleme sayfası: $((Resolve-Path "output\ikinci_okuma_$stamp\ikinci_okuma.html").Path)"
```

Yanıt dosyası gelince:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv312\Scripts\python.exe scripts\picture_second_reading.py compare --answers "<indirilen-json-yolu>" --output "outputs\picture_second_reading\$stamp"
Write-Host "Rapor: $((Resolve-Path "outputs\picture_second_reading\$stamp\karsilastirma.md").Path)"
```

## 10. Otomatik bölütleme tezgahı

Poomsae tanımındaki tüm hareketleri, olay kareleri yapı gereği bilinen sentetik bir
sporcuyla 10 senaryoda (temiz form, gürültü, veri kaybı, kayıt başında rastgele
hareket, uzun duraklama, duraklamasız akış, tempo değişimi, yarıda kesilen kayıt, atlanan
M05, atlanan M13)
çalıştırıp otomatik sınırları gerçek karelerle karşılaştırır. Sentetik veridir;
gerçek kayıt doğruluğu iddiası değildir.

```powershell
.\.venv312\Scripts\python.exe scripts\benchmark_automatic_segmentation.py --poomsae-spec config\scoring\poomsae\taegeuk_1_jang_v0_draft.yaml --output outputs\benchmarks\segmentation-YYYYMMDD-01.json
```

## 11. Zamanlamayı hareket yakalamayla sınamak

Vuruşun bitiş anı ve bitişten sonraki durma, optik hareket yakalaması olan bir kayıtta
bağımsız olarak denetlenebilir. MADS karate kayıtları yerelde kuruluysa (`scripts/setup_mads_test.py`),
kayıt önce her kare işlenerek 3B'ye çevrilir, sonra karşılaştırılır:

```powershell
.\.venv312\Scripts\python.exe -m scripts.run_vitpose_multiview_3d --session data\mads_test\local\sessions\mads_kata_f3.yaml --run-id <benzersiz-id> --allow-low-quality-output
```

```powershell
.\.venv312\Scripts\python.exe scripts\validate_motion_timing.py --session data\mads_test\local\sessions\mads_kata_f3.yaml --run-id <benzersiz-id> --output outputs\validation\<benzersiz-id>.json
```

`--session` birden çok kez verilebilir. Video ile hareket yakalama arasındaki zaman farkı dizlerden okunur;
bu yüzden ellerdeki bir gecikme bu farkın içinde gizlenemez. Araç eklem yerlerini ve açıları sınamaz: bu veri
setinde eklem noktaları vücudun birkaç santim dışındadır. Sonuç 30 kare/sn'lik üç kameralı karate kaydına
aittir; ZED kaydının doğruluğu ya da puanlama onayı değildir.

## 12. Kural sonuçlarının ölçüm gürültüsüne duyarlılığı

`scripts\analyze_rule_stability.py`, analiz edilmiş bir kaydın kural sonuçlarının
2B nokta hatasına ne kadar dayanıklı olduğunu ölçer. Ham ViTPose 2B noktalarına aynı
kayıttan ölçülen gürültü eklenir. Gürültünün özellikleri şunlardır:

- **büyüklük:** nokta grubuna ve model güven aralığına göre ayrı ayrı alınır;
- **zaman:** sapma kısa süre aynı yönde devam eder, tek karede kalmaz;
- **birlikte kayma:** yakın noktalar, örneğin bir elin noktaları, birlikte kayar.

Ardından 3B koşunun hattı aynen yeniden çalışır: 2B düzeltme, triangülasyon, ZED
derinlik birleştirme, BODY-17 iyileştirmesi, güvenilirlik süzgeci ve yumuşatma. Kural
koşusunun zinciri de yeniden çalışır: otomatik bölütleme, yön referansı ve kurallar.

**Gürültü kaynağı.** Gürültünün büyüklüğü iki kameranın birbirini tutmamasından ve
2B düzeltmenin kaldırdığı titremeden tahmin edilir. Kalibrasyon hatası da bu tahmine
girer; bu yüzden tahmin temkinlidir.

**Ön doğrulama.** Gürültüsüz tekrar, resmî 3B koşuyu ve kural koşusunu yeniden
üretmezse betik durur. Kural durumları birebir aynı olmalı, ölçüm değerleri ve
noktalar ise 1 mikrometre içinde kalmalıdır.

**Derinlik önbelleği.** ZED derinliği SVO dosyalarından bir kez (GPU ile) okunur. Her
eklemin çevresindeki derinlik penceresi diske yazılır. Sonraki koşular
`--depth-cache` ile bu önbelleği kullanır.

**Koşturma.** Betik düşük öncelikle ve tek iş parçacıklı BLAS ile çalışır. Her deneme
yaklaşık 3,5 dakika sürer.

Sonuç iki biçimde verilir:

- **Sabit zaman çizelgesi:** kural koşusunun bölütleri olduğu gibi kullanılır.
- **Yeniden bölütleme:** bölütler gürültülü pozdan yeniden bulunur.

Her sonuç için şunlar raporlanır: durumun korunma oranı, durum dağılımı, değerin
5.–95. yüzdelikleri, aday ve sapma olaylarının görülme oranı ve sabitleme karesinin
kayması.

Bu bir duyarlılık ölçümüdür, doğruluk değildir. Kararlı bir sonuç da yanlış olabilir.
Gürültü gerçek veriye eklendiği için denemelerdeki toplam hata gerçek hatadan
büyüktür. Bu yüzden eşik tabanlı zaman ölçüleri (örneğin SQ-10'un 4 cm yerleşme eşiği)
sistematik olarak kayabilir. `--noise-scale 0.5` ile yarım gürültüyle karşılaştırın.
SQ-10'un yerleşme anı bu nedenle 1 cm sıkı ve gevşek eşikle de okunur; okumalar
arasındaki fark paya eklenir.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$cache = 'outputs\poomsae_1_zed2i_20260731_trimmed\runs\<önceki-kararlılık-run-id>\depth_cache'
.\.venv312\Scripts\python.exe scripts\analyze_rule_stability.py --run-id rule-stability-YYYYMMDD-01 --replicates 100 --workers 5 --depth-cache $cache
Write-Host "Çıktı: $((Resolve-Path 'outputs\poomsae_1_zed2i_20260731_trimmed\runs\rule-stability-YYYYMMDD-01').Path)"
```

`--depth-cache` verilmezse önbellek bu koşunun `depth_cache\` klasörüne yazılır
(yaklaşık 630 MB). Varsayılan 3B koşusu `restore-refined-calibration-20261113-01`dir. Kural
koşusu verilmezse aynı pozdan üretilmiş, güncel kural kataloğunu kullanan en yeni tamamlanmış koşu
kendiliğinden seçilir ve adı yazılır; böyle bir koşu yoksa betik durur. `--rules-run` ile kuralları farklı,
eski bir koşu verilirse betik uyarır ve bunu özet dosyadaki `rule_catalogue` alanına yazar. Çıktılar şunlardır:

- `json\replay_verification.json`
- `json\noise_model.json`
- `json\rule_stability_summary.json`
- `csv\rule_stability.csv`
- `replicates\rNNN.json`: denemeler tek tek

**Yeniden okuma (`--reframed`).** Yapay gürültü eklemek yerine model aynı videoyu altı değişik çerçeveyle yeniden
okur: kişinin çevresindeki kırpma biraz büyütülür, küçültülür, kaydırılır ya da döndürülür. Sporcu değişmediği için
noktalardaki her oynama modelin kendi hatasıdır. Araç önce ilk 30 karede değişmemiş çerçevenin koşunun noktalarını
aynen verdiğini denetler. Özet dosyadaki `allowance_check`, kural değerlerinden hangilerinin kendi ölçüm payından
fazla oynadığını listeler. Bütün çerçevelerde aynı olan hata bu yolla görülmez.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
$runs = 'outputs\poomsae_1_zed2i_20260731_trimmed\runs'
.\.venv312\Scripts\python.exe scripts\analyze_rule_stability.py --reframed --run-id reframed-YYYYMMDD-01 --rules-run "$runs\<kural-run-id>" --depth-cache "$runs\<önceki-kararlılık-run-id>\depth_cache"
Write-Host "Çıktı: $((Resolve-Path "$runs\reframed-YYYYMMDD-01").Path)"
```

Okumalar koşunun `readings\` klasörüne yazılır; sonraki koşuda `--readings` ile yeniden kullanılırsa GPU adımı atlanır.
741 karelik iki kameralı kayıt, bilgisayarda testler de çalışırken 45 dakika sürdü.

## 13. Saklanan yapay kural sonuçlarını yenilemek

`tests\test_scoring_chain.py` yapay bir sporcunun 502 kural sonucunu saklanan iki dosyayla (60 ve 30 kare)
karşılaştırır. Bir kuralı ya da hareket bulmayı bilerek değiştirdiyseniz dosyaları yeniden yazın ve farkı
Git'te okuyun. Bu, gerçek kayıttaki 502 satıra bakmanın yerine geçmez:

```powershell
.\.venv312\Scripts\python.exe -m tests.test_scoring_chain
```
