# TK3D

TK3D, birkaç kameradan çekilen tekvando videosundan sporcunun üç boyutlu pozunu (133 nokta) çıkarır, Taegeuk 1 Jang'ın 18 hareketini bulur ve
kaynaklı teknik kurallarla ölçer. Sonuç; işaretli bir video, bir inceleme ekranı ve sporcu için sade bir sayfadır. Windows'ta çalışan bir araştırma
uygulamasıdır.

**Ne yapmaz:** Resmî ya da hakem onaylı poomsae puanı vermez; toplam puan her zaman boş kalır. Bulduğu şeyler "hata adayı"dır: kuralların sınırlarını
henüz bir uzman onaylamadı, son sözü videoya bakan insan söyler. Dört telefonla gerçek bir kayıt henüz denenmedi. Eklem yerleri dış ölçümle yalnız
günlük hareketlerde karşılaştırıldı; tekme ve yumruktaki hata ölçülmedi.

| Elinizde ne var? | Nereden başlamalı |
| --- | --- |
| Telefonlar (en az iki, önerilen dört) | [1. Telefonla çekim ve analiz](#1-telefonla-çekim-ve-analiz); bilgisayar için önce [2. Kurulum](#2-kurulum) |
| Hazır 3B dosya (paylaşım paketindeki kayıt) | [2. Kurulum](#2-kurulum), sonra [3. Hazır 3B dosyayla analiz](#3-hazır-3b-dosyayla-analiz) |
| İki ZED 2i kamera ya da SVO2 kaydı | [2. Kurulum](#2-kurulum), sonra [6. ZED 2i kaydı](#6-zed-2i-kaydı) |
| Bitmiş bir analiz | [4. Sonuç dosyaları](#4-sonuç-dosyaları) ve [5. Kurallar ne söyler](#5-kurallar-ne-söyler) |

Denetim, sınama ve uzman formu araçları [Araştırma komutları](docs/ARASTIRMA_KOMUTLARI.md) belgesindedir; analiz için gerekmez.

Videolarda gerçek kişiler görünür. Video, model, sanal ortam ve `outputs/` içeriğini Git'e ya da internete koymayın; başka birini çekiyorsanız iznini alın.

## 1. Telefonla çekim ve analiz

`scripts/align_cameras.py` bir klasördeki telefon videolarından başlama farklarını, lensleri, telefonların yerini ve yer düzlemini kendisi
bulur, kaydın poomsae kısmını ayırır ve bütün telefonlardan aynı anda başlayan videolar yazar. Oturum dosyası yazmak ya da elle düzeltme
yapmak gerekmez; yalnız klasör ve tahtanın ölçülen kare kenarı verilir.

### 1.1 Çekimden önce

**Tahta.** A1 kâğıda **%100 ölçekle, mat** bastırılır, sert ve düz bir levhaya kırışıksız yapıştırılır. Baskıdan sonra 10 kareyi metreyle ölçüp
10'a bölün; komuta bu ölçü yazılır:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe scripts\make_calibration_board.py --output outputs\tahta\tk3d_tahta_A1.pdf
```

**Telefon ayarları.** Program bir telefonun kayıt boyunca aynı mercekle ve hiç kıpırdamadan çektiğini varsayar. Aşağıdakilerin
çoğunu sonradan düzeltemez; hepsini fark edeceği de kesin değildir. Menü adları modele göre değişir.

| Ayar | Seçim | Neden |
|---|---|---|
| Mercek | Arka ana kamera, **1x**; yakınlaştırma yok. Otomatik mercek değiştirme ve makro kapalı (iPhone'da "Kamerayı Kilitle" benzeri ayar açık) | Tahta yaklaşınca mercek değişirse lens yanlış ölçülür |
| Sabitleme | Video sabitleme, "aksiyon" ve "gelişmiş sabitleme" kapalı; otomatik kadraj kapalı; telefon sehpada | Sabitleme görüntüyü kare kare kaydırır |
| HDR | HDR ve Dolby Vision kapalı | Program renkleri dönüştürmez, görüntü soluk okunur; poza etkisi ölçülmedi |
| Odak ve pozlama | Sporcunun duracağı yere basılı tutup kilitleyin (AE/AF kilidi); sonra ekrana dokunmayın | Odak değişince lens ölçüsü de değişir |
| Çözünürlük | Dördünde de **1080p**; 4K değil | 3B adımının piksel sınırları her telefonun odağına göre ayarlanır, farklı telefonlar karışabilir. 4K çok yer ve süre ister, 4K kayıtla denenmedi |
| Kare hızı | Dördü de destekliyorsa **1080p 60**; biri bile desteklemiyorsa **hepsi 1080p 30**. "Otomatik FPS" kapalı, ağır çekim yok | 30 karede hareketlerin bitiş anı ve bazı uyarılar daha az güvenilir. Karışık çekilirse analiz en yavaş telefonun hızına iner |
| Yön | **Yatay** | Sporcu yana adım atınca kadrajda kalır |
| Işık | Aydınlık salon ya da gündüz; ışık yukarıdan gelsin, hiçbir telefon doğrudan pencereye bakmasın | Az ışıkta hızlı el ve ayak bulanık çıkar |
| Kesinti | Uçak modu, rahatsız etme açık; pil dolu; en az 5 GB boş yer | Arama ya da dolan bellek kaydı keser |

- **Telefonların yeri:** Sporcunun hareket edeceği alanın ortasını yere işaretleyin ve dört telefonu bu alanın **dört köşesine** koyun. Sporcu hazır
  duruşunda ilk yönüne bakarken ikisi önünde sağ ve sol çaprazda, ikisi arkasında sağ ve sol çaprazda (45°) kalsın. Hepsi ortaya baksın.
  - Ortadan uzaklık **5-5,5 metre**, komşu telefonlar arası yaklaşık 7-8 metre, yükseklik 1,4-1,6 metredir (hesap; telefona göre değişir).
  - Sporcu gideceği en uç yerlere yürüsün: her telefonda başının üstü ve ayaklarının altı boş kalmalı. Kalmıyorsa telefonu uzaklaştırın;
    0,5x merceğe geçmeyin.
  - Yer dar diye telefonları yan yana öne dizmeyin: çekilen el gövdenin arkasında kalır.
  - Bu yerleşim yapay sporcuyla seçildi: 18 hareketin bitişinde gövde ve ayak noktalarının %99'u en az iki telefondan ölçülebiliyor, öne dizilince %93'ü.
    Gerçek kayıtla denenmedi.
- **Bir ayarı bulamazsanız:** Telefonu sehpada ve 1x'te bırakıp o ayar olmadan devam edin, hangi telefonda ne eksik not edin. Kısa bir video çekip tahtayı
  yaklaştırıp uzaklaştırın: görüntü birden sıçrıyor ya da kenarlar dalgalanıyorsa mercek değişiyor veya sabitleme açıktır. O telefon yerine başka telefon
  kullanın. 60 kare seçeneği yoksa dördünü de 30'a alın.
- **Önce deneme:** Aynı sırayla kısa bir kayıt yapın, poomsae'nin yalnız ilk birkaç hareketi yeter. Dört telefonda tahta adımları tam yapılınca kayıt
  yaklaşık 6-8 dakika sürer (tahmin). Komut bu kaydı kabul etmeden tam poomsae'yi çekmeyin. Her kayıtta el kaldırma ve tahta yeniden gösterilir.

### 1.2 Çekim

Çekim, her telefonda tek ve kesintisiz kayıttır; telefonlar sabit durur:

1. Bütün telefonları kayda alın; telefonları başlatan kişi sporcu değilse hemen kadrajdan çıksın. Bir telefonun arkasında durmak yetmez, karşı köşedeki
   telefon orayı görür. İlk dakikada görüntüde yalnız sporcu olsun, tahtayı da o tutsun: program her telefonda tek kişiyi izler ve ikinci kişiyi
   seçebilir. İlk dakikadan sonra bir yardımcı tahtayı tutabilir; tahta kalkınca o da kadrajdan çıkar. Sporcu ortada, elinde tahta yokken bir kolunu
   **yana açarak** hızla başının üstüne kaldırıp indirsin; önden kaldırılan eli gövde arkadaki bir telefondan yolun yarısında saklar. El, ilk telefon
   başladıktan sonraki bir dakika içinde ve son telefon da kayda girdikten sonra kalkmalıdır. Daha geç kaldıysa yeniden çekmeden
   `--window 0 120` ile deneyin; program her videonun yalnız bu saniyelerinde el kaldırma arar.
2. Tahtayı her telefona yakından 15-20 farklı eğimde gösterin. Yakın, tahtanın görüntünün yarısından çoğunu kapladığı uzaklıktır (yaklaşık
   1-1,5 metre); bulanık çıkıyorsa biraz uzaklaşın, odağa dokunmayın.
3. Alanın ortasında durup tahtayı komşu iki telefonun **arasına dönük** tutun; ikisi de onu yaklaşık 45° eğik görür. Her çift için tahtayı biraz
   kaydırarak ve eğerek 8-10 yerde 2 saniye sabit tutun. Sırayla dört çift vardır: ön, sağ, arka, sol. Karşılıklı köşelerdeki telefonlar tahtanın
   aynı yüzünü göremez, görmeleri de gerekmez. Tahtayı tutan kişi arkasında dursun, telefonla tahta arasına girmesin.
4. Tahtayı yerde, ortada ve çevresinde 3 ayrı yere (araları en az yarım metre) 5'er saniye bırakıp yanından çekilin. Dört telefonun da görmesi iyidir;
   her yerde en az iki telefon görmelidir. Sonra tahtayı bütün telefonların görüşünden çıkarın.
5. Sporcu hazır duruşunda 3 saniye hiç kıpırdamadan durur, poomsae'yi yapar, bitişte yine 3 saniye durur. Program poomsae'nin başını ve
   sonunu bu iki duruştan bulur; bütün telefonlar sporcuyu baştan ayağa görmelidir. Kayıtları ancak **son duruştan sonra** durdurun. Tahta
   kaldırıldıktan sonra telefonlara dokunmayın.

Videoların **asıl dosyalarını** USB kablosuyla ya da dosya olarak aktarın. WhatsApp'tan geçen, düzenlenen veya başka biçime çevrilen
videonun içindeki kare zamanları bozulabilir. Her telefonun videosunu aynı klasöre koyun; dosya adı kamera adı olur. Klasörde telefon başına
yalnız bir dosya bulunsun; bölünmüş kayıt birleştirilmez, komut kopya ve bölünmüş videoyu baştan reddeder.

### 1.3 Tek komut

`--square-size-m`, baskıdan ölçtüğünüz kare kenarıdır. 7,5 cm kareli tahta için:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\python.exe scripts\align_cameras.py --videos "<video klasörü>" --square-size-m 0.075
```

**Süre ve disk (tahmin; dört telefonla ölçülmedi).** RTX 4060 dizüstünde, 7 dakikalık kayıt ve 45 saniyelik poomsae için hizalama, 3B ve kurallar birlikte:

| Dört telefon | Toplam süre | Poomsae'nin bir dakikası için kesilmiş video | Komutun istediği boş yer |
|---|---|---|---|
| 1080p 30 | yaklaşık 2 saat | 7 GB | 23 GB |
| 1080p 60 | yaklaşık 2,5 saat | 13 GB | 41 GB |

Komut başta yaklaşık süreyi, bir dakikalık poomsae için gereken yeri ve boş yeri yazar. Boş yer yetmezse videoları yazmadan durur; yeniden
çekmek gerekmez.

**Komut bitince iki şeye bakın.** Yazdığı telefon yüksekliklerini ve aralarındaki mesafeyi mezurayla karşılaştırın: kare ölçüsünün yanlış
girildiğini program anlayamaz. Poomsae'nin başlangıç ve bitiş saniyelerine de bakın: sporcu poomsae'den önce iki kez kıpırdamadan durmuş ve
alfabetik ilk iki telefondan biri poomsae ortasında kapanmışsa komut yanlış bölümü seçebilir. Yanlış yerden kesildiyse saniyeleri
`--performance BAŞLANGIÇ BİTİŞ` ile verin; ilk telefonun videosunun saniyeleridir. Kesilen videolar kayıpsızdır.

### 1.4 Komut kaydı reddederse

Bir adım güvenilir değilse komut oturumu ve kalibrasyonu yazmaz; nedenini, biliyorsa şüpheli telefonu ve neyin yeniden çekileceğini söyler. Sonucu
elle düzeltmeyin, yazdığı öneriyi uygulayın.

- **Baştaki birkaç dakikada** videoların açılıp açılmadığına, boş yere ve tahtanın her telefonda en az bir kez bulunmasına bakılır (yaklaşık 1 dakika). Tahta
  bir telefonda hiç yoksa ya da `--pattern` yanlışsa komut burada durur.
- **Telefon saati:** Başlama farkı el kaldırmanın olduğu bölümde bulunur, poomsae'nin son 15 saniyesinde bütün telefonlarla yeniden ölçülür; fark
  30 milisaniyeden çok değiştiyse kayıt reddedilir ve şüpheli telefon yazılır.
- **Oynayan telefon:** Aynı 15 saniyede telefonların hâlâ tahtadaki yerlerinde olup olmadığı da denetlenir. Belirgin oynayan telefon kaydı durdurur
  ve adı yazılır; iki aday ayırt edilemiyorsa ikisi de yazılır (iki telefonla hep böyledir). Birkaç santimetrelik yukarı-aşağı kayma ya da yarım
  derecelik yukarı-aşağı dönme yalnız `UYARI` verir: 3B adımı bu kaydı reddedebilir. Yana doğru küçük kayma ve dönme (yaklaşık 10 cm ya da
  2 derece) çoğu zaman fark edilmez; oynayıp yerine dönen telefon da görülmez.
- **Erken duran telefon:** Bir telefon son hareketten önce durduysa komut kaydı kısaltmaz; durur, hangi telefonda kaç saniye eksik olduğunu yazar.
  Yalnız son bekleyiş kısaysa uyarıp sürer.

**Yeniden deneme.** Komut her videodan okuduğunu `outputs\<klasör adı>\stored_readings` altında saklar. Aynı videolarla yeniden çalıştırınca
okunmuş bölümler yeniden okunmaz: dört telefonluk 7 dakikalık kayıtta yaklaşık 75 dakika yerine 10-15 dakika sürer (hesap; dört telefonla
ölçülmedi). Videonun içeriği, ayarlar, okuyan kod ya da kurulu paketler değiştiyse o bölüm baştan okunur; yarım ya da bozuk dosya
kullanılmaz. `--window` değişirse ilk ve en uzun adım (yaklaşık yarım saat) yeniden yapılır. Bir telefonun dosyası değişirse o telefon baştan
okunur, öbürlerinin ilk adımı saklanandan gelir. Saklananı hiç kullanmamak için `--read-again` ekleyin.

**Yer açma.** Asıl telefon videolarını hiçbir zaman silmeyin. Analizini yaptığınız denemenin `source` klasörü kalmalı; öbür denemelerin
`outputs\<klasör adı>\runs\<deneme>\source` klasörleri ve yarıda kalan `source_yarim` klasörleri silinebilir. Komut bunların yerini ve
boyutunu başta yazar, kendisi hiçbir şey silmez.

### 1.5 Sonraki iki komut

Hizalama kabul edilince komut sıradaki iki komutu kendi yollarınızla ekrana yazar: önce kaydın profili, sonra 3B ve kural analizi. Kopyalayıp sırayla
çalıştırın; yalnız ayak boyunu (`--foot-length-m`, metre) sporcunun ölçüsüyle değiştirin. Bilmiyorsanız o kısmı silin: ayak boyu isteyen kurallar o
zaman yalnız santimetre gösterir. Sonuçlar için [4. Sonuç dosyaları](#4-sonuç-dosyaları)
bölümüne geçin.

Hizalamayı adım adım çalıştırmak (yalnız kalibrasyon ya da yalnız başlama farkı) için:
[Araştırma komutları, 1. bölüm](docs/ARASTIRMA_KOMUTLARI.md#1-telefon-hizalamasını-adım-adım-çalıştırmak).

## 2. Kurulum

Doğrulanmış ortam: Windows 11 x64, Python 3.12.14 x64, NVIDIA GeForce RTX 4060 Laptop, PyTorch 2.13.0+cu130, TorchVision 0.28.0+cu130, CUDA 13.0,
pyzed 5.4, RF-DETR 1.7.0, Supervision 0.27.0, OpenCV 5.0.0.93. Kurulum, paylaşılan varlıklar ve yeni çıktılar için sistem diskinde en az 15 GB boş alan
ayırın; uzun koşular daha fazla ister.

### 2.1 Önkoşullar

- Git for Windows, 64 bit Python 3.12 ve `py` launcher, güncel NVIDIA sürücüsü ([PyTorch kurulumu](https://pytorch.org/get-started/locally/)).
- `TK3D_PAYLASIM_PAKETI` klasörü. GitHub deposu kaynak kodu, testleri ve ayarları içerir; yaklaşık 6,9 GB olan video, SVO2 ve model dosyaları orada
  yoktur. Paketi projeyi paylaşan kişiden alın.
- ZED kaydı için CUDA 13 ile uyumlu ZED SDK 5.x ([kurulum](https://docs.stereolabs.com/docs/development/zed-sdk/windows),
  [donanım](https://docs.stereolabs.com/docs/development/zed-sdk/specifications/): compute capability 7.5 veya yenisi, 16 GB RAM, 6 GB üzeri VRAM önerilir).
  Native Windows'a kurup bilgisayarı yeniden başlatın; WSL bu kayıt için desteklenen yol değildir. Telefon videolarında ZED derinliği okunmaz ve kod
  `pyzed`i istemez, ama ZED SDK'sız bir bilgisayarda gerçek modelle denenmedi.

### 2.2 Depo ve sanal ortam

```powershell
Set-Location "$env:USERPROFILE\Desktop"
git clone https://github.com/EsatSimsek/tk3D.git
Set-Location "$env:USERPROFILE\Desktop\tk3D"

py -3.12 -m venv .venv312
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel -c constraints.txt
python -m pip install -r requirements-pose.txt
python -m pip install -e . --no-deps --no-build-isolation
```

GitHub adresini size verilen depo adresiyle değiştirin. Yalnız CPU ile hafif testler yapılabilir; gerçek inference ayarı `cuda:0` kullanır.

Bütün paketlerin sürümü `constraints.txt` içinde sabittir, dolaylı gelenler de; bugün kurulan ile bir yıl sonra kurulan aynıdır. Bir sürümü yükseltmek
için yalnız o dosyadaki satırı değiştirin, `python -m pip install -r requirements-pose.txt` komutunu çalıştırın ve testleri koşun. Model ya da görüntü
okuyan bir paket (`torch`, `opencv-python`, `numpy`, `scipy`, `rfdetr`, `timm`) değiştiyse kısa bir gerçek koşuyla da karşılaştırın.

### 2.3 pyzed (ZED kaydı için)

`.venv312` etkinken ZED SDK'nın kendi kurucusunu aynı Python ile çalıştırın ([belge](https://docs.stereolabs.com/docs/development/api-languages/python)):

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv312\Scripts\Activate.ps1
python "C:\Program Files (x86)\ZED SDK\get_python_api.py"
python -c "import pyzed.sl as sl; print('pyzed hazır:', sl.__file__)"
```

`Permission denied` görülürse PowerShell'i yönetici olarak açın veya `get_python_api.py` dosyasını masaüstüne kopyalayıp etkin sanal ortamın `python`
komutuyla çalıştırın. `pyzed`, ZED SDK kurulmadan bağımsız bir paket gibi kullanılamaz.

### 2.4 Paylaşım paketi

```text
TK3D_PAYLASIM_PAKETI/            # README.md ve SHA256SUMS.txt ile
├── repo/
│   ├── data/poomsae_1_zed2i_20260731_trimmed/     # videos: iki kırpılmış 741-kare AVI; svo: iki özgün SVO2 depth kaydı;
│   │                                              # reports: AVI-SVO zaman eşlemesi; reference: 3B pose + gözlenen 2B CSV
│   ├── outputs/poomsae_1_zed2i_20260731_trimmed/calibration/cameras.json
│   ├── external/vitpose/                          # 2B modelin kaynak kodu ve lisansı (eski pakette olmayabilir)
│   └── weights/vitpose_huge_wholebody_256x192.pth
├── user_home/.roboflow/models/rf-detr-small.pth
└── extras/zed_fusion_calibration.json
```

Dosya veya klasör adlarını değiştirmeyin. `$paket` değerini paketin tam Windows yoluyla değiştirin. İlk kurucu satırı (`-VerifyOnly`) yalnız denetler, hiçbir
şey kopyalamaz; ikincisi kurar:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$paket = "D:\TK3D_PAYLASIM_PAKETI"
.\scripts\install_shared_assets.ps1 -PackageRoot $paket -VerifyOnly
.\scripts\install_shared_assets.ps1 -PackageRoot $paket
```

Kurucu dosyaları deponun `data`, `outputs/<session_id>/calibration`, `weights` ve `external/vitpose` klasörlerine, RF-DETR ağırlığını
`%USERPROFILE%\.roboflow\models` altına koyar. Kopyalamadan önce ve sonra `SHA256SUMS.txt` ile doğrular; eksik veya bozuk pakette kopyalama başlamaz.
Var olan farklı bir dosyanın üzerine `-Force` verilmeden yazmaz.

Pakette `external/vitpose` yoksa kurucu bunu söyler ama kendisi bir şey indirmez. 2B model bu kaynak kodu olmadan açılmaz. Resmî depodan
(ViTPose, Apache 2.0, yaklaşık 35 MB) denenen sürümü şöyle alın:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
git clone https://github.com/ViTAE-Transformer/ViTPose.git external\vitpose
git -C external\vitpose checkout c050ed29112da7704797cc1a65af0234b525010d
```

### 2.5 Kurulumu doğrulama

Paketi, modelleri, CUDA'yı, ZED'i, videoları, kalibrasyonu ve profil bağlarını denetler; raporun yolunu sonunda yazar:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$report = "outputs\reproducibility\environment-$(Get-Date -Format 'yyyyMMdd-HHmmss').json"
tk3d-check --write-report $report
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'YOK')"
Write-Host "Rapor: $((Resolve-Path $report).Path)"
```

Beklenen sonuç: `READY`, `Tier 1 clean/lightweight: READY`, `CURRENT_ACTIVE local research: READY`. `PARTIALLY_READY`, kodun kurulduğunu ama bir ya da
daha çok haricî varlığın eksik olduğunu gösterir; `[WARN]` satırı eksik dosyanın tam yolunu verir. `NOT_READY`, kaynak ya da ayar sözleşmesinin bozuk
olduğunu gösterir.

Kısa deneme (ZED kaydının ilk 10 karesi) yalnız kurulumun çalıştığını sınar; tam kayıt kalitesiyle karşılaştırılmaz. Kalite kapısını geçmek zorunda
olmadığı için `--allow-low-quality-output` kullanılır ve `latest_run.json` güncellenmez:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$runId = "clone-smoke-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-multiview --session config\sessions\poomsae1_zed2i_trimmed.yaml --stride 1 --max-frames 10 --allow-low-quality-output --run-id $runId
$runPath = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId"
Write-Host "Smoke çıktısı: $((Resolve-Path $runPath).Path)"
```

Koşu klasöründe `run_state.json`, `config/`, `csv/`, `figures/`, `videos/` ve `json/` (`run_manifest.json`, `vitpose_session_3d.json`,
`run_quality_report.json`) oluşmalıdır.

## 3. Hazır 3B dosyayla analiz

Bu komut paketle gelen referans pozu kullanır, modeli yeniden çalıştırmaz. İki kaynak video işaretli video ve inceleme ekranı için yine gereklidir.
Varsayılan referans, kayda göre düzeltilmiş kalibrasyonla üretilen pozdur
(`data/poomsae_1_zed2i_20260731_trimmed/reference/refined_20261113/`); eski poz `reference/json/` altında durur. Eski bir paket kuruluysa kurucuyu güncel
paketle yeniden çalıştırın.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$runId = "poomsae-review-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-poomsae --profile poomsae1_trimmed --run-id $runId
$runPath = "outputs\poomsae_1_zed2i_20260731_trimmed\runs\$runId"
Write-Host "Poomsae çıktısı: $((Resolve-Path $runPath).Path)"
```

Kendi kaydınızın bitmiş 3B'sini videoyu yeniden işlemeden çözümlemek için, tamamlanan koşunun pozunu gösteren ikinci bir profil yazın
(`create_poomsae_profile.py` komutuna `--pose outputs\<ad>\runs\<run_id>\json\vitpose_session_3d.json` ekleyin).

## 4. Sonuç dosyaları

Her koşu `outputs\<kayıt adı>\runs\<run_id>\` altına yazılır; var olan koşunun üzerine yazılmaz.

| Dosya | İçerik |
|---|---|
| `review\sporcu_sonuc.html` | Sporcu için sade sayfa: hareket hareket sonuç, nerede ne görüldü, doğrusu, videodaki an |
| `review\poomsae_scoring_review.html` | İnceleme ekranı: hata adayları, sapmalar ve gözle bakılacaklar (Doğru/Yanlış/Belirsiz), bütün sonuçlar ve kaynak kodları |
| `videos\poomsae_scoring_annotated.mp4` | Hata adayı (kırmızı), sapma (turuncu) ve "Gözle bakın" (mavi) kartlı video; kartı olan her hareketin bitişinde, tekme hatasında tekme karesinde bir kez durur |
| `review\technique_rules\M01.png` … | Teknik bitiş karesinde (tekmede ayrıca tekme anında) kameraların kendi 2B noktaları ve kural sonuçları |
| `json\corrected_stances.json`, `review\corrected_stances\` | Kesin duruş boyu hatasına hesaplanmış örnek: kaç santimetre, denetim sonucu ve üç resim; çizilmediyse nedeni |
| `json\technique_rules_report.json`, `csv\technique_rules.csv` | Her kuralın değeri, payı, durumu, kaynağı ve birleştirilmiş adaylar |
| `csv\form_findings.csv` | Atlanan, tekrarlanan, öbür elle ya da tekmesiz yapılan hareketler; olay yoksa yalnız başlık satırı. Komutun son özeti de bunları yazar |
| `json\decision_evidence_events.json` | Video ve ekrandaki olaylar: aynı kökten gelenler tek olay, sınırdakiler hareket başına tek kart |

**Sporcu sayfası** tek dosyadır, internetsiz açılır, telefonda ve yazdırınca okunur; terim ve puan içermez. Her nokta dört yanıttan birini alır: bakılacak hata, belli değil,
açık hata görülmedi, ölçülemedi. "Açık hata görülmedi", "doğru yaptın" demek değildir. "Doğrusu" kuralın kaynağından gelir; antrenörlük önerisi yazılmaz.
Sayfa üretilemezse analiz geçerli kalır ve bu açıkça söylenir. Sayfada sporcunun görüntüsü vardır: `outputs\` altında kalır, Git'e ve internete girmez.
Resimleri başka kameradan almak için: [Araştırma komutları, 5. bölüm](docs/ARASTIRMA_KOMUTLARI.md#5-paketteki-kaydı-baştan-işlemek-ve-ek-çıktılar).

**Hesaplanmış duruş örneği.** Duruşun kısa ya da uzun olduğu kesinse (AS-01, AG-01) sporcu sayfasında ve inceleme ekranında hatanın altında bir örnek çıkar:
öndeki ayak kaç santimetre daha ileride ya da geride olmalıydı, video karesinde, yandan ve üstten. Örneğin boyu kaynaktan gelir
(`config\scoring\technique_rules\taegeuk_1_corrected_stance.yaml`): ap-seogi'de ayakların arasında bir ayak boyu boşluk, ap-gubi'de 4–4,5 ayak boyunun yakın ucu.

- Ölçüm değildir, ideal duruş değildir, puan taşımaz; hiçbir kural sonucunu değiştirmez. Dizlerin bükülmesi ölçüldüğü gibi kalır, yani örnek öndeki dizin yeterince bükülü olduğunu söylemez.
- Örnek aynı kurallarla yeniden denetlenir. Hata sürüyorsa, başka hata çıkıyorsa ya da beden olanaksızsa çizilmez; nedeni inceleme ekranında yazar. Sınırda kalan ve ölçülemeyen duruşta örnek yoktur.
- Hesap başarısız olursa analiz sürer. Resimlerde sporcu ve varsa arkada duran kişiler görünür: paylaşmayın, `outputs\` altında kalsın.

> **Uzmanın kör değerlendirmesi bitmeden** sporcu sayfasını, inceleme ekranını, işaretli videoyu ya da kural kataloğunu uzmana göstermeyin.

**Formun bütününe ait bulgular** ölçülen kurallardan önce listelenir ve videoda gösterilir (puan yok):

- **Atlanan hareket.** O hareketin kuralları ölçülmez. Baştaki hareket için hazır duruşun, sondaki için kaydın devam ettiğinin görülmesi gerekir; yoksa
  kayıt yalnız geç başlamış ya da erken bitmiş olabilir. Eller ya da ayaklar o arada görünmüyorsa "gözle bakın" denir. M01 atlansa da yön, görülen hazır
  duruştan okunur; hazır duruş yoksa yön kuralları ölçülmez ve `json/athlete_local_direction_reference_status.json` nedenini yazar.
- **Tekrarlanan hareket ve yeniden başlama.** El yerinden ayrılıp aynı bitişe dönerse aynı teknik ikinci kez yapılmıştır. Hiçbir hareketin yerine
  oturmayan bir teknik "gözle bakın" listesine girer; sırası değişmiş hareket de böyle görünür.
- **Atılmayan tekme (M14, M16).** Bacak hareket boyunca görünüyor ve ayak adımdakinden fazla kalkmıyorsa "tekmesi görülmedi" yazılır; tekme kuralları da
  aynı nedeni gösterir. Alçak tekme "gözle bakın", görünmeyen bacak "ölçülemedi" kalır. Ayağı bacak boyunun beşte birinden (yaklaşık 17 cm) az kaldıran
  tekme adımdan ayırt edilemez.

**Videoda kendiniz bakmanız gereken uyarılar.** Uyarılar her hatayı yakalamaz.

- *Yapılıp yapılmadığı belirsiz:* Program ayırt edemedi. Hareketler hiç duraksamadan birbirine bağlanırsa atlanan hareket yine de kaçabilir.
- *Yeri şüpheli:* Program, hareketlerin atlanmış olabileceğini hesaba katınca bu hareketi başka yerde buluyor; komşusuyla karışmış olabilir.
- *Bitiş anı görülemedi* (el birkaç kare görünmedi) ya da *bittiği an belli değil* (el durmadı): tekme dışındaki kurallar ölçülmez, çünkü yanlış anda okunan
  kural yanlış hata verirdi. *Bitiş anı belirsiz:* kurallar ölçülür;
  hata okunan bitişlerin yalnız birinde görülüyorsa "sınırda" yazılır, videoda kontrol edin.
- *Başlangıç belirsiz:* Kayıt poomsae'nin ortasından başlıyorsa program ilk hareketi bulur ve söyler; hazır duruşu ve yön kuralları ölçülmez. Hareket
  adlarını kontrol edin. En iyisi kaydı hazır duruşundan başlatmaktır.
- *Örtülen nokta:* Ayak ucu öbür ayağın, çekilen el gövdenin arkasında kalırsa o ölçüler "ölçülemedi" olur; ayrıntı
  [Araştırma komutları, 3. bölüm](docs/ARASTIRMA_KOMUTLARI.md#3-ek-ölçümler-durma-ve-örtülen-noktalar).

## 5. Kurallar ne söyler

Taegeuk 1'in 95 kuralı, kaynağı ve dayanağıyla `config\scoring\technique_rules\taegeuk_1_technique_rules_v1.yaml` dosyasındadır ve analizin **tek kural
katmanıdır**. Hiçbir sonuç puan veya kesinti taşımaz.

| Kural sayısı | Ne gösterebilir |
|---|---|
| 35 | **Hata adayı:** 6'sı kaynaktaki sayıyı, 11'i açık hatayı (yanlış ayak, el, yön), 18'i kılavuzun −0,1 hata resmini denetler |
| 16 | **Sapma:** kaynak doğru biçimi tarif eder ama hatayı yazmaz; hata adayı değildir |
| 32 | Yalnız ölçüm: kaynakta tolerans yok ya da uzman kararı bekleniyor |
| 12 | Ölçülmez; nedeni yazılıdır (ses, ağırlık gibi) |

- **Sınırda:** Aday için ölçüm aralığının tamamı sınırın dışında olmalıdır. Aralık sınırla kesişirse sonuç "sınırda" olur. Resim kadar kötü olmayan
  değere "uygun" denmez, yalnız ölçüm gösterilir. Vücut hareketin yönünden dönük duruyorsa hata sporcunun kendi yönünde de görülmelidir; görülmezse sonuç
  "sınırda" olur ve vücudun kaç derece dönük olduğu yazar.
- **Ölçüm payları:** Çoğu mühendislik tahminidir. Dirsek açısı (MA-05, AM-04: ±18°), çekilen bilek (±8 cm), dirsek yüksekliği (MA-07: ±4 cm) ve diz–ayak ucu
  (AG-08: ±6 cm) payları Vicon ile karşılaştırılarak ölçüldü: 9 kişi, iki kamera, günlük hareketler; taekwondo duruşu ölçülmedi. MA-05 bu payla "uygun"
  diyemez, yalnız 72° altını ve 138° üstünü aday gösterir. Sistem çekilen bileği yaklaşık 5 cm geride okur; "açık sapma yok" yazması yumruğun belde
  olduğunu göstermez. Bu farklar değerden çıkarılmaz.
- **Ayak boyu** isteyen kurallar (HZ-01, AS-01, AS-05, AG-01, AG-05) için sporcunun ayak boyu profildeki `athlete_foot_length_m` alanına metre olarak yazılır:
  cetvelle ölçülen tek değer (`0.265`) ya da ayakkabı numarasından bulunan, pay bırakılmış aralık (`[0.26, 0.28]`). Aralıkta kural yalnız aralığın tamamı
  aynı sonucu verirse karar verir. **Sporcu değişince değeri de değiştirin;** bilinmiyorsa `null` yazın, o zaman yalnız santimetre gösterilir.

Sınırların nereden geldiği, resim okumaları, katalog PDF'i ve uzman formu:
[Araştırma komutları, 6. bölüm](docs/ARASTIRMA_KOMUTLARI.md#6-kural-sınırlarının-kaynağı).

## 6. ZED 2i kaydı

### 6.1 Kalibrasyon kayıtla uyuşmuyor

Her 3B koşu, yüksek güvenli 2B noktaların işaretli epipolar sapmasını ölçer (`run_quality_report.json` → `calibration_consistency`). Kameralar
kalibrasyondan sonra oynadıysa noktalar hep aynı yönde sapar; mutlak medyan 3 pikseli aşarsa koşu `failed` olur ve `latest` değişmez. Bu 3 piksel, odağı
961,5 piksel olan kamera içindir; her çiftin kendi sınırı raporda `limit_px`tir (1080p telefonda yaklaşık 4,3). Program kaymayı ve düzeltme komutunu yazar.

Doğru çözüm kameraları oynatmadan kalibrasyonu yenilemektir. Eski bir kayıt için kameralardan birinin yönelimi kaydın kendi noktalarından yeniden
kestirilebilir. Komut yeni bir dosya yazar; kaynak kalibrasyon değişmez. Çift karelerde kestirir, tek karelerde sonucu raporlar. Sonuç iki kameranın kendi
içinde tutarlı olduğunu gösterir, bağımsız 3B doğruluk kanıtı değildir.

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$session = "outputs\poomsae_1_zed2i_20260731_trimmed"
python scripts\refine_calibration_from_keypoints.py --calibration "$session\calibration\cameras.json" --keypoints-2d "data\poomsae_1_zed2i_20260731_trimmed\reference\csv\vitpose_keypoints_2d_flat.csv" --reference-camera zed_35151067 --output "$session\calibration\cameras_keypoint_refined_$(Get-Date -Format 'yyyyMMdd').json"
```

Sonra aynı kaydı yeni dosyayla çözümleyin: `tk3d-poomsae --profile <profil> --process-video --run-id <yeni-ad> --calibration "<yeni dosya>"`. `tk3d-multiview` de
aynı `--calibration` seçeneğini kabul eder.

### 6.2 Yeni bir ZED kaydı

Elle etiketlenmiş zaman çizelgesi ve önceden üretilmiş 3B poz gerekmez. Kameralar kayıttan hemen önce, yerlerinden oynatılmadan kalibre edilmelidir.
Sporcunun başı ve ayakları poomsae boyunca iki kamerada da kadrajın içinde kalmalıdır. Üç yolu ve oturum adını kendi kaydınıza göre değiştirin; ayak boyu
sporcunundur, bilinmiyorsa `--foot-length-m 0.26 0.28` kısmını silin. `--start-sec` ve `--end-sec` poomsae'nin başladığı ve bittiği saniyelerdir (hazır
duruşundan az önce, son hareketten az sonra). Sporcunun kadraja girdiği ve çıktığı kısım alınırsa koşu durur; kayıt yalnız poomsae'den oluşuyorsa ikisini de
silin. 3B adımı GPU ister:

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
$ad = "poomsae_2"
$fusion = "C:\kayit\fusion.json"
$svo1 = "C:\kayit\kamera1.svo2"
$svo2 = "C:\kayit\kamera2.svo2"
python -m scripts.prepare_zed_multiview_session --session-id $ad --task-name taegeuk_1 --fusion-config $fusion --svo $svo1 $svo2 --start-sec 3 --end-sec 45
if ($LASTEXITCODE -ne 0) { throw 'Kayıt hazırlanamadı.' }
python scripts\create_poomsae_profile.py --session "outputs\$ad\source\session.yaml" --profile-id $ad --foot-length-m 0.26 0.28
if ($LASTEXITCODE -ne 0) { throw 'Profil yazılamadı.' }
$runId = "ilk-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
tk3d-poomsae --profile $ad --process-video --run-id $runId
Write-Host "Çıktı: $((Resolve-Path "outputs\$ad\runs\$runId").Path)"
```

757 karelik ham kaydın tam analizi RTX 4060 dizüstünde yaklaşık 13 dakika sürer. Hesap işlemci çekirdeklerinin yarısını (en çok 8) kullanır; bilgisayarı aynı
anda kullanmak için `$env:TK3D_WORKERS = 4` gibi daha küçük bir sayı verin. Sonuç çekirdek sayısına bağlı değildir.

Video, bildirdiği sondan 0,1 saniyeden daha önce okunamaz hâle gelirse analiz durur; hata kamerayı ve kareyi yazar. Kayıt bozuk ya da yarıda kesilmiştir,
yeniden hazırlanmalıdır. Profildeki kameralar oturumdaki kameralarla ve videolarla aynı olmalıdır; karışık kamera reddedilir.

Kalite kapısı başarısızsa tanısal dosyalar korunur, run `failed` olur ve önceki başarılı `latest_run.json` değiştirilmez. `stride > 1` yalnız inference
örneklemesidir; çıktı zaman çizelgesi kaynak videonun süresini korur. Paketteki kaydı videodan başlayarak yeniden işlemek için:
[Araştırma komutları, 5. bölüm](docs/ARASTIRMA_KOMUTLARI.md#5-paketteki-kaydı-baştan-işlemek-ve-ek-çıktılar).

## 7. Sık karşılaşılan sorunlar

- **`py -3.12` bulunamıyor:** Python 3.12 x64'ü yeniden kurun ve Python Launcher seçeneğini etkinleştirin. `py -0p` kurulu Python yollarını listeler.
- **PowerShell betik çalıştırmayı engelliyor:** Yalnız açık terminal için izin verin: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
- **`No module named pyzed`:** `.venv312` etkin değilken kurulmuş olabilir. Sanal ortamı etkinleştirip [2.3](#23-pyzed-zed-kaydı-için) adımını yineleyin.
- **CUDA `False` ya da GPU görünmüyor:** NVIDIA sürücüsünü, ZED SDK/CUDA uyumunu ve `requirements-pose.txt` kurulumunun hatasız bittiğini kontrol edin. CPU
  PyTorch kurulmuşsa gerçek inference başlamaz.
- **`tk3d-check` hash uyuşmazlığı bildiriyor:** Dosyayı elle yeniden adlandırmayın veya düzenlemeyin. Paketi `-VerifyOnly` ile kontrol edin; bozuk dosyayı
  paket sahibinden yeniden alın.
- **Kalibrasyon bulunamıyor:** Beklenen yol `tk3D\outputs\poomsae_1_zed2i_20260731_trimmed\calibration\cameras.json`. Yaklaşık ya da sentetik veriyi üretim
  kalibrasyonu gibi işaretlemeyin.

## 8. Veri sözleşmesi ve güvenlik sınırları

- Ana çıktı `keypoints_3d_world[t, 133, 3]` ve metre cinsinden TK3D analiz koordinatlarıdır: `x=sağ`, `y=ileri`, `z=yukarı`.
- Eksik değer JSON'da `null`, CSV'de boş hücredir; `NaN` ve `inf` downstream çıktıya yazılmaz.
- Global optimizasyon ham triangulation'ı silmez; kalite kapısı başarısızsa güvenli ham sonuca dönülür.
- 3B izdüşüm arama öncülü veya açık görselleştirme fallback'idir; bağımsız görüntü kanıtı sayılıp tekrar triangulation'a sokulmaz.
- Kalite karşılaştırmaları aynı video bölümü, kamera seti, stride, model ve yapılandırmayla yapılır. Smoke ve tam koşu kalite kıyası değildir.
- Geçerli iç geometri, dış 3B ground-truth doğruluğu veya resmî poomsae puan doğruluğu anlamına gelmez.
- Faz onayı olmayan ölçümler kesintiye dönüştürülmez.

## 9. Kod değişikliği göndermeden önce

```powershell
Set-Location "$env:USERPROFILE\Desktop\tk3D"
.\.venv312\Scripts\Activate.ps1
python -m ruff check src scripts tests
$testRoot = "outputs\pytest-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m pytest -q -p no:cacheprovider --basetemp $testRoot
python -m pip check
git diff --check
Write-Host "Pytest geçici dizini: $((Resolve-Path $testRoot).Path)"
```

Bir kuralı ya da hareket bulmayı bilerek değiştirdiyseniz `tests\test_scoring_chain.py` düşer. Saklanan yapay sonuçları nasıl yenileyeceğiniz:
[Araştırma komutları, 13. bölüm](docs/ARASTIRMA_KOMUTLARI.md#13-saklanan-yapay-kural-sonuçlarını-yenilemek).
