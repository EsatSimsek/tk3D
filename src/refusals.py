"""Why a recording is refused: a code with its numbers for the report, and one Turkish sentence for the screen."""

from __future__ import annotations

from collections.abc import Iterable

# Every code a ``Refusal`` may carry. The names in braces are its values.
REASONS = {
    "too_few_videos": "{folder} klasöründe {count} video var; telefon başına bir video ve en az iki telefon gerekir.",
    "names_alike": "Video adları sade harf ve rakama çevrilince aynı oluyor: {names}.",
    "video_unopenable": "{file} videosu açılamıyor.",
    "video_without_rate": "{file} videosunun kare hızı okunamıyor.",
    "video_without_image": "{file} videosunda okunabilir görüntü yok.",
    "video_ended": "{file} videosu {frame}. kareden önce bitiyor.",
    "image_unreadable": "{file} videosunun {frame}. karesi okunamıyor.",
    "seconds_not_in_video": "{name} videosunda {start_sec:.1f}-{end_sec:.1f}. saniyeler yok.",
    "model_source_missing": "2B modelin kaynak kodu (external/vitpose) bu bilgisayarda yok: {path}.",
    "copied_video": "Aynı video klasörde iki kez var: {files}.",
    "split_video": "{second}, {first} videosunun bittiği yerden devam ediyor: aynı telefonun iki dosyaya bölünmüş kaydı ya da "
    "arka arkaya iki kaydı görünüyor.",
    "phone_stopped_early": "{phones}. Poomsae'nin son hareketi {move_end_sec:.1f}. saniyede bitiyor ve ardından en az "
    "{rest_sec:.1f} saniye daha bütün telefonlarda görünmeli.",
    "phone_started_late": "{phones}. Poomsae'nin ilk hareketi {move_start_sec:.1f}. saniyede başlıyor ve öncesinde en az "
    "{rest_sec:.1f} saniye bütün telefonlarda görünmeli.",
    "given_seconds_not_recorded": "--performance ile verilen {start_sec:.1f}-{end_sec:.1f}. saniyelerin tamamı her telefonda yok. {phones}.",
    "phone_stopped_before_poomsae": "{phones}. Tahta en son {board_sec:.1f}. saniyede görüldü; poomsae ondan sonra olmalı.",
    "phone_stopped_during_search": "{phones}. Poomsae'den önceki duruş bulundu, sondaki duruş bu telefonun kaydında yok; öbür telefonlar "
    "{longer_sec:.1f} saniye daha sürüyor.",
    "disk_empty": "Diskte yalnız {free_gb:.1f} GB boş yer var.",
    "disk_too_small": "Kesilen videolar {needed_gb:.0f} GB tutabilir, diskte {free_gb:.0f} GB boş yer var.",
    "clip_not_written": "{file} yazılamadı.",
    "clip_incomplete": "{file} içinde {wanted} yerine {written} görüntü var.",
    "seconds_not_shared": "Bütün telefonlar {start_sec:.1f}-{end_sec:.1f}. saniyeleri birlikte görmüyor.",
    "no_board": "Hiçbir görüntüsünde {columns}x{rows} köşeli tahta bulunamayan telefon: {names}.",
    "athlete_hidden": "{name}: aranan bölümde sporcunun omuzları ve kalçaları neredeyse hiç görünmüyor.",
    "offsets_unknown": "Güvenilir başlama farkı bulunamadı: {reference} ile {missing}.{unseen}",
    "offsets_contradict": "Telefon çiftleri başlama farkında {disagreement_ms:.0f} milisaniye çelişiyor.",
    "camera_moved": "Kalibrasyon sporcuyla uyuşmuyor: {pairs}.",
    "clock_changed": "Telefonların başlama farkı kayıt sürerken değişiyor ({changes}); en az bir videonun kare zamanları doğru değil.",
    "boards_too_few": "{name}: tahta {found} görüntüde bulundu, en az {needed} gerekir.",
    "phones_not_linked": "{names}: {reference} ile en az {needed} ortak tahta görüntüsüyle bağlanamadı. Çift başına kullanılabilen ortak "
    "görüntü: {views}.",
    "positions_unsolved": "Telefonların yeri ortak tahta görüntülerinden hesaplanamadı.",
    "positions_disagree": "Hesaplanan telefon yerleri ortak tahta görüntüleriyle {error_px:.1f} piksel çelişiyor (sınır {limit_px:.1f}).",
    "floor_board_unseen": "{at_sec:.1f}. saniyedeki yer tahtasını {seen} telefon görüyor; en az iki gerekir.",
    "floor_boards_uneven": "Yerdeki tahtalar aynı düzlemde değil: eğim {tilt_deg:.1f} dereceye, yükseklik farkı {height_mm:.0f} milimetreye varıyor.",
    "floor_board_disagree": "Telefonlar {at_sec:.1f}. saniyedeki yer tahtasında {error_px:.1f} piksel çelişiyor.",
    "floor_not_found": "Yer düzlemi bulunamadı: tahta en alçak düzlemde {places} yerde düz ve sabit durdu, en az 2 yer gerekir.",
    "camera_looks_down": "İlk telefon dümdüz aşağı ya da yukarı bakıyor; yatay yön belirlenemiyor.",
    "performance_not_found": "{after_sec:.1f}. saniyeden sonra poomsae'nin başı ve sonu bulunamadı: sporcu iki telefonda birden {times} kez kıpırdamadan durdu.",
    "board_in_view": "Tahta kaydın sonuna kadar görünüyor: en son {board_sec:.1f}. saniyede görüldü.",
}  # fmt: skip


class Refusal(ValueError):
    """``message`` is for logs and other programs; ``in_turkish`` gives what the person at the screen reads."""

    def __init__(self, reason: str, message: str, *, suspects: Iterable[str] = (), **values) -> None:
        super().__init__(message)
        self.reason = reason
        self.suspects = tuple(suspects)
        self.values = values


class UnreadableVideo(Refusal, FileNotFoundError):
    pass


def in_turkish(error: Exception) -> str:
    if isinstance(error, Refusal):
        return REASONS[error.reason].format(**error.values)
    return f"Beklenmeyen bir hata ({type(error).__name__}: {error})."
