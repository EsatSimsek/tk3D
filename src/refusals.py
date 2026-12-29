"""Why a recording is refused: a code with its numbers for the report, and one Turkish sentence for the screen."""

from __future__ import annotations

from collections.abc import Iterable

# Every code a ``Refusal`` may carry. The names in braces are its values.
REASONS = {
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


def in_turkish(error: Exception) -> str:
    if isinstance(error, Refusal):
        return REASONS[error.reason].format(**error.values)
    return str(error)
