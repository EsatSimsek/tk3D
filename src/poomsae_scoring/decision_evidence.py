"""Turkish wording of measured values and expected ranges, shared by the review pages."""
from __future__ import annotations
import math
from typing import Any


_KNOWN_THRESHOLD_OPERATORS = {"range", "max", "min", "abs_max"}


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _expected_text(operator: Any, limits: list[Any], unit: str | None) -> str:
    label = unit_label(unit)
    if operator == "bool_true":
        return "Olması gereken: teknik koşul sağlanmalı (beklenen: Evet)."
    if operator == "bool_false":
        return "Olması gereken: hata koşulu bulunmamalı (beklenen: Hayır)."
    if operator == "max" and limits:
        return f"Olması gereken: en fazla {float(limits[0]):.2f} {label}."
    if operator == "abs_max" and limits:
        return f"Olması gereken: mutlak değer en fazla {float(limits[0]):.2f} {label}."
    if operator == "min" and limits:
        return f"Olması gereken: en az {float(limits[0]):.2f} {label}."
    if operator == "range" and len(limits) == 2:
        return f"Olması gereken: {float(limits[0]):.2f} - {float(limits[1]):.2f} {label}."
    return "Olması gereken kaynakta sayısal olarak tanımlı değil."


def format_expected_text(
    operator: Any,
    limits: list[Any],
    unit: str | None,
    *,
    expected_boolean: Any = None,
    expected_state: Any = None,
    raw_value: Any = None,
) -> str:
    """Single formatting path for an expectation, used by events, cards and HTML."""
    if operator == "state":
        if expected_state is None:
            return "Olması gereken durum profilde tanımlı değil."
        return f"Olması gereken durum: {expected_state}."
    if (
        isinstance(operator, str)
        and operator not in _KNOWN_THRESHOLD_OPERATORS | {"bool_true", "bool_false"}
    ):
        shown = raw_value if raw_value is not None else limits
        return (
            f"Olması gereken: operatör “{operator}”, değer {shown} {unit_label(unit)} "
            "(sunum katmanı bu operatörü tanımıyor; ham gösterim)."
        )
    if operator is None and isinstance(expected_boolean, bool):
        operator = "bool_true" if expected_boolean else "bool_false"
    return (
        _expected_text(operator, limits, unit)
        .replace("Olmasi", "Olması")
        .replace("mutlak değer", "mutlak değer")
        .replace("sayisal olarak tanimli degil", "sayısal olarak tanımlı değil")
    )


def format_measured_text(value: Any, unit: str | None, *, operator: Any = None) -> str:
    """Single formatting path for a measured value, used by events, cards and HTML."""
    if value is None:
        return "Ölçüm yapılamadı."
    if isinstance(value, bool):
        if operator == "bool_false":
            return "Evet — hata koşulu mevcut." if value else "Hayır — hata koşulu yok."
        return "Evet — koşul sağlandı." if value else "Hayır — koşul sağlanmadı."
    if isinstance(value, str):
        return f"Durum: {value}"
    if not _is_number(value):
        return f"Ölçüm sayısal değil: {value}"
    return f"{float(value):.2f} {unit_label(unit)}"


_UNIT_LABELS = {
    "bool": "koşul",
    "deg": "derece",
    "fist_width": "yumruk genişliği",
    "ratio": "oran",
    "sec": "saniye",
    "body_scale": "vücut ölçeği",
    "body_scale/sec": "vücut ölçeği/saniye",
    "torso_height": "gövde yüksekliği",
    "torso_length": "gövde boyu",
    "arm_length": "kol boyu",
    "leg_length": "bacak boyu",
    "shoulder_width": "omuz genişliği",
    "state": "durum",
    "reason_code": "neden kodu",
    "pose_distance": "poz uzaklığı",
    "event": "olay",
}


def unit_label(unit: str | None) -> str:
    """Turkish unit label; an undeclared or unknown unit is shown raw and marked."""
    if unit is None or unit == "":
        return "[birim bildirilmemiş]"
    return _UNIT_LABELS.get(str(unit), f"[ham birim: {unit}]")
