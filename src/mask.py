"""Penyamaran span menjadi placeholder.

Placeholder bertipe (``<PER>``, ``<PHONE>``) lebih baik daripada menghapus teks:
struktur kalimat tetap utuh sehingga transkrip masih bisa dianalisis atau
diteruskan ke LLM tanpa membocorkan identitas.

Tiga gaya:
* ``typed``    -> ``<PER>``
* ``numbered`` -> ``<PER_1>``, ``<PER_2>`` ... (entitas yang sama dapat nomor sama)
* ``partial``  -> ``****0001`` (4 digit terakhir), ``****@contoh.co.id`` untuk email
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .spans import Span, resolve_overlaps

DEFAULT_TYPED = ("PER", "ADDR", "LOC", "DOB", "PLATE")


def _partial_value(raw: str, label: str) -> str:
    if label == "EMAIL":
        _, _, domain = raw.partition("@")
        return f"****@{domain}" if domain else "****"
    digits = re.sub(r"\D", "", raw)
    if len(digits) >= 4:
        return "****" + digits[-4:]
    return "*" * max(4, len(raw))


def mask_text(
    text: str,
    spans: Sequence[Span],
    style: str = "typed",
) -> Tuple[str, Dict[str, str]]:
    """Samarkan ``spans`` di dalam ``text``.

    Mengembalikan ``(teks_tersamar, peta_placeholder_ke_asli)``. Peta hanya
    berguna kalau Anda memang perlu membalik penyamaran; untuk kepatuhan,
    sebaiknya peta disimpan terpisah dan terenkripsi, bukan di file yang sama.
    """
    if style not in {"typed", "numbered", "partial"}:
        raise ValueError(f"style tidak dikenal: {style}")

    spans = resolve_overlaps(spans)
    mapping: Dict[str, str] = {}
    seen: Dict[Tuple[str, str], str] = {}
    counters: Dict[str, int] = {}

    pieces: List[str] = []
    cursor = 0
    for sp in spans:
        raw = text[sp.start:sp.end]
        if style == "typed":
            placeholder = f"<{sp.label}>"
        elif style == "partial":
            placeholder = _partial_value(raw, sp.label)
        else:  # numbered
            key = (sp.label, raw.lower())
            if key in seen:
                placeholder = seen[key]
            else:
                counters[sp.label] = counters.get(sp.label, 0) + 1
                placeholder = f"<{sp.label}_{counters[sp.label]}>"
                seen[key] = placeholder

        mapping.setdefault(placeholder, raw)
        pieces.append(text[cursor:sp.start])
        pieces.append(placeholder)
        cursor = sp.end

    pieces.append(text[cursor:])
    return "".join(pieces), mapping


def unmask(masked: str, mapping: Dict[str, str]) -> str:
    """Kembalikan placeholder ke teks asli (kebalikan :func:`mask_text`)."""
    if not mapping:
        return masked
    pattern = re.compile("|".join(re.escape(k) for k in
                                  sorted(mapping, key=len, reverse=True)))
    return pattern.sub(lambda m: mapping[m.group(0)], masked)


def audit(text: str, spans: Sequence[Span]) -> Dict[str, int]:
    """Hitung jumlah span per label — untuk memantau over-masking."""
    counts: Dict[str, int] = {}
    for sp in spans:
        counts[sp.label] = counts.get(sp.label, 0) + 1
    return counts
