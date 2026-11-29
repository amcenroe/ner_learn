"""Representasi span dan resolusi tumpang tindih.

Satu span = satu potongan teks yang akan disamarkan. Span datang dari dua
sumber yang sengaja diberi prioritas berbeda:

* ``regex`` (prioritas 2)  -> NIK, telepon, email, rekening, NPWP.
  Formatnya eksak, jadi kalau regex sudah cocok, model tidak boleh menimpanya.
* ``model`` (prioritas 1)  -> nama, alamat, kota, tanggal.

Konflik diselesaikan dengan aturan: prioritas lebih tinggi menang; jika sama,
span lebih panjang menang (cenderung lebih benar secara semantik).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

SOURCE_PRIORITY = {"regex": 2, "gazetteer": 1, "model": 1}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    source: str = "model"
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"span tidak valid: {self}")

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end

    def covers_char_ratio(self, other: "Span") -> float:
        """Berapa fraksi karakter ``other`` yang tertutup oleh span ini."""
        lo = max(self.start, other.start)
        hi = min(self.end, other.end)
        if hi <= lo:
            return 0.0
        return (hi - lo) / max(1, other.length)

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "label": self.label,
                "source": self.source, "score": self.score}


def _rank(sp: Span) -> tuple:
    return (SOURCE_PRIORITY.get(sp.source, 1), sp.length, -sp.start)


def resolve_overlaps(spans: Iterable[Span]) -> List[Span]:
    """Kembalikan daftar span tanpa tumpang tindih, urut berdasarkan posisi.

    Aturan khusus: span regex yang **terkandung sepenuhnya** di dalam span model
    berlabel SAMA akan dibuang. Tanpa ini, kode pos yang ditangkap regex
    (`ADDR`, prioritas tinggi) akan membunuh span alamat utuh dari model,
    sehingga recall alamat jatuh ke level kode pos saja (terukur: 0.27).
    """
    items = list(spans)
    for sp in list(items):
        if sp.source != "regex":
            continue
        for other in items:
            if (other.source != "regex" and other.label == sp.label
                    and other.start <= sp.start and other.end >= sp.end
                    and other.length > sp.length):
                items.remove(sp)
                break

    ordered = sorted(items, key=_rank, reverse=True)
    kept: List[Span] = []
    for sp in ordered:
        if any(sp.overlaps(k) for k in kept):
            continue
        kept.append(sp)
    return sorted(kept, key=lambda s: (s.start, s.end))


def merge_adjacent(spans: Sequence[Span], gap: int = 0) -> List[Span]:
    """Gabungkan span berlabel sama yang bersebelahan (dipisah <= ``gap`` karakter)."""
    if not spans:
        return []
    out = [spans[0]]
    for sp in spans[1:]:
        prev = out[-1]
        if sp.label == prev.label and sp.start - prev.end <= gap:
            out[-1] = Span(prev.start, max(prev.end, sp.end), prev.label,
                           prev.source if prev.source == sp.source else "model",
                           max(prev.score, sp.score))
        else:
            out.append(sp)
    return out


def chars_to_spans(tags: Sequence[str], offsets: Sequence[tuple]) -> List[Span]:
    """BIO per token -> daftar :class:`Span` dengan offset karakter."""
    spans: List[Span] = []
    cur_label = None
    cur_start = cur_end = 0

    def flush() -> None:
        nonlocal cur_label
        if cur_label is not None:
            spans.append(Span(cur_start, cur_end, cur_label))
        cur_label = None

    for tag, (start, end) in zip(tags, offsets):
        if tag == "O" or not tag:
            flush()
            continue
        prefix, _, ent = tag.partition("-")
        if prefix == "B" or ent != cur_label:
            flush()
            cur_label = ent
            cur_start, cur_end = start, end
        else:
            cur_end = end
    flush()
    return spans
