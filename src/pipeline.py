"""Pipeline ujung-ke-ujung: transkrip STT -> teks tersamar.

Urutan lapis (jangan diubah tanpa alasan):
1. normalisasi angka  -> "nol delapan satu dua" jadi "0812"
2. email terucap      -> "budi titik santoso at gmail titik com" jadi email asli
3. regex              -> PII terstruktur
4. model NER          -> PER / ADDR / LOC / DOB
5. resolve overlap    -> regex menang atas model
6. masking            -> placeholder bertipe

Kalau ``ner=None``, pipeline tetap jalan penuh dengan regex saja. Itu berguna
untuk mengukur *baseline* sebelum model apa pun dilatih — sering kali baseline
ini sudah menangkap sebagian besar PII yang benar-benar berbahaya.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .labels import ENTITY_TYPES, STRUCTURED_TYPES
from .mask import mask_text
from .normalize import normalize_text
from .regex_pii import find_regex_spans, resolve_spoken_emails
from .spans import Span, resolve_overlaps

#: Label model pihak ketiga -> skema kita. ``None`` berarti dibuang.
MODEL_LABEL_MAP: Dict[str, Optional[str]] = {
    "PER": "PER",
    "PERSON": "PER",
    "LOC": "LOC",
    "GPE": "LOC",
    "DATE_TIME": "DOB",
    "DAT": "DOB",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "SSN": "NIK",
    "NIK": "NIK",
    "GENDER": None,   # inferensi, bukan identifier langsung
}


@dataclass
class MaskResult:
    text: str
    mapping: Dict[str, str] = field(default_factory=dict)
    spans: List[Span] = field(default_factory=list)
    normalized: str = ""

    def __str__(self) -> str:
        return self.text


class NERRunner:
    """Pembungkus tipis di atas ``transformers.pipeline``.

    Import transformers dilakukan di dalam, supaya modul ini tetap bisa
    diimpor di mesin yang belum punya torch.
    """

    def __init__(self, model_id: str = "0xcynyx/ner-pii-indonesian-mini",
                 device: int = -1) -> None:
        from transformers import pipeline  # import lokal, sengaja

        self.model_id = model_id
        self.pipe = pipeline(
            "token-classification",
            model=model_id,
            tokenizer=model_id,
            aggregation_strategy="simple",
            device=device,
        )

    def predict(self, text: str, threshold: float = 0.5) -> List[Span]:
        if not text:
            return []
        spans: List[Span] = []
        for ent in self.pipe(text):
            raw = str(ent["entity_group"]).upper()
            # Model hasil fine-tune kita memakai skema label yang sama
            # (PER/ADDR/LOC/DOB/...). Peta alias hanya untuk label asing.
            if raw in ENTITY_TYPES:
                label = raw
            else:
                label = MODEL_LABEL_MAP.get(raw)
            if label is None:
                continue
            if ent["score"] < threshold:
                continue
            # entitas hasil agregasi selalu punya offset karakter
            spans.append(Span(ent["start"], ent["end"], label, "model", float(ent["score"])))
        return spans


def mask_transcript(
    text: str,
    ner: Optional["NERRunner"] = None,
    *,
    threshold: float = 0.5,
    style: str = "typed",
    digit_run_min: int = 3,
    lowercase: bool = False,
    extra_spans: Optional[Sequence[Span]] = None,
) -> MaskResult:
    """Samarkan semua PII dalam satu transkrip.

    ``lowercase=True`` WAJIB dipakai kalau model dilatih dengan ``--lowercase``
    (kasus STT huruf kecil). Kalau tidak, model menerima teks berkapital yang
    tidak pernah ia lihat saat training, dan hasilnya memburuk tanpa error.
    """
    normalized = resolve_spoken_emails(normalize_text(text, digit_run_min=digit_run_min))
    if lowercase:
        normalized = normalized.lower()

    spans: List[Span] = []
    spans += find_regex_spans(normalized)
    if ner is not None:
        # Tipe terstruktur (NIK/PHONE/EMAIL/BANKACC/NPWP) jadi milik regex.
        # Model hanya dipakai untuk yang tidak punya format: PER/ADDR/LOC/DOB.
        # Terukur: membiarkan model ikut menebak tipe terstruktur menurunkan
        # precision NIK 1.00 -> 0.87 dan PHONE 1.00 -> 0.74.
        model_spans = [sp for sp in ner.predict(normalized, threshold=threshold)
                       if sp.label not in STRUCTURED_TYPES]
        spans += model_spans
    if extra_spans:
        spans += list(extra_spans)

    spans = resolve_overlaps(spans)
    masked, mapping = mask_text(normalized, spans, style=style)
    return MaskResult(text=masked, mapping=mapping, spans=spans, normalized=normalized)


def baseline(text: str) -> str:
    """Pipeline tanpa model sama sekali — pembanding yang wajib ada."""
    return mask_transcript(text, ner=None).text


if __name__ == "__main__":  # pragma: no cover
    import sys

    raw = sys.stdin.read()
    print(mask_transcript(raw).text)
