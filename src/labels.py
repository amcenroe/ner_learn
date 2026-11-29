"""Skema label PII dan utilitas konversi.

Prinsip: taksonomi dijaga kecil (9 tipe). Setiap tipe tambahan menurunkan
recall model, dan untuk masking PII recall lebih penting daripada precision.

Tipe bersifat "struktural" (NIK, PHONE, EMAIL, BANKACC, NPWP) hampir selalu
ditangani regex, bukan model. Model dipakai untuk tipe yang tidak punya format
eksak: PER, ADDR, LOC, DOB.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

# Urutan stabil: index 0 harus "O" agar cocok dengan konvensi token classification.
ENTITY_TYPES: List[str] = [
    "PER",       # nama orang
    "ADDR",      # alamat jalan / RT-RW / kelurahan
    "LOC",       # kota, kabupaten, provinsi (quasi-identifier)
    "DOB",       # tanggal / waktu
    "NIK",       # nomor induk kependudukan (16 digit)
    "PHONE",     # nomor telepon / HP
    "EMAIL",
    "BANKACC",   # nomor rekening
    "NPWP",
    "PLATE",     # nomor polisi kendaraan (cued: "plat nomor")
]

LABELS: List[str] = ["O"]
for _t in ENTITY_TYPES:
    LABELS.extend([f"B-{_t}", f"I-{_t}"])

LABEL2ID: Dict[str, int] = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: lab for lab, i in LABEL2ID.items()}

#: Tipe yang sebaiknya dipercayakan ke regex, bukan model.
STRUCTURED_TYPES = {"NIK", "PHONE", "EMAIL", "BANKACC", "NPWP"}

#: Pemetaan NERGrit -> skema kita.
#: Catatan penting: NERGrit tidak punya ADDR / NIK / PHONE / EMAIL / BANKACC /
#: NPWP sama sekali. Data itu harus datang dari generator sintetis (src/synth.py).
#: DAT/TIM dipetakan ke DOB secara kasar: secara semantik salah (DAT bisa tanggal
#: apa saja), tetapi untuk keperluan masking semua tanggal memang disamarkan.
NERGRIT_MAP: Dict[str, str] = {
    "PER": "PER",
    "GPE": "LOC",
    "LOC": "LOC",
    "DAT": "DOB",
    "TIM": "DOB",
}


def map_nergrit_tag(tag: str) -> str:
    """Ubah satu tag BIO NERGrit ke skema kita.

    >>> map_nergrit_tag("B-PER")
    'B-PER'
    >>> map_nergrit_tag("I-GPE")
    'I-LOC'
    >>> map_nergrit_tag("B-ORG")
    'O'
    """
    if tag == "O":
        return "O"
    prefix, _, ent = tag.partition("-")
    mapped = NERGRIT_MAP.get(ent)
    if mapped is None:
        return "O"
    return f"{prefix}-{mapped}"


def tags_to_spans(tags: Sequence[str], offsets: Sequence[tuple]) -> List[dict]:
    """Konversi sekuens BIO + offset karakter menjadi daftar span.

    ``offsets`` adalah pasangan (start, end) per token. Span dengan tag B-
    yang tidak pernah ditutup tetap dianggap valid (kasus umum output model).
    """
    spans: List[dict] = []
    cur_label = None
    cur_start = cur_end = None

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end
        if cur_label is not None:
            spans.append({"start": cur_start, "end": cur_end, "label": cur_label})
        cur_label = None
        cur_start = cur_end = None

    for tag, (start, end) in zip(tags, offsets):
        if tag == "O":
            flush()
            continue
        prefix, _, ent = tag.partition("-")
        if prefix == "B" or ent != cur_label:
            flush()
            cur_label = ent
            cur_start, cur_end = start, end
        else:  # prefix == "I" dan lanjutan entitas yang sama
            cur_end = end
    flush()
    return spans


def spans_to_bio(words: Sequence[str], spans: Sequence[dict],
                 offsets: Sequence[tuple]) -> List[str]:
    """Kebalikan dari :func:`tags_to_spans`, pada level kata."""
    tags = ["O"] * len(words)
    for sp in spans:
        first = True
        for i, (start, end) in enumerate(offsets):
            if end <= sp["start"] or start >= sp["end"]:
                continue
            tags[i] = f"{'B' if first else 'I'}-{sp['label']}"
            first = False
    return tags
