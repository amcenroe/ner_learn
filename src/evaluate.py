"""Evaluasi: entity-level P/R/F1 dan leakage rate.

Kenapa bukan token-level F1: untuk masking, satu digit NIK yang lolos tetap
merupakan kebocoran. Token-level F1 membuat kesalahan seperti itu terlihat
kecil (1 dari 16 token), padahal akibatnya fatal. Karena itu metrik utama di
sini adalah **entity-level strict match** dan **leakage rate**.

Jalankan:
    python -m src.evaluate --gold data/eval.jsonl --pred data/pred.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

from .spans import Span

DEFAULT_MIN_COVER = 0.8


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> dict:
        return {"precision": round(self.precision, 4),
                "recall": round(self.recall, 4),
                "f1": round(self.f1, 4),
                "tp": self.tp, "fp": self.fp, "fn": self.fn}


def _key(sp: Span) -> tuple:
    return (sp.start, sp.end, sp.label)


def entity_prf(gold: Sequence[Span], pred: Sequence[Span],
               label: Optional[str] = None) -> PRF:
    """Strict match: batas awal, batas akhir, dan label harus sama persis."""
    if label is not None:
        gold = [g for g in gold if g.label == label]
        pred = [p for p in pred if p.label == label]
    g = {_key(x) for x in gold}
    p = {_key(x) for x in pred}
    return PRF(tp=len(g & p), fp=len(p - g), fn=len(g - p))


def leakage_rate(gold: Sequence[Span], pred: Sequence[Span],
                 min_cover: float = DEFAULT_MIN_COVER) -> float:
    """Fraksi span PII asli yang TIDAK tertutup oleh prediksi apa pun.

    Prediksi dianggap menutup kalau ia berlabel sama dan menutupi minimal
    ``min_cover`` fraksi karakter span asli. Inilah angka yang harus 0 untuk
    NIK / PHONE / EMAIL pada data uji yang Anda beri label manual.
    """
    if not gold:
        return 0.0
    leaked = 0
    for g in gold:
        if not any(p.label == g.label and p.covers_char_ratio(g) >= min_cover
                   for p in pred):
            leaked += 1
    return leaked / len(gold)


def evaluate_all(gold: Sequence[Span], pred: Sequence[Span],
                 types: Iterable[str]) -> dict:
    overall = entity_prf(gold, pred)
    per_type = {t: entity_prf(gold, pred, t).as_dict() for t in types}
    return {
        "overall": overall.as_dict(),
        "per_type": per_type,
        "leakage_rate": round(leakage_rate(gold, pred), 4),
    }


# --------------------------------------------------------------------------- #
# I/O sederhana: satu JSON per baris
# {"text": "...", "spans": [{"start":0,"end":4,"label":"PER"}]}
# --------------------------------------------------------------------------- #

def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def spans_from_json(items: Sequence[dict], source: str = "gold") -> List[Span]:
    return [Span(int(i["start"]), int(i["end"]), str(i["label"]), source)
            for i in items]


def report(rows: Sequence[dict], types: Sequence[str]) -> dict:
    """``rows``: [{text, gold:[...], pred:[...]}, ...]"""
    gold: List[Span] = []
    pred: List[Span] = []
    offset = 0
    for row in rows:
        text_len = len(row["text"])
        gold += [Span(g.start + offset, g.end + offset, g.label)
                 for g in spans_from_json(row.get("gold", []))]
        pred += [Span(p.start + offset, p.end + offset, p.label)
                 for p in spans_from_json(row.get("pred", []), "model")]
        offset += text_len + 1
    return evaluate_all(gold, pred, types)


def check_alignment(rows: Sequence[dict]) -> List[str]:
    """Pastikan gold dianotasi pada teks yang **sudah dinormalisasi**.

    Ini jebakan yang mudah melewatkan: kalau gold diberi label pada transkrip
    mentah lalu prediksi dijalankan pada transkrip ternormalisasi, offset
    karakter bergeser (mis. "eee" yang dibuang 4 karakter) dan semua span
    tampak tidak cocok. Normalisasi dulu, baru anotasi.
    """
    from .normalize import normalize_text

    return [r["text"][:70] for r in rows
            if normalize_text(r["text"]) != r["text"]]


def main(argv: Optional[Sequence[str]] = None) -> None:
    import sys

    from .labels import ENTITY_TYPES

    ap = argparse.ArgumentParser(description="Evaluasi PII masking")
    ap.add_argument("--gold", required=True, help="JSONL dengan field text+spans")
    ap.add_argument("--pred", help="JSONL dengan field text+spans (opsional)")
    args = ap.parse_args(argv)

    gold_rows = load_jsonl(args.gold)
    pred_rows = load_jsonl(args.pred) if args.pred else []
    pred_by_text = {r["text"]: r.get("spans", []) for r in pred_rows}

    shifted = check_alignment(gold_rows)
    if shifted:
        print(f"[warn] {len(shifted)}/{len(gold_rows)} baris gold belum "
              f"dinormalisasi; offset bisa bergeser. Contoh: {shifted[0]!r}",
              file=sys.stderr)

    rows = [{"text": r["text"], "gold": r.get("spans", []),
             "pred": pred_by_text.get(r["text"], [])} for r in gold_rows]
    print(json.dumps(report(rows, ENTITY_TYPES), indent=2, ensure_ascii=False))


if __name__ == "__main__":  # pragma: no cover
    main()
