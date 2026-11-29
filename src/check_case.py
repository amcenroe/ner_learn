"""Verifikasi huruf besar/kecil sebelum training.

Tujuan: memastikan bahwa teks yang **benar-benar diterima model** sudah lowercase,
bukan hanya bahwa fungsi pembantu kita bekerja.

Kenapa tidak memakai ``tokenizer.batch_decode``: kolom ``input_ids`` hasil
``.map()`` belum di-pad, dan pada sebagian versi transformers pemanggilan itu
melempar ``TypeError: 'list' object cannot be interpreted as an integer``.
Kita tidak perlu decode sama sekali — cukup lihat token string-nya lewat
``convert_ids_to_tokens``.

Pakai:
    python -m src.check_case                      # laporan saja
    python -m src.check_case --require-lowercase  # gagal (exit 1) kalau masih cased
"""

from __future__ import annotations

import argparse
import sys
from typing import Iterable, List, Optional, Sequence

DEFAULT_MODEL = "indobenchmark/indobert-lite-base-p1"


# --------------------------------------------------------------------------- #
# Helper murni (tanpa dependensi berat, bisa diuji tanpa transformers)
# --------------------------------------------------------------------------- #

def count_cased(tokens: Iterable[str]) -> int:
    """Jumlah token yang mengandung minimal satu huruf besar."""
    return sum(1 for t in tokens if any(ch.isupper() for ch in t))


def cased_examples(tokens: Iterable[str], n: int = 8) -> List[str]:
    """Contoh token yang masih berhuruf besar."""
    out: List[str] = []
    for t in tokens:
        if any(ch.isupper() for ch in t):
            out.append(t)
            if len(out) >= n:
                break
    return out


def find_cased_in_ids(tokenizer, input_ids_rows: Sequence[Sequence[int]],
                      limit: int = 10) -> List[str]:
    """Token berhuruf besar yang tersisa setelah tokenisasi.

    Token spesial (``[CLS]``, ``[SEP]``, ``[PAD]``) sengaja dilewati—huruf
    besarnya bukan berasal dari teks.
    """
    special = set(getattr(tokenizer, "all_special_tokens", []) or [])
    bad: List[str] = []
    for ids in input_ids_rows:
        for tok in tokenizer.convert_ids_to_tokens(list(ids)):
            if tok is None or tok in special:
                continue
            if any(ch.isupper() for ch in tok):
                bad.append(tok)
                if len(bad) >= limit:
                    return bad
    return bad


# --------------------------------------------------------------------------- #
# Pemeriksaan
# --------------------------------------------------------------------------- #

def check_raw(ds) -> None:
    """Tahap 1: kondisi dataset apa adanya (seharusnya MASIH cased)."""
    print("== Tahap 1: dataset mentah ==")
    print(f"{'split':11s} {'token':>8s} {'berkapital':>11s} {'persen':>8s}")
    total = cased_total = 0
    for split in ds:
        flat = [tok for sent in ds[split]["tokens"] for tok in sent]
        n = count_cased(flat)
        total += len(flat)
        cased_total += n
        pct = (n / len(flat) * 100) if flat else 0.0
        print(f"{split:11s} {len(flat):8d} {n:11d} {pct:7.1f}%")
    if total:
        print(f"{'TOTAL':11s} {total:8d} {cased_total:11d} "
              f"{cased_total / total * 100:7.1f}%")
    if cased_total:
        print("  (normal—lowercasing baru terjadi di dalam tokenizer_fn)")
    print()


def check_lowered(ds) -> bool:
    """Tahap 2: buktikan transform lowercase bekerja pada semua split."""
    from .casing import lower_tokens

    print("== Tahap 2: setelah lower_tokens() ==")
    ok = True
    for split in ds:
        n = sum(count_cased(lower_tokens(sent)) for sent in ds[split]["tokens"])
        status = "OK" if n == 0 else "MASIH ADA"
        ok = ok and n == 0
        print(f"{split:11s} {n:5d} token berkapital   {status}")
    print()
    return ok


def check_model_input(tokenizer, ds, *, split: str = "train", n: int = 300,
                      max_length: int = 256, lowercase: bool = True) -> List[str]:
    """Tahap 3: apa yang benar-benar diterima model setelah tokenisasi."""
    from .train import make_tokenizer_fn

    print(f"== Tahap 3: input model ({split}, {n} kalimat) ==")
    subset = ds[split].select(range(min(n, len(ds[split]))))
    tok_fn = make_tokenizer_fn(tokenizer, max_length, lowercase=lowercase)
    enc = subset.map(tok_fn, batched=False)

    rows = enc["input_ids"]
    # Diagnostik struktur: kalau ini bukan list-of-int, error decode akan muncul nanti
    if rows and not isinstance(rows[0][0], int):
        print(f"  [warn] struktur input_ids tak terduga: "
              f"{type(rows[0][0]).__name__} di dalam {type(rows[0]).__name__}")
        print(f"         contoh: {rows[0][:2]}")
        return ["<struktur-tidak-terduga>"]

    bad = find_cased_in_ids(tokenizer, rows)
    if bad:
        print(f"  GAGAL: masih ada token berkapital -> {bad}")
    else:
        print("  OK: seluruh token lowercase")
    print()
    return bad


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cek huruf besar/kecil sebelum training")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--nergrit-dir", default="data/raw/nergrit")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=300, help="jumlah kalimat untuk tahap 3")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--lowercase", dest="lowercase", action="store_true", default=True,
                    help="perlakukan sebagai mode lowercase (default)")
    ap.add_argument("--no-lowercase", dest="lowercase", action="store_false",
                    help="cek mode cased (harusnya ADA huruf besar)")
    ap.add_argument("--require-lowercase", action="store_true",
                    help="keluar dengan kode 1 kalau masih ada huruf besar")
    args = ap.parse_args(argv)

    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    from .nergrit import load_nergrit as _load_raw

    raw = _load_raw(args.nergrit_dir)
    ds = DatasetDict({
        split: Dataset.from_dict({
            "tokens": [r["tokens"] for r in rows],
            "ner_tags": [r["ner_tags"] for r in rows],
        })
        for split, rows in raw.items()
    })

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    check_raw(ds)
    if not check_lowered(ds):
        print("!! Tahap 2 gagal: periksa src/casing.py\n")
    bad = check_model_input(tokenizer, ds, split=args.split, n=args.n,
                            max_length=args.max_length,
                            lowercase=args.lowercase)

    # Mode lowercase: tidak boleh ada huruf besar. Mode cased: justru sebaliknya.
    ok = (not bad) if args.lowercase else True

    if not ok:
        print("VERDICT: teks yang masuk model MASIH berkapital. "
              "Tambahkan --lowercase saat training.")
        return 1 if args.require_lowercase else 0
    print("VERDICT: sesuai—training siap dijalankan.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
