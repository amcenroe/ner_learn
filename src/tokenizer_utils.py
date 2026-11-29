"""Pemuatan tokenizer yang tahan terhadap metadata model yang salah.

Kasus nyata yang memaksa modul ini ada:

* ``indobenchmark/indobert-lite-base-p1`` mengaku ``AlbertTokenizer`` (SentencePiece),
  padahal berkas kosakatanya ``vocab.txt`` bergaya WordPiece. ``AutoTokenizer``
  memilih kelas yang salah dan gagal—atau lebih buruk, berhasil dengan kosakata
  hanya berisi 5 token spesial, sehingga **seluruh kata menjadi [UNK]**.
* Model yang sama di transformers v5 juga tidak mengunduh ``vocab.txt``,
  menghasilkan tokenizer cacat tanpa error apa pun.

Karena itu: jangan percaya ``AutoTokenizer`` begitu saja. Periksa ukuran kosakata,
dan ukur rasio ``[UNK]`` pada teks nyata sebelum training.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

#: Di bawah ini, kosakata jelas rusak (normalnya puluhan ribu).
MIN_SANE_VOCAB = 1000

#: Di atas ini, tokenizer dianggap tidak layak dipakai.
MAX_UNK_RATIO = 0.20


def unk_ratio(input_ids_rows: Iterable[Sequence[int]], unk_id: int) -> float:
    """Fraksi token yang jatuh ke ``[UNK]``.

    >>> unk_ratio([[1, 2, 3], [1, 1, 4]], 1)
    0.5
    """
    total = hits = 0
    for row in input_ids_rows:
        for tid in row:
            total += 1
            if tid == unk_id:
                hits += 1
    return hits / total if total else 0.0


def load_tokenizer(model_id: str, min_vocab: int = MIN_SANE_VOCAB,
                   force_download: bool = False):
    """Muat tokenizer dan pastikan kosakatanya waras.

    Urutan percobaan: ``AutoTokenizer`` -> ``BertTokenizerFast`` ->
    ``BertTokenizer`` (lambat). Melempar ``RuntimeError`` bila semuanya gagal,
    dengan pesan yang menjelaskan apa yang salah.
    """
    from transformers import AutoTokenizer, BertTokenizer, BertTokenizerFast

    attempts = []
    if force_download:
        attempts.append(("AutoTokenizer(force)", AutoTokenizer,
                         {"force_download": True}))
    attempts += [
        ("AutoTokenizer", AutoTokenizer, {}),
        ("BertTokenizerFast", BertTokenizerFast, {}),
        ("BertTokenizer", BertTokenizer, {}),
    ]

    problems = []
    for name, cls, extra in attempts:
        try:
            tok = cls.from_pretrained(model_id, **extra)
        except Exception as exc:  # noqa: BLE001 - lanjut ke kandidat berikutnya
            problems.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
            continue

        vocab = int(getattr(tok, "vocab_size", 0) or 0)
        if vocab < min_vocab:
            problems.append(f"{name}: berhasil tapi vocab cuma {vocab} token "
                            f"(< {min_vocab}) — kosakata tidak termuat")
            continue

        if name != "AutoTokenizer":
            print(f"[tokenizer] AutoTokenizer tidak memadai; memakai {name}")
        return tok

    raise RuntimeError(
        "tidak ada tokenizer yang bisa dipakai untuk "
        f"{model_id}. Percobaan:\n  " + "\n  ".join(problems)
    )


def probe(tokenizer, samples: Sequence[Sequence[str]]) -> dict:
    """Uji cepat: encode beberapa kalimat (daftar token) dan laporkan kualitasnya."""
    enc = tokenizer([list(s) for s in samples], is_split_into_words=True)
    rows = enc["input_ids"]
    unk_id = int(tokenizer.unk_token_id or 0)
    ratio = unk_ratio(rows, unk_id)
    return {
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
        "unk_ratio": round(ratio, 4),
        "ok": ratio <= MAX_UNK_RATIO,
    }


def assert_sane(tokenizer, samples: Sequence[Sequence[str]]) -> None:
    """Hentikan proses kalau tokenizer jelas rusak—lebih baik daripada training sia-sia."""
    info = probe(tokenizer, samples)
    if not info["ok"]:
        raise RuntimeError(
            f"tokenizer tidak layak dipakai: {info['unk_ratio']:.0%} token menjadi "
            f"[UNK] (batas {MAX_UNK_RATIO:.0%}), vocab={info['vocab_size']}. "
            f"Cek apakah vocab.txt/spiece.model benar-benar terunduh."
        )
