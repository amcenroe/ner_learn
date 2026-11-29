"""Normalisasi teks hasil STT Bahasa Indonesia.

Langkah terpenting di sini adalah :func:`normalize_numbers`, yang mengubah angka
yang dieja menjadi digit. Tanpa langkah ini, regex PII tidak akan pernah cocok
dengan "NIK tiga dua nol empat ...". Ini penyumbang kenaikan recall terbesar di
seluruh pipeline, dan sama sekali bukan pekerjaan model.

Contoh:
    >>> normalize_numbers("nomornya nol delapan satu dua tiga empat lima")
    'nomornya 0812345'
    >>> normalize_numbers("rekening dua ratus lima puluh ribu")
    'rekening 250000'
    >>> normalize_numbers("tanggal lahir dua puluh satu juni seribu sembilan ratus enam puluh satu")
    'tanggal lahir 21 juni 1961'

Catatan desain:
    Membaca digit satu per satu ("nol delapan satu dua") dan membaca bilangan
    ("dua ratus lima puluh") adalah dua hal berbeda. Aturannya:

    1. Jika deret kata seluruhnya digit dan panjangnya >= ``digit_run_min``
       (default 3), gabungkan sebagai string digit.
    2. Jika deret dimulai dengan "nol"/"kosong" dan sisanya digit, gabungkan
       sebagai string digit berapa pun panjangnya (kasus nomor telepon).
    3. Selain itu, baca sebagai bilangan biasa (ada "puluh"/"ratus"/"ribu"/...).
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Kosakata
# --------------------------------------------------------------------------- #

DIGIT_WORDS = {
    "nol": 0, "kosong": 0, "sifir": 0,
    "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
    "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9,
}

#: Awalan "se-" yang menempel. Diperluas dulu sebelum parsing.
_SE_WORDS = {
    "sepuluh": ("satu", "puluh"),
    "sebelas": ("satu", "belas"),
    "seratus": ("satu", "ratus"),
    "seribu": ("satu", "ribu"),
}

BELOW_MARKERS = {"puluh", "ratus", "belas"}

SCALE_WORDS = {
    "ribu": 1_000,
    "juta": 1_000_000,
    "miliar": 1_000_000_000,
    "milyar": 1_000_000_000,
    "triliun": 1_000_000_000_000,
}

NUMBER_WORDS = set(DIGIT_WORDS) | set(_SE_WORDS) | BELOW_MARKERS | set(SCALE_WORDS)

_TOKEN_RE = re.compile(r"[A-Za-z]+")
_FILLER_RE = re.compile(r"^(?:e+|a+|h+m+|e+m+|hehe+|haha+)$")


# --------------------------------------------------------------------------- #
# Parsing bilangan
# --------------------------------------------------------------------------- #

def _expand_se(words: Sequence[str]) -> List[str]:
    out: List[str] = []
    for w in words:
        if w in _SE_WORDS:
            out.extend(_SE_WORDS[w])
        else:
            out.append(w)
    return out


def _below_1000(words: Sequence[str]) -> Optional[int]:
    """Parse deret kata menjadi bilangan < 1000. None jika ada kata asing."""
    total = 0
    cur = 0
    for w in words:
        if w == "ratus":
            cur = (cur or 1) * 100
            total += cur
            cur = 0
        elif w == "puluh":
            cur = (cur or 1) * 10
            total += cur
            cur = 0
        elif w == "belas":
            cur = (cur or 1) + 10
            total += cur
            cur = 0
        elif w in DIGIT_WORDS:
            cur += DIGIT_WORDS[w]
        else:
            return None
    return total + cur


def words_to_int(words: Sequence[str]) -> Optional[int]:
    """Baca deret kata sebagai bilangan.

    >>> words_to_int(["dua", "ratus", "lima", "puluh", "ribu"])
    250000
    >>> words_to_int(["sembilan", "belas"])
    19
    >>> words_to_int(["seratus", "dua", "puluh", "lima", "ribu"])
    125000
    """
    norm = _expand_se([w.lower() for w in words])
    if not norm:
        return None
    total = 0
    chunk: List[str] = []
    for w in norm:
        if w in SCALE_WORDS:
            sub = _below_1000(chunk)
            if sub is None:
                return None
            total += (sub or 1) * SCALE_WORDS[w]
            chunk = []
        elif w in DIGIT_WORDS or w in BELOW_MARKERS:
            chunk.append(w)
        else:
            return None
    sub = _below_1000(chunk)
    if sub is None:
        return None
    return total + sub


def words_to_digitstring(words: Sequence[str]) -> Optional[str]:
    """Baca deret kata sebagai deret digit satu per satu.

    >>> words_to_digitstring(["nol", "delapan", "satu", "dua"])
    '0812'
    """
    out = []
    for w in words:
        if w not in DIGIT_WORDS:
            return None
        out.append(str(DIGIT_WORDS[w]))
    return "".join(out) if out else None


# --------------------------------------------------------------------------- #
# Deteksi deret angka di dalam teks
# --------------------------------------------------------------------------- #

def _number_runs(text: str) -> List[Tuple[int, int, List[str]]]:
    """Temukan deret token angka yang berdampingan (dipisah spasi saja)."""
    tokens = [(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
    runs: List[Tuple[int, int, List[str]]] = []
    cur_words: List[str] = []
    cur_start = cur_end = 0

    def flush() -> None:
        nonlocal cur_words
        if cur_words:
            runs.append((cur_start, cur_end, cur_words))
        cur_words = []

    for word, start, end in tokens:
        is_num = word in NUMBER_WORDS
        if not is_num:
            flush()
            continue
        if cur_words and text[cur_end:start].strip() != "":
            flush()  # ada tanda baca di antara -> deret terputus
        if not cur_words:
            cur_start = start
        cur_words.append(word)
        cur_end = end
    flush()
    return runs


def _run_to_text(words: Sequence[str], digit_run_min: int) -> Optional[str]:
    """Ubah satu deret kata angka menjadi representasi teks."""
    norm = [w for w in (x.lower() for x in words)]
    if not norm:
        return None

    pure_digits = all(w in DIGIT_WORDS for w in norm)
    starts_with_zero = norm[0] in ("nol", "kosong", "sifir")

    # Aturan 2: "nol delapan satu ..." selalu deret digit (nomor telepon).
    if pure_digits and starts_with_zero:
        return words_to_digitstring(norm)

    # Aturan 1: deret digit panjang -> gabungkan sebagai digit.
    if pure_digits:
        if len(norm) >= max(1, digit_run_min):
            return words_to_digitstring(norm)
        return _safe_int(norm)

    # Aturan 3: baca sebagai bilangan.
    return _safe_int(norm)


def _safe_int(norm: Sequence[str]) -> Optional[str]:
    val = words_to_int(norm)
    return None if val is None else str(val)


def normalize_numbers(text: str, digit_run_min: int = 3) -> str:
    """Ganti angka yang dieja dengan digit. Rentang yang tidak bisa di-parse
    dibiarkan apa adanya (tidak pernah menimbulkan error)."""
    if not text:
        return text
    pieces: List[str] = []
    cursor = 0
    for start, end, words in _number_runs(text):
        replacement = _run_to_text(words, digit_run_min)
        if replacement is None:
            continue
        pieces.append(text[cursor:start])
        pieces.append(replacement)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


# --------------------------------------------------------------------------- #
# Pembersihan ringan dari artefak STT
# --------------------------------------------------------------------------- #

def strip_fillers(text: str) -> str:
    """Buang filler yang jelas bukan kata: "eee", "emm", "hmm", "hehe".

    Sengaja sangat konservatif: hanya token yang seluruhnya terdiri dari satu
    huruf berulang. Nama seperti "Eka" atau "Aan" tidak tersentuh.
    """
    if not text:
        return text
    out = _TOKEN_RE.sub(
        lambda m: "" if _FILLER_RE.match(m.group(0).lower()) else m.group(0), text
    )
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def normalize_text(text: str, *, digit_run_min: int = 3,
                   remove_fillers: bool = True) -> str:
    """Pipeline normalisasi lengkap untuk satu transkrip STT."""
    if remove_fillers:
        text = strip_fillers(text)
    text = normalize_numbers(text, digit_run_min=digit_run_min)
    return text


if __name__ == "__main__":  # pragma: no cover
    import sys

    for line in sys.stdin:
        print(normalize_text(line.rstrip("\n")))
