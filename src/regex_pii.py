"""Deteksi PII terstruktur dengan regex + validator.

Bagian ini bukan "pemanasan" sebelum model — ini tulang punggung produksi.
Untuk NIK, nomor HP, email, rekening, dan NPWP, regex lebih akurat daripada
model mana pun karena formatnya eksak, dan regex juga ikut memperbaiki batas
span yang dipotong model.

Validator penting untuk menekan false positive: deret 16 digit baru dianggap
NIK kalau kode provinsi dan tanggal lahirnya masuk akal.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

from .spans import Span, resolve_overlaps

# --------------------------------------------------------------------------- #
# Pola
# --------------------------------------------------------------------------- #

#: 16 digit, boleh dikelompokkan 4-4-4-4 dengan spasi/titik/strip.
NIK_RE = re.compile(
    r"(?<!\d)(?:\d{16}|\d{4}(?:[ .-]\d{4}){3})(?!\d)"
)

#: 0/62 + 7..13 digit dengan pemisah opsional. Divalidasi setelahnya.
_PHONE_CANDIDATE_RE = re.compile(r"(?<![\d+])(?:\+62|62|0)(?:[ .-]?\d){7,13}(?!\d)")

#: TLD harus huruf, dan titik di akhir kalimat tidak boleh ikut tertelan.
EMAIL_RE = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}(?![\w-])"
)

#: NPWP format lama, bertitik — tidak ambigu, boleh tanpa cue.
_NPWP_DOTTED_RE = re.compile(r"(?<!\d)\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}(?!\d)")

#: NPWP format baru (15/16 digit polos) — WAJIB ada cue, karena kalau tidak
#: akan bertabrakan dengan NIK yang juga 16 digit.
_NPWP_CUE_RE = re.compile(
    r"npwp\s*(?:nomor|no\.?|:)?\s*((?:\d[ .-]?){14,15}\d)", re.IGNORECASE
)

_BANK_CUE_RE = re.compile(
    r"(?:no\.?\s*mor\s*)?(?:rekening|rek\.?|norek)\s*"
    r"(?:bank\s*)?(?:bca|bri|bni|mandiri|bsi|bjb|cimb|niaga|permata|danamon|btn|"
    r"jago|seabank|jenius)?\s*(?:nomor|no\.?|:)?\s*"
    r"((?:\d[ .-]?){7,16}\d)",
    re.IGNORECASE,
)

_POSTAL_CUE_RE = re.compile(
    r"(?:kode\s*pos|kodepos)\s*(?:adalah|:)?\s*(\d{5})(?!\d)", re.IGNORECASE
)

_PLATE_CUE_RE = re.compile(
    r"(?:plat|nopol|nomor\s*politik)\s*(?:nomor|nomer)?\s*"
    r"(?:saya|aku|ku|andaku)?\s*"
    r"([A-Za-z]{1,2}\s?\d{1,4}\s?[A-Za-z]{1,3})",
    re.IGNORECASE,
)

#: Email yang diucapkan: "siti titik rahma at contoh titik com".
_SPOKEN_EMAIL_RE = re.compile(
    r"\b([\w]+(?:\s+titik\s+[\w]+)+)\s+(?:at|et|@)\s+([\w]+(?:\s+titik\s+[\w]+)+)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #

def only_digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def validate_nik(digits: str) -> bool:
    """Cek struktur NIK: kode provinsi + tanggal lahir.

    Format: PP KK CC DD MM YY NNNN
    Tanggal lahir ditambah 40 untuk perempuan, jadi DD bisa 41..71.

    >>> validate_nik("3204012509900001")   # Jawa Barat, 25-09-1990
    True
    >>> validate_nik("1234567890123456")   # provinsi 12 valid, tgl 78 invalid
    False
    """
    if len(digits) != 16 or not digits.isdigit():
        return False
    prov = int(digits[0:2])
    if not 11 <= prov <= 94:
        return False
    dd = int(digits[6:8])
    mm = int(digits[8:10])
    if dd > 40:
        dd -= 40  # perempuan
    return 1 <= dd <= 31 and 1 <= mm <= 12


def normalize_phone(raw: str) -> str:
    """Kembalikan bentuk lokal 08xx.

    >>> normalize_phone("+62 812-3456-7890")
    '08123456789'
    """
    d = only_digits(raw)
    if d.startswith("62"):
        d = "0" + d[2:]
    return d


def validate_phone(local: str) -> bool:
    """Nomor seluler Indonesia: 08 + 8..11 digit."""
    return bool(re.fullmatch(r"08[1-9]\d{6,10}", local))


def validate_email(raw: str) -> bool:
    local, _, domain = raw.partition("@")
    if not local or not domain:
        return False
    tld = domain.rsplit(".", 1)[-1]
    return 2 <= len(tld) <= 24 and tld.isalpha()


# --------------------------------------------------------------------------- #
# Ekstraksi
# --------------------------------------------------------------------------- #

def _find_nik(text: str) -> List[Span]:
    out = []
    for m in NIK_RE.finditer(text):
        if validate_nik(only_digits(m.group(0))):
            out.append(Span(m.start(), m.end(), "NIK", "regex"))
    return out


def _find_phone(text: str) -> List[Span]:
    out = []
    for m in _PHONE_CANDIDATE_RE.finditer(text):
        if validate_phone(normalize_phone(m.group(0))):
            out.append(Span(m.start(), m.end(), "PHONE", "regex"))
    return out


def _find_email(text: str) -> List[Span]:
    out = []
    for m in EMAIL_RE.finditer(text):
        raw = m.group(0).rstrip(".")
        if validate_email(raw):
            out.append(Span(m.start(), m.start() + len(raw), "EMAIL", "regex"))
    return out


def _find_npwp(text: str) -> List[Span]:
    out = [Span(m.start(), m.end(), "NPWP", "regex")
           for m in _NPWP_DOTTED_RE.finditer(text)]
    for m in _NPWP_CUE_RE.finditer(text):
        if 15 <= len(only_digits(m.group(1))) <= 16:
            lead = len(m.group(1)) - len(m.group(1).lstrip(" .-"))
            out.append(Span(m.start(1) + lead, m.end(1), "NPWP", "regex"))
    return out


def _find_bankacc(text: str) -> List[Span]:
    out = []
    for m in _BANK_CUE_RE.finditer(text):
        digits = only_digits(m.group(1))
        if 8 <= len(digits) <= 16:
            # geser start ke awal angka agar nomor rekening yang disamarkan,
            # bukan kata "rekening"-nya.
            lead = len(m.group(1)) - len(m.group(1).lstrip(" .-"))
            start = m.start(1) + lead
            out.append(Span(start, m.end(1), "BANKACC", "regex"))
    return out


def _find_postal(text: str) -> List[Span]:
    return [Span(m.start(1), m.end(1), "ADDR", "regex")
            for m in _POSTAL_CUE_RE.finditer(text)]


def _find_plate(text: str) -> List[Span]:
    return [Span(m.start(1), m.end(1), "PLATE", "regex")
            for m in _PLATE_CUE_RE.finditer(text)]


def resolve_spoken_emails(text: str) -> str:
    """Ubah email yang dieja menjadi bentuk normal.

    >>> resolve_spoken_emails("email saya budi titik santoso at gmail titik com")
    'email saya budi.santoso@gmail.com'
    """
    def _join(m: "re.Match") -> str:
        local = re.sub(r"\s+titik\s+", ".", m.group(1).strip(), flags=re.IGNORECASE)
        domain = re.sub(r"\s+titik\s+", ".", m.group(2).strip(), flags=re.IGNORECASE)
        return f"{local}@{domain}"

    return _SPOKEN_EMAIL_RE.sub(_join, text)


def find_regex_spans(text: str) -> List[Span]:
    """Semua span PII terstruktur dalam satu teks, sudah tanpa tumpang tindih.

    Duplikat bisa muncul (mis. NPWP bertitik yang juga cocok dengan pola cue),
    jadi hasil selalu di-resolve dulu.
    """
    if not text:
        return []
    spans: List[Span] = []
    spans += _find_email(text)
    spans += _find_nik(text)
    spans += _find_phone(text)
    spans += _find_npwp(text)
    spans += _find_bankacc(text)
    spans += _find_postal(text)
    spans += _find_plate(text)
    return resolve_overlaps(spans)


def redact_structured(text: str) -> str:
    """Sisakan hanya PII terstruktur yang disamarkan (untuk debugging cepat)."""
    from .spans import resolve_overlaps

    spans = resolve_overlaps(find_regex_spans(text))
    out = text
    for sp in sorted(spans, key=lambda s: s.start, reverse=True):
        out = out[:sp.start] + f"<{sp.label}>" + out[sp.end:]
    return out
