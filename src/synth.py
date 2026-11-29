"""Generator kalimat sintetis berisi PII.

Kenapa perlu: NERGrit punya PER/ORG/GPE/LOC/DAT, tetapi **tidak punya** ADDR,
NIK, PHONE, EMAIL, BANKACC, atau NPWP sama sekali. Jadi untuk tipe-tipe itu
Anda harus membuat datanya sendiri.

Pendekatan template ini memang dangkal — model yang dilatih di atasnya akan
kuat pada teks berbentuk formulir dan lemah pada prosa bebas. Itu keterbatasan
yang harus Anda sadari (lihat README), tetapi cukup untuk mengajarkan model
*bentuk* entitas dan batas span-nya.

Jalankan:
    python -m src.synth --n 5000 --out data/synthetic/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .labels import LABEL2ID

# --------------------------------------------------------------------------- #
# Kosakata
# --------------------------------------------------------------------------- #

FIRST_NAMES = [
    "Budi", "Siti", "Agus", "Dewi", "Joko", "Rina", "Andi", "Sri", "Hendra",
    "Maya", "Bambang", "Fitri", "Eko", "Nur", "Yusuf", "Indah", "Rizki",
    "Ayu", "Dian", "Fajar", "Wati", "Hadi", "Sari", "Tono", "Lestari",
    "Iwan", "Mega", "Arif", "Putri", "Bayu", "Ratna", "Doni", "Kartika",
]

LAST_NAMES = [
    "Santoso", "Wijaya", "Kusuma", "Nugroho", "Pratama", "Hidayat", "Saputra",
    "Ramadhan", "Setiawan", "Halim", "Simanjuntak", "Sitompul", "Purnomo",
    "Maulana", "Anggraeni", "Susanto", "Gunawan", "Permana",
]

CITIES = [
    "Jakarta", "Bandung", "Surabaya", "Medan", "Semarang", "Makassar",
    "Yogyakarta", "Denpasar", "Palembang", "Balikpapan", "Malang", "Bogor",
    "Depok", "Tangerang", "Bekasi", "Padang", "Pekanbaru", "Banjarmasin",
    "Manado", "Solo", "Cirebon", "Sidoarjo",
]

STREETS = [
    "Merdeka", "Sudirman", "Gatot Subroto", "Malioboro", "Ahmad Yani",
    "Diponegoro", "Cendrawasih", "Melati", "Kenanga", "Pahlawan",
    "Kartini", "Veteran", "Pemuda", "Juanda", "Asia Afrika",
]

KELURAHAN = ["Sukamaju", "Cibaduyut", "Tanjungsari", "Mekarjaya", "Karangasem"]
KECAMATAN = ["Coblong", "Sukajadi", "Lowokwaru", "Cilandak", "Gubeng"]

BANKS = ["BCA", "BRI", "BNI", "Mandiri", "BSI", "CIMB Niaga", "Permata"]

DOMAINS = ["gmail.com", "yahoo.co.id", "contoh.co.id", "mail.com", "perusahaan.id"]

PROVINCES = ["11", "12", "13", "14", "15", "16", "17", "18", "19", "21",
             "31", "32", "33", "34", "35", "36", "51", "52", "61", "62",
             "63", "64", "71", "72", "73", "74", "75", "76", "81", "82",
             "91", "94"]

MONTHS = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
          "Agustus", "September", "Oktober", "November", "Desember"]

FILLERS = ["", "", "", "", "eee", "gini", "anu", "jadi", "hmm"]

_TOKEN_RE = re.compile(r"\d+|[^\W\d_]+|[^\w\s]")
_ALNUM_RE = re.compile(r"[^\W_]")


# --------------------------------------------------------------------------- #
# Pembangun kalimat
# --------------------------------------------------------------------------- #

class _Sentence:
    """Rakit kalimat sambil mencatat span PII secara otomatis."""

    def __init__(self) -> None:
        self.parts: List[Tuple[str, Optional[str]]] = []

    def add(self, text: str, label: Optional[str] = None) -> "_Sentence":
        if text:
            self.parts.append((text, label))
        return self

    def build(self) -> Dict[str, object]:
        text = ""
        spans: List[Tuple[int, int, str]] = []
        for piece, label in self.parts:
            if text and piece[0] not in ",.!?;:":
                text += " "
            start = len(text)
            text += piece
            if label:
                spans.append((start, len(text), label))

        tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
        tags = ["O"] * len(tokens)
        for ss, se, label in spans:
            idx = [i for i, (_, ts, te) in enumerate(tokens) if ts >= ss and te <= se]
            # Buang tanda baca di tepi span: pada "Jl. Veteran", "." bukan bagian
            # ADDR. Tapi "@" di tengah email tetap dianggap bagian EMAIL, supaya
            # rangkaian B-/I- tidak terputus oleh token O.
            while idx and not _ALNUM_RE.search(tokens[idx[0]][0]):
                idx.pop(0)
            while idx and not _ALNUM_RE.search(tokens[idx[-1]][0]):
                idx.pop()
            if not idx:
                continue
            tags[idx[0]] = f"B-{label}"
            for i in idx[1:]:
                tags[i] = f"I-{label}"

        return {
            "text": text,
            "tokens": [t[0] for t in tokens],
            "ner_tags": [LABEL2ID[t] for t in tags],
            "spans": [{"start": s, "end": e, "label": l} for s, e, l in spans],
        }


# --------------------------------------------------------------------------- #
# Pembangkit nilai PII
# --------------------------------------------------------------------------- #

def gen_nik(rng: random.Random) -> str:
    prov = rng.choice(PROVINCES)
    kab = f"{rng.randint(1, 40):02d}"
    kec = f"{rng.randint(1, 30):02d}"
    dd = rng.randint(1, 28) + (40 if rng.random() < 0.5 else 0)
    mm = rng.randint(1, 12)
    yy = rng.randint(60, 99)
    ser = f"{rng.randint(0, 9999):04d}"
    return f"{prov}{kab}{kec}{dd:02d}{mm:02d}{yy:02d}{ser}"


def gen_phone(rng: random.Random) -> str:
    prefix = rng.choice(["0812", "0813", "0821", "0857", "0878", "0896", "0811"])
    body = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(5, 7)))
    return prefix + body


def gen_intl_phone(rng: random.Random) -> str:
    local = gen_phone(rng)
    return "+62 " + local[1:4] + "-" + local[4:8] + "-" + local[8:]


def gen_email(rng: random.Random) -> str:
    first = rng.choice(FIRST_NAMES).lower()
    last = rng.choice(LAST_NAMES).lower()
    sep = rng.choice([".", "_", ""])
    return f"{first}{sep}{last}@{rng.choice(DOMAINS)}"


def gen_dob(rng: random.Random) -> str:
    return f"{rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.randint(1955, 2005)}"


def gen_address(rng: random.Random) -> str:
    street = rng.choice(STREETS)
    no = rng.randint(1, 250)
    rt = rng.randint(1, 12)
    rw = rng.randint(1, 12)
    style = rng.random()
    if style < 0.4:
        return f"Jl. {street} No. {no}, RT {rt:02d}/RW {rw:02d}"
    if style < 0.7:
        return (f"Jl. {street} No. {no}, RT {rt:02d}/RW {rw:02d}, "
                f"Kel. {rng.choice(KELURAHAN)}, Kec. {rng.choice(KECAMATAN)}")
    return f"Jl. {street} No. {no}"


def gen_bankacc(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(10, 13)))


def gen_npwp(rng: random.Random) -> str:
    return (f"{rng.randint(0, 99):02d}.{rng.randint(0, 999):03d}."
            f"{rng.randint(0, 999):03d}.{rng.randint(0, 9)}-"
            f"{rng.randint(0, 999):03d}.{rng.randint(0, 999):03d}")


def gen_plate(rng: random.Random) -> str:
    area = rng.choice(["B", "D", "AB", "L", "N", "H", "F", "KT"])
    num = rng.randint(1, 9999)
    suffix = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
    return f"{area} {num} {suffix}"


# --------------------------------------------------------------------------- #
# Template
# --------------------------------------------------------------------------- #

def _person(rng: random.Random) -> str:
    if rng.random() < 0.55:
        return rng.choice(FIRST_NAMES)
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _title(rng: random.Random) -> str:
    return rng.choice(["Bapak", "Ibu", "Pak", "Bu", "Mas", "Mbak", ""])


TEMPLATES: List[Callable[[_Sentence, random.Random], None]] = [
    lambda s, r: s.add("Halo,").add("nama saya").add(_person(r), "PER")
                  .add(", nomor HP saya").add(gen_phone(r), "PHONE").add("."),
    lambda s, r: s.add("Nama").add(_person(r), "PER").add("NIK").add(gen_nik(r), "NIK")
                  .add("ya Pak."),
    lambda s, r: s.add("Saya").add(_person(r), "PER").add("tinggal di")
                  .add(gen_address(r), "ADDR").add(",").add(r.choice(CITIES), "LOC")
                  .add("."),
    lambda s, r: s.add("Alamat lengkap").add(gen_address(r), "ADDR").add(",")
                  .add(r.choice(CITIES), "LOC").add(", kode pos")
                  .add(f"{r.randint(10000, 99999)}", "ADDR").add("."),
    lambda s, r: s.add("Silakan kirim ke").add(gen_email(r), "EMAIL").add("atau")
                  .add("hubungi").add(gen_phone(r), "PHONE").add("."),
    lambda s, r: s.add("Tanggal lahir saya").add(gen_dob(r), "DOB").add(", alamat di")
                  .add(gen_address(r), "ADDR").add("."),
    lambda s, r: s.add("Nomor rekening").add(gen_bankacc(r), "BANKACC").add("di")
                  .add(r.choice(BANKS)).add("atas nama").add(_person(r), "PER")
                  .add("."),
    lambda s, r: s.add("NIK").add(gen_nik(r), "NIK").add("nama").add(_person(r), "PER")
                  .add("lahir").add(gen_dob(r), "DOB").add("di").add(r.choice(CITIES), "LOC")
                  .add("."),
    lambda s, r: s.add("Ini").add(_person(r), "PER").add("HP").add(gen_phone(r), "PHONE")
                  .add("email").add(gen_email(r), "EMAIL")
                  .add("rekening").add(gen_bankacc(r), "BANKACC").add("."),
    lambda s, r: s.add("NPWP saya").add(gen_npwp(r), "NPWP").add("dan NIK")
                  .add(gen_nik(r), "NIK").add("."),
    lambda s, r: s.add("Saya").add(_person(r), "PER").add("dari").add(r.choice(CITIES), "LOC")
                  .add("mau tanya soal rekening").add(gen_bankacc(r), "BANKACC").add("."),
    lambda s, r: s.add("Hubungi").add(_person(r), "PER").add("di")
                  .add(gen_intl_phone(r), "PHONE").add("untuk info rekening")
                  .add(gen_bankacc(r), "BANKACC").add("."),
    lambda s, r: s.add("Plat nomor saya").add(gen_plate(r), "PLATE").add("nama")
                  .add(_person(r), "PER").add("."),
    lambda s, r: s.add("Saya lahir di").add(r.choice(CITIES), "LOC").add("pada")
                  .add(gen_dob(r), "DOB").add(", tinggal di").add(gen_address(r), "ADDR")
                  .add("."),
    lambda s, r: s.add(_title(r)).add(_person(r), "PER").add("bisa dihubungi di")
                  .add(gen_phone(r), "PHONE").add("atau").add(gen_email(r), "EMAIL")
                  .add("."),
    lambda s, r: s.add("Data saya:").add("nama").add(_person(r), "PER").add("NIK")
                  .add(gen_nik(r), "NIK").add("alamat").add(gen_address(r), "ADDR")
                  .add("."),
    lambda s, r: s.add("Untuk pengiriman ke").add(gen_address(r), "ADDR").add(",")
                  .add(r.choice(CITIES), "LOC").add("kode pos")
                  .add(f"{r.randint(10000, 99999)}", "ADDR").add("ya."),
    lambda s, r: s.add("Bisa minta tolong hubungi").add(_person(r), "PER").add("nomornya")
                  .add(gen_phone(r), "PHONE").add("terima kasih."),
]


def generate(n: int, seed: int = 13) -> List[Dict[str, object]]:
    """Hasilkan ``n`` kalimat sintetis berlabel BIO."""
    rng = random.Random(seed)
    out: List[Dict[str, object]] = []
    for _ in range(n):
        s = _Sentence()
        filler = rng.choice(FILLERS)
        if filler:
            s.add(filler)
        rng.choice(TEMPLATES)(s, rng)
        out.append(s.build())
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Generator data PII sintetis (Bahasa Indonesia)")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data/synthetic/train.jsonl")
    args = ap.parse_args(argv)

    rows = generate(args.n, args.seed)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} kalimat -> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
