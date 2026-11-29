"""Loader NERGrit tanpa dataset script.

Kenapa modul ini ada: repo `grit-id/id_nergrit_corpus` di HuggingFace **tidak
berisi data**, hanya berisi script `id_nergrit_corpus.py` yang mengunduh arsip
dari GitHub. Sejak `datasets>=4.0`, script seperti itu ditolak:

    RuntimeError: Dataset scripts are no longer supported, but found ...

Solusinya bukan menurunkan versi `datasets` (rapuh jangka panjang), tetapi
mengambil arsipnya langsung dan mem-parse format CoNLL-nya sendiri. Formatnya
sederhana: satu `token<TAB>tag` per baris, kalimat dipisah baris kosong.

Jalankan untuk mengunduh + cek statistik:
    python -m src.nergrit
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

#: Sumber arsip, diambil dari _URLs pada script dataset aslinya.
ARCHIVE_URLS: Tuple[str, ...] = (
    "https://github.com/cahya-wirawan/indonesian-language-models/"
    "raw/master/data/nergrit-corpus_20190726_corrected.tgz",
    "https://cloud.uncool.ai/index.php/s/2QEcMrgwkjMAo4o/download",
)

ARCHIVE_NAME = "nergrit-corpus_20190726_corrected.tgz"

#: split -> akhiran nama file di dalam arsip
SPLIT_SUFFIX: Dict[str, str] = {
    "train": "ner/data/train_corrected.txt",
    "validation": "ner/data/valid_corrected.txt",
    "test": "ner/data/test_corrected.txt",
}


# --------------------------------------------------------------------------- #
# Unduh
# --------------------------------------------------------------------------- #

def download_archive(dest: Path, urls: Sequence[str] = ARCHIVE_URLS) -> Path:
    """Unduh arsip NERGrit ke ``dest`` (lewati jika sudah ada)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_error: Optional[Exception] = None
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"[nergrit] unduh: {url}")
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size < 1024:
                raise ValueError("berkas terlalu kecil, kemungkinan halaman error")
            tmp.replace(dest)
            print(f"[nergrit] tersimpan: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        except Exception as exc:  # noqa: BLE001 - coba mirror berikutnya
            last_error = exc
            print(f"[nergrit] gagal: {exc}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(
        f"semua sumber gagal diunduh. Error terakhir: {last_error}"
    )


# --------------------------------------------------------------------------- #
# Parse CoNLL
# --------------------------------------------------------------------------- #

def read_conll(text: str) -> List[Dict[str, List[str]]]:
    """Parse teks CoNLL menjadi daftar kalimat.

    Baris dengan tepat dua kolom = satu token. Baris lain = batas kalimat.

    >>> read_conll("Budi\tB-PER\npergi\tO\n\nSiti\tB-PER\n")
    [{'tokens': ['Budi', 'pergi'], 'ner_tags': ['B-PER', 'O']}, {'tokens': ['Siti'], 'ner_tags': ['B-PER']}]
    """
    rows: List[Dict[str, List[str]]] = []
    tokens: List[str] = []
    tags: List[str] = []

    def flush() -> None:
        nonlocal tokens, tags
        if tokens:
            rows.append({"tokens": tokens, "ner_tags": tags})
        tokens, tags = [], []

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            tokens.append(parts[0])
            tags.append(parts[1])
        else:
            flush()
    flush()
    return rows


def _iter_archive(path: Path) -> Iterator[Tuple[str, str]]:
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            handle = tf.extractfile(member)
            if handle is None:
                continue
            yield member.name, handle.read().decode("utf-8", errors="replace")


def load_nergrit(data_dir: str = "data/raw/nergrit",
                 download: bool = True) -> Dict[str, List[Dict[str, List[str]]]]:
    """Kembalikan ``{"train": [...], "validation": [...], "test": [...]}``."""
    data_path = Path(data_dir)
    archive = data_path / ARCHIVE_NAME

    if archive.exists():
        pass
    elif download:
        download_archive(archive)
    else:
        raise FileNotFoundError(
            f"{archive} tidak ada. Jalankan: python -m src.nergrit"
        )

    wanted = {suffix: split for split, suffix in SPLIT_SUFFIX.items()}
    found: Dict[str, List[Dict[str, List[str]]]] = {}

    for name, content in _iter_archive(archive):
        for suffix, split in wanted.items():
            if name.endswith(suffix):
                found[split] = read_conll(content)

    missing = set(SPLIT_SUFFIX) - set(found)
    if missing:
        raise RuntimeError(
            f"split tidak ditemukan di dalam arsip: {sorted(missing)}. "
            f"Struktur arsip mungkin berubah."
        )
    return found


def stats(splits: Dict[str, List[Dict[str, List[str]]]]) -> Dict[str, dict]:
    """Ringkasan jumlah kalimat dan sebaran label per split."""
    out: Dict[str, dict] = {}
    for split, rows in splits.items():
        labels: Dict[str, int] = {}
        for row in rows:
            for tag in row["ner_tags"]:
                labels[tag] = labels.get(tag, 0) + 1
        out[split] = {
            "sentences": len(rows),
            "letters": sum(len(r["tokens"]) for r in rows),
            "distinct_labels": len(labels),
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Unduh & periksa NERGrit (tanpa HF script)")
    ap.add_argument("--data-dir", default="data/raw/nergrit")
    args = ap.parse_args(argv)

    splits = load_nergrit(args.data_dir)
    for split, info in stats(splits).items():
        print(f"{split:11s} {info['sentences']:6d} kalimat  "
              f"{info['letters']:7d} token  {info['distinct_labels']} label unik")

    first = splits["train"][0]
    print("\ncontoh:", " ".join(first["tokens"][:14]), "...")
    print("label :", " ".join(t for t in first["ner_tags"][:14]))


if __name__ == "__main__":  # pragma: no cover
    main()
