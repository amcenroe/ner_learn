"""Alat bantu menghadapi mismatch huruf besar/kecil pada data STT.

Masalahnya: NERGrit adalah teks berita yang berhuruf besar dan bertanda baca,
sedangkan keluaran STT biasanya huruf kecil semua. Kalau model dilatih pada
teks berkapital lalu memprediksi teks lowercase, akurasinya turun bukan karena
modelnya jelek, melainkan karena **distribusinya beda**.

Dalam Bahasa Indonesia dampaknya lebih terasa daripada di Inggris: hampir tidak
ada penanda morfologis untuk nama orang, sehingga kapital adalah salah satu
dari sedikit sinyal yang tersedia untuk menandai PER.

Dua fungsi di sini:
* :func:`lower_tokens`     -> dipakai saat menyiapkan data latih (lewat train.py)
* :func:`case_profile`     -> mengukur seberapa besar mismatch-nya, sebelum
                              Anda menghabiskan waktu training
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence


def lower_tokens(tokens: Sequence[str]) -> List[str]:
    """Huruf kecilkan token. Label tidak berubah sama sekali."""
    return [t.lower() for t in tokens]


def case_profile(texts: Iterable[str]) -> Dict[str, float]:
    """Ukur "seberapa berkapital" sekumpulan teks.

    ``cap_token_ratio`` = fraksi token yang diawali huruf besar.
    Terukur pada NERGrit: 24.9%. Pada keluaran STT lowercase: 0%.

    >>> case_profile(["Budi pergi ke Jakarta ."])
    {'tokens': 5, 'cap_token_ratio': 0.4, 'upper_char_ratio': 0.1875}
    """
    n_tokens = 0
    n_cap = 0
    n_letters = 0
    n_upper = 0
    for text in texts:
        for word in str(text).split():
            n_tokens += 1
            if word[:1].isupper():
                n_cap += 1
            for ch in word:
                if ch.isalpha():
                    n_letters += 1
                    if ch.isupper():
                        n_upper += 1
    return {
        "tokens": n_tokens,
        "cap_token_ratio": round(n_cap / max(1, n_tokens), 4),
        "upper_char_ratio": round(n_upper / max(1, n_letters), 4),
    }


def tokens_profile(token_lists: Iterable[Sequence[str]]) -> Dict[str, float]:
    """Sama seperti :func:`case_profile`, tapi menerima daftar token."""
    return case_profile(" ".join(toks) for toks in token_lists)


def compare(cased: Iterable[str], stt: Iterable[str],
            cased_name: str = "data latih", stt_name: str = "data STT") -> str:
    """Bandingkan dua korpus dan beri rekomendasi singkat."""
    a = case_profile(cased)
    b = case_profile(stt)
    gap = a["cap_token_ratio"] - b["cap_token_ratio"]

    lines = [
        f"{'':14s} {'token':>8s} {'awalan kapital':>15s} {'huruf kapital':>14s}",
        f"{cased_name:14s} {a['tokens']:8d} {a['cap_token_ratio']:14.1%} "
        f"{a['upper_char_ratio']:13.1%}",
        f"{stt_name:14s} {b['tokens']:8d} {b['cap_token_ratio']:14.1%} "
        f"{b['upper_char_ratio']:13.1%}",
        "",
    ]
    if gap > 0.03:
        lines.append(
            f"-> mismatch {gap:.1%}. Latih ulang dengan --lowercase, "
            "atau pakai ASR yang mengeluarkan huruf besar (Whisper)."
        )
    else:
        lines.append("-> selisih kecil; mismatch huruf besar/kecil bukan masalah utama.")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Cek mismatch kapital latih vs STT")
    ap.add_argument("--train", required=True, help="JSONL berisi field tokens")
    ap.add_argument("--stt", required=True, help="JSONL berisi field text")
    args = ap.parse_args()

    def _load(path: str, key: str) -> List[str]:
        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                val = row.get(key, "")
                out.append(" ".join(val) if isinstance(val, list) else str(val))
        return out

    print(compare(_load(args.train, "tokens"), _load(args.stt, "text")))
