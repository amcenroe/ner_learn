"""Adaptor kecil untuk perbedaan API antar versi transformers.

Masalah nyata: ``TrainingArguments`` berubah antar versi mayor. Contoh yang
sudah kita temui:

* transformers 4.46 mengganti ``evaluation_strategy`` -> ``eval_strategy``
* transformers 5.x menghapus ``warmup_ratio``

Alih-alih mengunci versi library, kita periksa signature aslinya lalu sesuaikan
argumen yang dipakai. Fungsi di sini murni (tanpa torch/transformers) supaya
bisa diuji tanpa dependensi berat.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def pick_key(accepted: Iterable[str], *candidates: str) -> Optional[str]:
    """Pilih nama argumen pertama yang didukung versi terpasang.

    >>> pick_key({"eval_strategy"}, "evaluation_strategy", "eval_strategy")
    'eval_strategy'
    >>> pick_key({"other"}, "warmup_ratio") is None
    True
    """
    have = set(accepted)
    for name in candidates:
        if name in have:
            return name
    return None


def adapt_training_kwargs(
    kwargs: Dict,
    accepted: Iterable[str],
    total_steps: Optional[int] = None,
) -> Tuple[Dict, List[str]]:
    """Saring ``kwargs`` agar hanya berisi argumen yang dikenal versi ini.

    Mengembalikan ``(kwargs_baru, catatan)``. ``warmup_ratio`` diterjemahkan ke
    ``warmup_steps`` bila versinya sudah tidak mendukung rasio, supaya perilaku
    training tidak berubah diam-diam.

    >>> kw, notes = adapt_training_kwargs(
    ...     {"learning_rate": 5e-5, "warmup_ratio": 0.1}, {"learning_rate"})
    >>> kw
    {'learning_rate': 5e-05}
    >>> notes[0]
    'dibuang (tidak didukung versi ini): warmup_ratio'
    """
    have = set(accepted)
    out: Dict = {}
    notes: List[str] = []

    for key, value in kwargs.items():
        if key in have:
            out[key] = value
            continue

        if key == "warmup_ratio":
            if "warmup_steps" in have and total_steps:
                steps = max(1, int(total_steps * float(value)))
                out["warmup_steps"] = steps
                notes.append(f"warmup_ratio={value} -> warmup_steps={steps}")
                continue
            # versi ini tidak punya warmup sama sekali; jangan gagalkan training
            notes.append(
                f"dibuang: warmup_ratio={value} (versi ini tidak mendukung "
                f"warmup_ratio maupun warmup_steps)"
            )
            continue

        notes.append(f"dibuang (tidak didukung versi ini): {key}")

    return out, notes


def estimate_total_steps(n_examples: int, batch_size: int,
                         epochs: float) -> int:
    """Perkiraan jumlah langkah training, dipakai untuk menghitung warmup."""
    import math

    per_epoch = math.ceil(max(1, n_examples) / max(1, batch_size))
    return max(1, int(per_epoch * max(1.0, epochs)))


def summarise(notes: Sequence[str]) -> str:
    """Rangkum catatan adaptasi jadi satu blok yang mudah dibaca."""
    return "\n".join(f"[args] {n}" for n in notes)
