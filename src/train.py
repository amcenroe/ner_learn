"""Fine-tune IndoBERT untuk NER PII.

Dua keputusan penting yang sengaja diambil:

1. **Sub-token lanjutan diberi label -100**, bukan label yang dipropagasi.
   Ini yang membuat loss hanya dihitung pada token pertama tiap kata. Kalau
   Anda melewatkan langkah ini, WordPiece yang memecah "Santoso" menjadi
   "Santo" + "##so" akan menghasilkan label ganda dan F1 turun tanpa sebab jelas.

2. **Default fp32, bf16 hanya jika didukung GPU.** V100 (Volta) tidak punya
   bf16, jadi memaksakan ``bf16=True`` di sana akan gagal atau sangat lambat.
   Model sekecil ini tidak butuh mixed precision.

Contoh:
    python -m src.train --epochs 5 --synthetic 4000
    python -m src.train --resume --output-dir models/pii-ner
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .casing import lower_tokens
from .compat import adapt_training_kwargs, estimate_total_steps, pick_key
from .tokenizer_utils import assert_sane, load_tokenizer, probe
from .labels import ENTITY_TYPES, ID2LABEL, LABEL2ID, map_nergrit_tag


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune IndoBERT untuk NER PII")
    ap.add_argument("--model", default="indobenchmark/indobert-lite-base-p1")
    ap.add_argument("--output-dir", default="models/pii-ner")
    ap.add_argument("--nergrit-dir", default="data/raw/nergrit",
                    help="folder arsip NERGrit (lihat src/nergrit.py)")
    ap.add_argument("--synthetic", type=int, default=4000,
                    help="jumlah kalimat sintetis yang ditambahkan (0 = mati)")
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--lowercase", action="store_true",
                    help="huruf kecilkan semua teks (wajib kalau STT Anda lowercase)")
    ap.add_argument("--bf16", action="store_true",
                    help="aktifkan bf16 (hanya kalau GPU mendukung)")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_nergrit(data_dir: str = "data/raw/nergrit"):
    """Muat NERGrit dari arsip CoNLL dan petakan tag-nya ke skema PII kita.

    Sengaja **tidak** memakai ``load_dataset("grit-id/id_nergrit_corpus")``:
    repo HF itu hanya berisi dataset script, dan ``datasets>=4.0`` menolaknya
    dengan "Dataset scripts are no longer supported". Lihat ``src/nergrit.py``.
    """
    from datasets import Dataset, DatasetDict, Features, Value
    from datasets import Sequence as HFSequence

    from . import nergrit

    raw = nergrit.load_nergrit(data_dir)
    feats = Features({
        "tokens": HFSequence(Value("string")),
        "ner_tags": HFSequence(Value("int64")),
    })
    return DatasetDict({
        split: Dataset.from_dict({
            "tokens": [row["tokens"] for row in rows],
            "ner_tags": [[LABEL2ID[map_nergrit_tag(t)] for t in row["ner_tags"]]
                         for row in rows],
        }, features=feats)
        for split, rows in raw.items()
    })


def load_synthetic(n: int, seed: int):
    from datasets import Dataset

    from .synth import generate

    rows = generate(n, seed=seed)
    return Dataset.from_list([{"tokens": r["tokens"], "ner_tags": r["ner_tags"]}
                              for r in rows])


def make_tokenizer_fn(tokenizer, max_length: int, lowercase: bool = False):
    def fn(ex: Dict) -> Dict:
        tokens = lower_tokens(ex["tokens"]) if lowercase else ex["tokens"]
        enc = tokenizer(tokens, is_split_into_words=True,
                        truncation=True, max_length=max_length)
        word_ids = enc.word_ids()
        labels: List[int] = []
        prev = None
        for wid in word_ids:
            if wid is None:
                labels.append(-100)          # [CLS], [SEP], padding
            elif wid != prev:
                labels.append(ex["ner_tags"][wid])   # token pertama kata
            else:
                labels.append(-100)          # sub-token lanjutan: diabaikan
            prev = wid
        enc["labels"] = labels
        return enc
    return fn


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #

def make_compute_metrics(metric):
    def compute(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        true_seqs: List[List[str]] = []
        pred_seqs: List[List[str]] = []
        for pred_row, lab_row in zip(preds, labels):
            cur_t, cur_p = [], []
            for p, l in zip(pred_row, lab_row):
                if l == -100:
                    continue
                cur_t.append(ID2LABEL[int(l)])
                cur_p.append(ID2LABEL[int(p)])
            true_seqs.append(cur_t)
            pred_seqs.append(cur_p)

        res = metric.compute(predictions=pred_seqs, references=true_seqs,
                             mode="strict", zero_division=0)
        out = {"overall_f1": float(res.get("overall_f1", 0.0)),
               "overall_precision": float(res.get("overall_precision", 0.0)),
               "overall_recall": float(res.get("overall_recall", 0.0))}
        for ent in ENTITY_TYPES:
            out[f"f1_{ent}"] = float(res.get(ent, {}).get("f1", 0.0))
        return out

    return compute


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    import torch
    from transformers import (AutoModelForTokenClassification,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABEL2ID), id2label=ID2LABEL, label2id=LABEL2ID,
    )

    ds = load_nergrit(args.nergrit_dir)
    if args.synthetic > 0:
        syn = load_synthetic(args.synthetic, args.seed)
        from datasets import concatenate_datasets
        ds["train"] = concatenate_datasets([ds["train"], syn])
        print(f"[data] train: {len(ds['train'])} kalimat "
              f"({args.synthetic} sintetis ditambahkan)")

    # Tokenizer dimuat SETELAH data ada, agar bisa langsung diuji pada teks nyata.
    tokenizer = load_tokenizer(args.model)
    sample_tokens = [r["tokens"] for r in ds["train"].select(range(min(50, len(ds["train"]))))]
    info = probe(tokenizer, sample_tokens)
    print(f"[tokenizer] {type(tokenizer).__name__} vocab={info['vocab_size']} "
          f"unk_ratio={info['unk_ratio']:.2%}")
    assert_sane(tokenizer, sample_tokens)

    tok_fn = make_tokenizer_fn(tokenizer, args.max_length, lowercase=args.lowercase)
    if not tokenizer.is_fast:
        raise SystemExit(
            f"{args.model} tidak punya tokenizer fast; word_ids() dibutuhkan "
            "untuk menyelaraskan label sub-token."
        )
    ds = ds.map(tok_fn, batched=False,
                remove_columns=list(ds["train"].column_names))

    # transformers 5.x bisa mengganti `tokenizer` -> `processing_class` di collator
    try:
        collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    except TypeError:
        collator = DataCollatorForTokenClassification(processing_class=tokenizer)

    import evaluate as hf_evaluate
    metric = hf_evaluate.load("seqeval")

    use_bf16 = bool(args.bf16 and torch.cuda.is_available()
                    and torch.cuda.is_bf16_supported())
    if args.bf16 and not use_bf16:
        print("[warn] bf16 diminta tapi tidak didukung GPU ini -> pakai fp32")
    print(f"[precision] {'bf16' if use_bf16 else 'fp32'}")
    print(f"[case] lowercase={'ON' if args.lowercase else 'OFF'}")

    kwargs: Dict = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        seed=args.seed,
        bf16=use_bf16,
        fp16=False,
        report_to=[],
        load_best_model_at_end=False,
    )
    # Sesuaikan dengan signature versi transformers yang terpasang.
    # 4.46: evaluation_strategy -> eval_strategy
    # 5.x : warmup_ratio dihapus
    sig = inspect.signature(TrainingArguments.__init__).parameters
    accepted = set(sig)
    eval_key = pick_key(accepted, "eval_strategy", "evaluation_strategy")
    if eval_key:
        kwargs[eval_key] = "steps"
    kwargs["eval_steps"] = args.save_steps

    total_steps = estimate_total_steps(len(ds["train"]), args.batch_size, args.epochs)
    kwargs, notes = adapt_training_kwargs(kwargs, accepted, total_steps)
    for line in notes:
        print(f"[args] {line}")
    print(f"[args] total langkah diperkirakan: {total_steps}")

    trainer_kwargs: Dict = dict(
        model=model,
        args=TrainingArguments(**kwargs),
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
        compute_metrics=make_compute_metrics(metric),
    )
    # transformers 4.46+: `tokenizer` -> `processing_class`
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    final = trainer.evaluate()
    with open(os.path.join(args.output_dir, "eval.json"), "w", encoding="utf-8") as fh:
        json.dump(final, fh, indent=2, ensure_ascii=False)
    print(json.dumps(final, indent=2, ensure_ascii=False))


if __name__ == "__main__":  # pragma: no cover
    main()
