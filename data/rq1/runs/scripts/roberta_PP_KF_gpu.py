#!/usr/bin/env python3
"""10-fold CV for NDP RoBERTa type classifier on the 560-option pool.

Adapted from ideas-labo/ndp rq1/roberta_PP_KF_gpu.py.
No dependency on the `datasets` package (plain torch Dataset).

Label order: NONE=0, Optimization=1, Function=2, Resource=3, Tradeoff=4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import KFold
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
)


TYPE_LIST = ["NONE", "Optimization", "Function", "Resource", "Tradeoff"]


class TextLabelDataset(TorchDataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding=False, max_length=512
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_jsonl(path: Path):
    texts, labels, meta = [], [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label"]))
            meta.append(row)
    return texts, labels, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model-path", type=str, default="roberta-base")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()
    if args.no_fp16:
        args.fp16 = False

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available; training will be very slow on CPU.")
    else:
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    texts, labels, meta = load_jsonl(args.data)
    assert len(texts) == 560, f"expected 560, got {len(texts)}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    kf = KFold(n_splits=10, shuffle=True, random_state=args.seed)

    all_preds, all_labels, all_idx = [], [], []

    for fold, (tr, va) in enumerate(kf.split(texts)):
        print(f"\n===== Fold {fold + 1}/10  train={len(tr)} val={len(va)} =====", flush=True)
        train_ds = TextLabelDataset(
            [texts[i] for i in tr], [labels[i] for i in tr], tokenizer
        )
        val_ds = TextLabelDataset(
            [texts[i] for i in va], [labels[i] for i in va], tokenizer
        )

        model = RobertaForSequenceClassification.from_pretrained(
            args.model_path, num_labels=5
        )
        out_fold = args.output_dir / f"fold_{fold + 1}"
        targs = TrainingArguments(
            output_dir=str(out_fold),
            learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            fp16=args.fp16 and torch.cuda.is_available(),
            seed=args.seed,
            report_to=[],
            dataloader_num_workers=0,
            logging_steps=50,
        )

        def compute_metrics(eval_pred):
            logits, y = eval_pred
            preds = np.argmax(logits, axis=-1)
            p, r, f1, _ = precision_recall_fscore_support(
                y, preds, average="micro", zero_division=0
            )
            return {
                "accuracy": accuracy_score(y, preds),
                "precision": p,
                "recall": r,
                "f1": f1,
            }

        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )
        trainer.train()
        pred_out = trainer.predict(val_ds)
        preds = np.argmax(pred_out.predictions, axis=-1)
        all_preds.extend(preds.tolist())
        all_labels.extend([labels[i] for i in va])
        all_idx.extend(va.tolist())

        # free fold checkpoints to save disk (keep metrics only)
        import shutil

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if out_fold.exists():
            shutil.rmtree(out_fold, ignore_errors=True)
        print(f"Fold {fold + 1} done; checkpoint cleaned.", flush=True)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    report = classification_report(
        y_true, y_pred, target_names=TYPE_LIST, digits=4, zero_division=0
    )
    print("\n===== OOF Classification Report (560) =====")
    print(report)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(5)), zero_division=0
    )
    table = []
    for i, name in enumerate(TYPE_LIST):
        table.append(
            {
                "type": name,
                "n": int(support[i]),
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
            }
        )
    summary = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_type": table,
        "label_order": TYPE_LIST,
        "kfold": {"n_splits": 10, "shuffle": True, "random_state": args.seed},
        "model_path": args.model_path,
        "epochs": args.epochs,
    }
    (args.output_dir / "oof_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "oof_report.txt").write_text(report, encoding="utf-8")

    order = np.argsort(all_idx)
    with (args.output_dir / "oof_predictions.jsonl").open("w", encoding="utf-8") as f:
        for j in order:
            idx = all_idx[j]
            row = {
                **{
                    k: meta[idx].get(k)
                    for k in ("system", "option", "gold_type", "split_source")
                },
                "label_true": int(y_true[j]),
                "label_pred": int(y_pred[j]),
                "type_pred": TYPE_LIST[int(y_pred[j])],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {args.output_dir}/oof_metrics.json", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # leave GPU1 (vLLM) alone
    main()
