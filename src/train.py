"""
train.py
--------
Unified training script for Wav2Vec2 (CTC) and Whisper (seq2seq) ASR fine-tuning.

Usage:
    python src/train.py --model wav2vec2 --epochs 15 --batch_size 8
    python src/train.py --model whisper  --epochs 5  --batch_size 8
"""

import os
import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from dataset import (
    Wav2Vec2ASRDataset, Wav2Vec2Collator,
    WhisperASRDataset, WhisperCollator,
)
from model import build_model
from evaluate import compute_wer_cer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",       type=str, required=True, choices=["wav2vec2", "whisper"])
    p.add_argument("--data_dir",    type=str, default="data/processed")
    p.add_argument("--save_dir",    type=str, default=None)
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--epochs",      type=int, default=10)
    p.add_argument("--batch_size",  type=int, default=8)
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--warmup_ratio",type=float, default=0.1)
    p.add_argument("--patience",    type=int, default=3)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model-specific defaults
    if args.model == "wav2vec2":
        args.lr       = args.lr or 3e-4
        args.save_dir = args.save_dir or "models/wav2vec2_best"
        processor_name = "facebook/wav2vec2-xls-r-300m"
    else:
        args.lr       = args.lr or 1e-5
        args.save_dir = args.save_dir or "models/whisper_best"
        processor_name = "openai/whisper-small"

    print(f"\n{'='*55}")
    print(f"  Uzbek ASR Training — {args.model}")
    print(f"  Device: {device} | LR: {args.lr} | Epochs: {args.epochs}")
    print(f"{'='*55}\n")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # ── Build dataset + dataloaders ──────────────────
    if args.model == "wav2vec2":
        from transformers import Wav2Vec2Processor
        processor  = Wav2Vec2Processor.from_pretrained(processor_name)
        train_ds   = Wav2Vec2ASRDataset(os.path.join(args.data_dir, "train.csv"), processor_name)
        val_ds     = Wav2Vec2ASRDataset(os.path.join(args.data_dir, "val.csv"),   processor_name)
        collator   = Wav2Vec2Collator(processor)
        model      = build_model("wav2vec2", processor=processor).to(device)
    else:
        from transformers import WhisperProcessor
        processor  = WhisperProcessor.from_pretrained(processor_name, language="uzbek", task="transcribe")
        train_ds   = WhisperASRDataset(os.path.join(args.data_dir, "train.csv"), processor_name)
        val_ds     = WhisperASRDataset(os.path.join(args.data_dir, "val.csv"),   processor_name)
        collator   = WhisperCollator(processor)
        model      = build_model("whisper").to(device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    optimizer    = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps  = len(train_loader) * args.epochs
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps
    )

    log_path   = Path(args.results_dir) / f"{args.model}_training_log.csv"
    log_fields = ["epoch", "train_loss", "val_loss", "val_wer", "val_cer"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    best_wer, patience_counter = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ── Train ──────────────────────────────────
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"[Epoch {epoch}] Train", leave=False):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            sources = batch.pop("source", None)

            optimizer.zero_grad()
            outputs = model(**batch)
            loss    = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # ── Validate ───────────────────────────────
        model.eval()
        val_loss = 0
        all_preds, all_refs = [], []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[Epoch {epoch}] Val", leave=False):
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                sources = batch.pop("source", None)

                outputs = model(**batch)
                val_loss += outputs.loss.item()

                # Generate predictions for WER/CER
                if args.model == "wav2vec2":
                    logits = outputs.logits
                    pred_ids = torch.argmax(logits, dim=-1)
                    preds = processor.batch_decode(pred_ids)
                else:
                    gen_ids = model.generate(batch["input_features"], max_length=225)
                    preds = processor.batch_decode(gen_ids, skip_special_tokens=True)

                labels = batch["labels"].clone()
                labels[labels == -100] = processor.tokenizer.pad_token_id
                refs = processor.batch_decode(labels, skip_special_tokens=True) \
                    if args.model == "whisper" else processor.batch_decode(labels, group_tokens=False)

                all_preds.extend(preds)
                all_refs.extend(refs)

        avg_val_loss = val_loss / len(val_loader)
        wer, cer = compute_wer_cer(all_refs, all_preds)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"WER: {wer:.4f} | CER: {cer:.4f} | {elapsed:.1f}s"
        )

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow({
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss":   round(avg_val_loss, 4),
                "val_wer":    round(wer, 4),
                "val_cer":    round(cer, 4),
            })

        if wer < best_wer:
            best_wer = wer
            patience_counter = 0
            model.save_pretrained(args.save_dir)
            processor.save_pretrained(args.save_dir)
            print(f"  ✓ Best model saved (WER: {best_wer:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[Early Stop] No improvement for {args.patience} epochs.")
                break

    print(f"\nTraining complete! Best WER: {best_wer:.4f}")


if __name__ == "__main__":
    main()
