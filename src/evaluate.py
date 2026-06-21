"""
evaluate.py
-----------
WER/CER computation, training curves, model comparison, cross-corpus plots.
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import jiwer

BG, PANEL, BORDER = "#0f1117", "#1a1d27", "#333344"


def dark_ax(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values(): s.set_edgecolor(BORDER)
    ax.tick_params(colors="#aaaaaa")
    ax.xaxis.label.set_color("#aaaaaa")
    ax.yaxis.label.set_color("#aaaaaa")
    ax.grid(alpha=0.13, color="white")


# ─────────────────────────────────────────────
# Core metrics
# ─────────────────────────────────────────────

def compute_wer_cer(references: List[str], predictions: List[str]) -> Tuple[float, float]:
    """
    Compute Word Error Rate and Character Error Rate.
    Lower is better. WER=0 means perfect transcription.
    """
    # Filter out empty pairs
    pairs = [(r, p) for r, p in zip(references, predictions) if len(r.strip()) > 0]
    if not pairs:
        return 1.0, 1.0
    refs, preds = zip(*pairs)

    wer = jiwer.wer(list(refs), list(preds))
    cer = jiwer.cer(list(refs), list(preds))
    return wer, cer


# ─────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────

def plot_training_curves(log_csv: str, save_path: str, model_name: str = "Model"):
    df = pd.read_csv(log_csv)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor(BG)

    panels = [
        ("train_loss", "val_loss", "Loss"),
        ("val_wer", None, "Word Error Rate"),
        ("val_cer", None, "Character Error Rate"),
    ]

    for ax, (col1, col2, title) in zip(axes, panels):
        dark_ax(ax)
        ax.plot(df["epoch"], df[col1], color="#4fc3f7", lw=2.5,
                label="Train" if col2 else "WER" if "wer" in col1 else "CER",
                marker="o", ms=5)
        if col2:
            ax.plot(df["epoch"], df[col2], color="#ef5350", lw=2.5,
                    label="Val", ls="--", marker="s", ms=5)
        ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel(title)
        ax.legend(fontsize=9, facecolor=PANEL, labelcolor="white", edgecolor=BORDER)

    fig.suptitle(f"{model_name} — Uzbek ASR Fine-tuning", color="white",
                fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(Path(save_path).parent, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[Plot] Training curves → {save_path}")


# ─────────────────────────────────────────────
# Model comparison (WER/CER bar chart)
# ─────────────────────────────────────────────

def plot_wer_comparison(results: Dict[str, Dict[str, float]],
                        save_path: str = "results/wer_comparison.png"):
    """
    results = {
        "Whisper (zero-shot)": {"wer": 0.583, "cer": 0.312},
        "Wav2Vec2 fine-tuned": {"wer": 0.241, "cer": 0.098},
        ...
    }
    """
    models = list(results.keys())
    wers   = [results[m]["wer"] * 100 for m in models]
    cers   = [results[m]["cer"] * 100 for m in models]

    x = np.arange(len(models))
    w = 0.32

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(BG)
    dark_ax(ax)

    colors = ["#888888", "#ef5350", "#4fc3f7", "#66bb6a"][:len(models)]

    b1 = ax.bar(x - w/2, wers, w, color=colors, alpha=0.92, edgecolor=BG, label="WER (%)")
    b2 = ax.bar(x + w/2, cers, w, color=colors, alpha=0.50, edgecolor=BG, label="CER (%)")

    for bar, val in zip(list(b1) + list(b2), wers + cers):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom",
                color="white", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, color="white", fontsize=10, rotation=10, ha="right")
    ax.set_ylabel("Error Rate (%)", color="#aaaaaa", fontsize=11)
    ax.set_title("Model Comparison — Uzbek ASR\nLower is Better",
                color="white", fontsize=13, fontweight="bold", pad=14)
    ax.legend(fontsize=11, facecolor=PANEL, labelcolor="white", edgecolor=BORDER)

    plt.tight_layout()
    os.makedirs(Path(save_path).parent, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[Plot] WER comparison → {save_path}")


# ─────────────────────────────────────────────
# Cross-corpus generalization
# ─────────────────────────────────────────────

def plot_cross_corpus_generalization(
    results: Dict[str, Dict[str, float]],
    save_path: str = "results/cross_corpus_generalization.png",
):
    """
    results = {
        "Wav2Vec2-XLSR": {"usc_wer": 0.241, "cv_wer": 0.386},
        "Whisper-small": {"usc_wer": 0.187, "cv_wer": 0.294},
    }
    """
    models = list(results.keys())
    usc_wers = [results[m]["usc_wer"] * 100 for m in models]
    cv_wers  = [results[m]["cv_wer"]  * 100 for m in models]

    x = np.arange(len(models))
    w = 0.32

    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.patch.set_facecolor(BG)
    dark_ax(ax)

    b1 = ax.bar(x - w/2, usc_wers, w, color="#4fc3f7", alpha=0.9, edgecolor=BG, label="USC (in-domain)")
    b2 = ax.bar(x + w/2, cv_wers,  w, color="#ef5350", alpha=0.9, edgecolor=BG, label="Common Voice (out-of-domain)")

    for bar, val in zip(list(b1) + list(b2), usc_wers + cv_wers):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom",
                color="white", fontsize=11, fontweight="bold")

    # Draw "degradation" arrows
    for i, model in enumerate(models):
        degradation = cv_wers[i] - usc_wers[i]
        ax.annotate(f"+{degradation:.1f}pp", xy=(i, (usc_wers[i]+cv_wers[i])/2),
                    color="#ffd54f", fontsize=9, fontweight="bold", ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(models, color="white", fontsize=13, fontweight="bold")
    ax.set_ylabel("Word Error Rate (%)", color="#aaaaaa", fontsize=11)
    ax.set_title("Cross-Corpus Generalization\nTrained on USC → Evaluated on Common Voice Uzbek",
                color="white", fontsize=13, fontweight="bold", pad=14)
    ax.legend(fontsize=10, facecolor=PANEL, labelcolor="white", edgecolor=BORDER)

    plt.tight_layout()
    os.makedirs(Path(save_path).parent, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[Plot] Cross-corpus generalization → {save_path}")


# ─────────────────────────────────────────────
# Full evaluation runner
# ─────────────────────────────────────────────

def evaluate_model_on_loader(model, loader, processor, device, model_type="whisper"):
    """Run full evaluation, return WER/CER + raw predictions for inspection."""
    import torch
    model.eval()
    all_preds, all_refs = [], []

    with torch.no_grad():
        for batch in loader:
            batch_in = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            batch_in.pop("source", None)

            if model_type == "whisper":
                gen_ids = model.generate(batch_in["input_features"], max_length=225)
                preds = processor.batch_decode(gen_ids, skip_special_tokens=True)
            else:
                logits   = model(batch_in["input_values"]).logits
                pred_ids = torch.argmax(logits, dim=-1)
                preds    = processor.batch_decode(pred_ids)

            labels = batch_in["labels"].clone()
            labels[labels == -100] = processor.tokenizer.pad_token_id
            refs = processor.batch_decode(labels, skip_special_tokens=True) \
                if model_type == "whisper" else processor.batch_decode(labels, group_tokens=False)

            all_preds.extend(preds)
            all_refs.extend(refs)

    wer, cer = compute_wer_cer(all_refs, all_preds)
    return wer, cer, all_refs, all_preds
