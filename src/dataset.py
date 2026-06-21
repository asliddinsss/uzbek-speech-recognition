"""
dataset.py
----------
Audio dataset classes for Uzbek ASR.

Supports:
  - Loading from HuggingFace datasets (USC, Common Voice)
  - Resampling to 16kHz
  - Separate processors for Wav2Vec2 (CTC) vs Whisper (seq2seq)
"""

import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

import numpy as np
import torch
import librosa
from torch.utils.data import Dataset
from transformers import (
    Wav2Vec2Processor,
    WhisperProcessor,
)

SAMPLE_RATE = 16000


# ─────────────────────────────────────────────
# Audio preprocessing
# ─────────────────────────────────────────────

def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load and resample audio to target sample rate."""
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    return audio


def clean_transcript(text: str) -> str:
    """Normalize Uzbek transcript text."""
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = " ".join(text.split())
    return text


# ─────────────────────────────────────────────
# Wav2Vec2 Dataset (CTC-based)
# ─────────────────────────────────────────────

class Wav2Vec2ASRDataset(Dataset):
    """
    Dataset for Wav2Vec2 CTC fine-tuning.

    Expected manifest CSV columns:
        audio_path : path to .wav file
        text       : ground truth transcript
        source     : 'usc' | 'common_voice' (for cross-corpus tracking)
    """

    def __init__(
        self,
        manifest_csv: str,
        processor_name: str = "facebook/wav2vec2-xls-r-300m",
        max_duration: float = 20.0,
    ):
        import pandas as pd
        self.df = pd.read_csv(manifest_csv)
        self.df["text"] = self.df["text"].apply(clean_transcript)
        self.df = self.df[self.df["text"].str.len() > 0].reset_index(drop=True)

        self.processor = Wav2Vec2Processor.from_pretrained(processor_name)
        self.max_duration = max_duration

        print(f"[Dataset] Loaded {len(self.df)} samples from {manifest_csv}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx) -> Dict:
        row   = self.df.iloc[idx]
        audio = load_audio(row["audio_path"])

        # Truncate overly long clips
        max_samples = int(self.max_duration * SAMPLE_RATE)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        input_values = self.processor(
            audio, sampling_rate=SAMPLE_RATE
        ).input_values[0]

        with self.processor.as_target_processor():
            labels = self.processor(row["text"]).input_ids

        return {
            "input_values": torch.tensor(input_values, dtype=torch.float32),
            "labels":       torch.tensor(labels, dtype=torch.long),
            "source":       row.get("source", "unknown"),
        }


@dataclass
class Wav2Vec2Collator:
    """Pads variable-length audio + label sequences in a batch."""
    processor: Wav2Vec2Processor

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": b["input_values"]} for b in batch]
        label_features = [{"input_ids": b["labels"]} for b in batch]

        batch_inputs = self.processor.pad(
            input_features, padding=True, return_tensors="pt"
        )
        with self.processor.as_target_processor():
            batch_labels = self.processor.pad(
                label_features, padding=True, return_tensors="pt"
            )

        # Replace padding with -100 so it's ignored in CTC loss
        labels = batch_labels["input_ids"].masked_fill(
            batch_labels.attention_mask.ne(1), -100
        )

        batch_inputs["labels"] = labels
        batch_inputs["source"] = [b["source"] for b in batch]
        return batch_inputs


# ─────────────────────────────────────────────
# Whisper Dataset (seq2seq)
# ─────────────────────────────────────────────

class WhisperASRDataset(Dataset):
    """
    Dataset for Whisper fine-tuning (log-mel spectrogram input).
    """

    def __init__(
        self,
        manifest_csv: str,
        processor_name: str = "openai/whisper-small",
        language: str = "uzbek",
        max_duration: float = 20.0,
    ):
        import pandas as pd
        self.df = pd.read_csv(manifest_csv)
        self.df["text"] = self.df["text"].apply(clean_transcript)
        self.df = self.df[self.df["text"].str.len() > 0].reset_index(drop=True)

        self.processor = WhisperProcessor.from_pretrained(
            processor_name, language=language, task="transcribe"
        )
        self.max_duration = max_duration

        print(f"[Dataset] Loaded {len(self.df)} samples from {manifest_csv}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx) -> Dict:
        row   = self.df.iloc[idx]
        audio = load_audio(row["audio_path"])

        max_samples = int(self.max_duration * SAMPLE_RATE)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        input_features = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE
        ).input_features[0]

        labels = self.processor.tokenizer(row["text"]).input_ids

        return {
            "input_features": torch.tensor(input_features, dtype=torch.float32),
            "labels":         torch.tensor(labels, dtype=torch.long),
            "source":         row.get("source", "unknown"),
        }


@dataclass
class WhisperCollator:
    """Pads variable-length spectrogram + label sequences for Whisper."""
    processor: WhisperProcessor

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": b["input_features"]} for b in batch]
        batch_inputs = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": b["labels"]} for b in batch]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if already added by tokenizer
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]

        batch_inputs["labels"] = labels
        batch_inputs["source"] = [b["source"] for b in batch]
        return batch_inputs


# ─────────────────────────────────────────────
# Manifest builder helper
# ─────────────────────────────────────────────

def build_manifest_from_hf_dataset(
    hf_dataset,
    output_csv: str,
    audio_dir: str,
    source_name: str = "usc",
):
    """
    Converts a HuggingFace audio dataset into a flat CSV manifest
    with extracted .wav files — used to prep USC / Common Voice data.
    """
    import pandas as pd
    import soundfile as sf

    os.makedirs(audio_dir, exist_ok=True)
    rows = []

    for i, example in enumerate(hf_dataset):
        audio_array = example["audio"]["array"]
        sr          = example["audio"]["sampling_rate"]
        text        = example.get("sentence") or example.get("text", "")

        path = os.path.join(audio_dir, f"{source_name}_{i:06d}.wav")
        sf.write(path, audio_array, sr)

        rows.append({"audio_path": path, "text": text, "source": source_name})

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"[Manifest] Built {len(df)} entries → {output_csv}")
    return df
