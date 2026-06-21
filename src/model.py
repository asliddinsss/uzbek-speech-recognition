"""
model.py
--------
Model loading utilities for Wav2Vec2 and Whisper ASR fine-tuning.
"""

import torch
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


# ─────────────────────────────────────────────
# Wav2Vec2
# ─────────────────────────────────────────────

def build_wav2vec2(
    model_name: str = "facebook/wav2vec2-xls-r-300m",
    processor: Wav2Vec2Processor = None,
    freeze_feature_extractor: bool = True,
):
    """
    Load Wav2Vec2 for CTC fine-tuning.

    Args:
        model_name: HuggingFace checkpoint
        processor:  Wav2Vec2Processor (needed for vocab size)
        freeze_feature_extractor: Freeze CNN feature extractor (recommended for low-resource)
    """
    model = Wav2Vec2ForCTC.from_pretrained(
        model_name,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
    )

    if freeze_feature_extractor:
        model.freeze_feature_encoder()
        print("[Model] Wav2Vec2 feature encoder frozen.")

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Wav2Vec2-XLSR | Total: {total:,} | Trainable: {trainable:,}")

    return model


# ─────────────────────────────────────────────
# Whisper
# ─────────────────────────────────────────────

def build_whisper(
    model_name: str = "openai/whisper-small",
    language: str = "uzbek",
    freeze_encoder: bool = False,
):
    """
    Load Whisper for seq2seq fine-tuning.

    Args:
        model_name:     HuggingFace checkpoint
        language:       Target language for generation config
        freeze_encoder: If True, only fine-tune the decoder (faster, less memory)
    """
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    # Configure for Uzbek transcription task
    model.generation_config.language = language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    if freeze_encoder:
        for param in model.model.encoder.parameters():
            param.requires_grad = False
        print("[Model] Whisper encoder frozen — fine-tuning decoder only.")

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Whisper-small | Total: {total:,} | Trainable: {trainable:,}")

    return model


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def build_model(model_type: str, processor=None, **kwargs):
    if model_type == "wav2vec2":
        return build_wav2vec2(processor=processor, **kwargs)
    elif model_type == "whisper":
        return build_whisper(**kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'wav2vec2' or 'whisper'.")


if __name__ == "__main__":
    # Sanity check — Whisper (doesn't need a processor up front)
    model = build_whisper()
    print(f"Whisper config: {model.config.d_model}-dim, {model.config.encoder_layers} encoder layers")
