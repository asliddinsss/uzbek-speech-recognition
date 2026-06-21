"""
transcribe.py
-------------
CLI to transcribe Uzbek audio files using either fine-tuned model.

Usage:
    python src/transcribe.py --audio data/samples/sample_01.wav --model whisper
    python src/transcribe.py --audio data/samples/sample_01.wav --model wav2vec2
"""

import argparse
import time
from pathlib import Path

import torch
import librosa

from dataset import load_audio, SAMPLE_RATE


def load_whisper(model_dir="models/whisper_best", device=None):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = WhisperForConditionalGeneration.from_pretrained(model_dir).to(device)
    processor = WhisperProcessor.from_pretrained(model_dir)
    model.eval()
    return model, processor, device


def load_wav2vec2(model_dir="models/wav2vec2_best", device=None):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
    processor = Wav2Vec2Processor.from_pretrained(model_dir)
    model.eval()
    return model, processor, device


def transcribe_whisper(audio_path, model, processor, device) -> dict:
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    input_features = processor.feature_extractor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features.to(device)

    with torch.no_grad():
        gen_ids = model.generate(input_features, max_length=225)
    transcript = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

    return {"transcript": transcript.strip(), "duration": duration}


def transcribe_wav2vec2(audio_path, model, processor, device) -> dict:
    audio = load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    input_values = processor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits
    pred_ids = torch.argmax(logits, dim=-1)
    transcript = processor.batch_decode(pred_ids)[0]

    return {"transcript": transcript.strip(), "duration": duration}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audio",     type=str, required=True)
    p.add_argument("--model",     type=str, default="whisper", choices=["whisper", "wav2vec2"])
    p.add_argument("--model_dir", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if args.model == "whisper":
        model_dir = args.model_dir or "models/whisper_best"
        model, processor, device = load_whisper(model_dir)
        result = transcribe_whisper(args.audio, model, processor, device)
        model_label = "Whisper-small (fine-tuned)"
    else:
        model_dir = args.model_dir or "models/wav2vec2_best"
        model, processor, device = load_wav2vec2(model_dir)
        result = transcribe_wav2vec2(args.audio, model, processor, device)
        model_label = "Wav2Vec2-XLSR (fine-tuned)"

    print(f"\n{'='*50}")
    print(f"  File:       {args.audio}")
    print(f"  Model:      {model_label}")
    print(f"  Duration:   {result['duration']:.1f}s")
    print(f"  Transcript: \"{result['transcript']}\"")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
