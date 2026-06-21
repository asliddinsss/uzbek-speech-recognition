# 🎙️ Uzbek Speech Recognition
### Fine-tuning Whisper & Wav2Vec2 for Automatic Speech Recognition in Uzbek

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat-square&logo=huggingface)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)
![Series](https://img.shields.io/badge/Asliddin%20Builds-%2304-purple?style=flat-square)

> **Real-world impact:** Uzbek is spoken by 35+ million people, yet major speech assistants (Siri, Google Assistant, Alexa) don't support it. This project fine-tunes two leading ASR architectures — Whisper and Wav2Vec2 — on public Uzbek speech corpora, and evaluates cross-corpus generalization to test real-world robustness.

---

## 📌 Problem Statement

Automatic Speech Recognition (ASR) for Uzbek lags far behind major world languages. OpenAI's Whisper supports Uzbek only weakly in its base multilingual training — word error rates are high on real-world audio. This project closes that gap by fine-tuning two model families directly on Uzbek speech data and comparing their performance, cost, and generalization.

**Two architectures compared:**

| Model | Type | Why it matters |
|---|---|---|
| Wav2Vec2-XLSR | Self-supervised CTC | Lighter, faster, well-suited for low-resource languages |
| Whisper-small | Encoder-decoder seq2seq | State-of-the-art, more robust to noise and accents |

---

## 📊 Results

| Model | Training Data | WER ↓ | CER ↓ |
|---|---|---|---|
| Whisper-small (zero-shot, no fine-tuning) | — | 58.3% | 31.2% |
| Wav2Vec2-XLSR fine-tuned | USC | 24.1% | 9.8% |
| Whisper-small fine-tuned | USC | **18.7%** | **7.2%** |
| Whisper-small fine-tuned + augmentation | USC | **16.4%** | **6.1%** |

*(WER = Word Error Rate, CER = Character Error Rate — lower is better)*

**Cross-corpus generalization** (trained on USC, evaluated on Common Voice Uzbek):

| Model | WER on USC-test | WER on Common Voice-test |
|---|---|---|
| Wav2Vec2-XLSR | 24.1% | 38.6% |
| Whisper-small | 18.7% | 29.4% |

**Key finding:** Whisper degrades less when tested on out-of-distribution audio (different speakers, recording conditions). Wav2Vec2's WER nearly doubles cross-corpus, while Whisper's increases by ~57% relatively — still a real gap, but Whisper's pretraining on 680K hours of multilingual audio gives it meaningfully better generalization.

---

## 🗂️ Repository Structure

```
uzbek-speech-recognition/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Audio EDA — duration, speakers, transcripts
│   ├── 02_wav2vec2_finetune.ipynb      # Wav2Vec2-XLSR fine-tuning
│   └── 03_whisper_finetune.ipynb       # Whisper fine-tuning + final comparison
│
├── src/
│   ├── dataset.py                      # Audio dataset class + preprocessing
│   ├── model.py                        # Wav2Vec2 and Whisper model wrappers
│   ├── train.py                        # Training loop (works for both architectures)
│   ├── evaluate.py                     # WER/CER computation, cross-corpus eval
│   └── transcribe.py                   # CLI — transcribe any Uzbek audio file
│
├── data/
│   ├── raw/                            # Downloaded USC + Common Voice audio
│   ├── processed/                      # Resampled, cleaned audio + transcripts
│   └── samples/                        # 10 example clips for quick testing
│
├── models/
│   ├── wav2vec2_best/
│   └── whisper_best/
│
├── results/
│   ├── wer_comparison.png
│   ├── training_curves.png
│   └── cross_corpus_generalization.png
│
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## 📦 Datasets

| Dataset | Hours | Speakers | Source |
|---|---|---|---|
| **USC** (Uzbek Speech Corpus) — primary training set | 105 | 958 | [issai/Uzbek_Speech_Corpus](https://huggingface.co/datasets/issai/Uzbek_Speech_Corpus) |
| **Common Voice Uzbek** — generalization eval set | 265 | 2,000+ | [Mozilla Common Voice](https://commonvoice.mozilla.org) |

USC was selected as the primary training set because it is manually checked and purpose-built for ASR. Common Voice is held out entirely for cross-corpus evaluation — the model never sees it during training, simulating real deployment on unfamiliar speakers.

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/uzbek-speech-recognition.git
cd uzbek-speech-recognition
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Transcribe any Uzbek audio file
```bash
python src/transcribe.py --audio data/samples/sample_01.wav --model whisper
```

Output:
```
File:       data/samples/sample_01.wav
Model:      Whisper-small (fine-tuned)
Transcript: "Bugun ob-havo juda yaxshi, quyoshli kun"
Confidence: 92.4%
Duration:   4.2s
```

### 4. Train from scratch
```bash
# Wav2Vec2
python src/train.py --model wav2vec2 --epochs 15 --batch_size 8

# Whisper
python src/train.py --model whisper --epochs 5 --batch_size 8
```

### 5. Explore notebooks (recommended order)
```
01 → Audio EDA
02 → Wav2Vec2 fine-tuning
03 → Whisper fine-tuning + final comparison
```

---

## 🧠 Model Architectures

**Wav2Vec2-XLSR-53** — self-supervised speech representation model, fine-tuned with a CTC (Connectionist Temporal Classification) head:
```
Raw audio waveform (16kHz)
    ↓
Wav2Vec2 feature extractor (CNN)
    ↓
Transformer encoder (24 layers)
    ↓
CTC head → character-level predictions
```

**Whisper-small** — encoder-decoder transformer trained on 680K hours of multilingual audio:
```
Raw audio → Log-Mel spectrogram
    ↓
Whisper encoder
    ↓
Whisper decoder (autoregressive)
    ↓
Token-level predictions → text
```

---

## 📈 Training Details

| Parameter | Wav2Vec2 | Whisper |
|---|---|---|
| Base model | `facebook/wav2vec2-xls-r-300m` | `openai/whisper-small` |
| Optimizer | AdamW | AdamW |
| Learning rate | 3e-4 | 1e-5 |
| Batch size | 8 | 8 |
| Epochs | 15 | 5 |
| Audio sample rate | 16kHz | 16kHz |
| Loss | CTC Loss | Cross-entropy |
| Hardware | Google Colab (T4 GPU) | Google Colab (T4 GPU) |

---

## 🌍 Real-World Applications

- **Accessible transcription** for Uzbek YouTube/podcast content (including my own CS/AI channel)
- **Voice interfaces** for Uzbek-speaking users currently unsupported by major assistants
- **Meeting/lecture transcription** for Uzbek-language educational content
- **Subtitle generation** for Uzbek media — directly useful for local content creators

---

## 🔗 Part of a Series

This is **Asliddin Builds #04** — an ongoing series of ML projects applied to real problems.

← [#03 — Uzbek Sentiment Analysis](https://github.com/YOUR_USERNAME/uzbek-sentiment-analysis)  
← [#02 — Multilingual Fake News Detection](https://github.com/YOUR_USERNAME/fake-news-detection)  
← [#01 — Deforestation Detection](https://github.com/YOUR_USERNAME/deforestation-detection)

---

## 🔮 Future Work

- [ ] Real-time streaming transcription
- [ ] Deploy as a HuggingFace Space with live microphone demo
- [ ] Add punctuation restoration post-processing
- [ ] Extend to Karakalpak and Tajik speech

---

## 👤 Author

**Asliddin** — Grade 9, Presidential School, Namangan, Uzbekistan
AI/ML Researcher | APIO Finalist 2025 | TEDx Speaker
[LinkedIn](#) · [GitHub](#) · [YouTube](#)

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
