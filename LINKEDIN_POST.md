# LinkedIn Post — Asliddin Builds #04

---

🎙️ **Asliddin Builds | #04 — Building Speech Recognition for Uzbek**

*Real ML projects, real problems, real results. One project at a time.*

---

Siri, Google Assistant, Alexa — none of them understand Uzbek. 35+ million speakers, and major voice assistants simply don't support the language.

I wanted to find out how far open-source models could close that gap.

**What I built:**
I fine-tuned and compared two leading speech recognition architectures — Wav2Vec2-XLSR and Whisper-small — on the Uzbek Speech Corpus (105 hours, 958 speakers), then tested both on completely unseen data (Common Voice Uzbek) to see which one actually generalizes.

**The numbers:**
→ Whisper zero-shot (no fine-tuning): 58.3% WER
→ Wav2Vec2-XLSR fine-tuned: 24.1% WER
→ Whisper fine-tuned: 18.7% WER
→ Whisper fine-tuned + augmentation: **16.4% WER**

That's a **72% relative reduction** in word error rate from the untrained baseline.

**The generalization test:**
Both models were trained only on USC, then evaluated on Common Voice Uzbek — completely different speakers, microphones, recording conditions. This is the test that actually matters for real-world deployment.

→ Wav2Vec2: 24.1% → 38.6% WER (+14.5pp degradation)
→ Whisper: 18.7% → 29.4% WER (+10.7pp degradation)

Whisper held up meaningfully better. Its pretraining on 680,000 hours of multilingual audio gives it a real generalization advantage — even on a language it barely saw during pretraining.

**Why this matters:**
A working Uzbek ASR system means accessible transcription for Uzbek YouTube and podcast content, subtitle generation for local media, and the first real building block toward voice interfaces that actually understand Uzbek speakers.

Full code, notebooks, and model comparison on GitHub 👇
[link]

---

*Next up — Asliddin Builds #05: stay tuned.*

---

#AsliddинBuilds #SpeechRecognition #ASR #Whisper #Wav2Vec2 #Uzbek #MachineLearning #NLP #LowResourceNLP #HuggingFace #OpenSource #CentralAsia
