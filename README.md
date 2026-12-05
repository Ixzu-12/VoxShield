# VoxShield-AI — Real-Time Voice Cloning & Deepfake Detection

End-to-end AI framework for detecting synthetic and cloned voice impersonation attacks in telephony and banking workflows.

## Current Status: Milestone 1 (Model Training & Evaluation Pipeline)
- [x] **Milestone 1:** 16 kHz audio windowing, 128-bin Log-Mel DSP, 8 kHz telecom codec augmentation (GSM/G.711), `VoiceSpoofNet` (2-layer LSTM + Temporal Attention), EER evaluation, and automated `pytest` suite.
- [ ] **Milestone 2:** Pre-trained `Wav2Vec2-XLS-R` hybrid ensemble + Indian accent dataset calibration (`IndieFake` / regional corpora).
- [ ] **Milestone 3:** FastAPI real-time WebSocket streaming, live browser mic demo, and DPDP zero-audio-retention audit logging.

## Quickstart & Verification
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  WSL/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify DSP, model, EER math, and smoke training
pytest -v

# 2. Run full training on real + ElevenLabs/Kokoro/Hume cloned speech
python -m src.train --max-samples 1200 --epochs 15
Important you have to run the train.py script to generate check points before running predict.py
