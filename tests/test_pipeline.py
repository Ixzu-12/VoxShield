"""
Milestone 1 TDD verification suite for DSP, VoiceSpoofNet, EER math, and smoke training.
"""

from __future__ import annotations

import numpy as np
import torch

from src.model import VoiceSpoofNet, compute_eer, log_mel_spectrogram, normalize_window
from src.train import telecom_augment, train


def test_normalize_window_trims_pads_and_resamples():
    short = np.ones(8000, dtype=np.float32) * 0.5
    padded = normalize_window(short, input_sr=16000)
    assert padded.shape == (32000,)
    assert np.allclose(padded[8000:], 0.0)

    long_48k = np.ones(96000, dtype=np.float32) * 0.2
    resampled = normalize_window(long_48k, input_sr=48000)
    assert resampled.shape == (32000,)


def test_log_mel_shape_and_non_negativity():
    wave = np.random.default_rng(1).normal(0, 0.1, 32000).astype(np.float32)
    mel = log_mel_spectrogram(wave)
    assert mel.shape == (128, 63)
    assert np.all(mel >= 0.0)


def test_model_forward_and_gradient_flow():
    model = VoiceSpoofNet()
    x = torch.randn(4, 128, 63)
    y = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    logits = model(x)
    assert logits.shape == (4, 1)

    loss = torch.nn.BCEWithLogitsLoss()(logits, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_compute_eer_exact_boundaries():
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    perfect = np.array([0.05, 0.1, 0.15, 0.85, 0.9, 0.95], dtype=np.float32)
    assert compute_eer(y_true, perfect) == 0.0


def test_telecom_augmentation_preserves_shape():
    wave = np.random.default_rng(7).normal(0, 0.2, 32000).astype(np.float32)
    aug = telecom_augment(wave, np.random.default_rng(7))
    assert aug.shape == (32000,)
    assert np.max(np.abs(aug)) <= 1.05


def test_smoke_training_end_to_end():
    metrics = train(max_samples=40, epochs=2, batch_size=8, smoke=True)
    assert 0.0 <= metrics["best_val_eer"] <= 1.0
    assert len(metrics["history"]) == 2