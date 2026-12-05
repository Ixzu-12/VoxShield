"""
Milestone 1 core: 16 kHz window normalization, 128-bin Log-Mel DSP,
2-layer LSTM + Temporal Attention classifier, and Equal Error Rate (EER).
"""

from __future__ import annotations

import functools
import numpy as np
from scipy import signal
import torch
import torch.nn as nn


def normalize_window(
    waveform: np.ndarray,
    input_sr: int,
    target_sr: int = 16000,
    seconds: float = 2.0,
) -> np.ndarray:
    """Resamples to 16 kHz mono and trims/pads to an exact 2.0s (32,000-sample) window."""
    wave = np.asarray(waveform, dtype=np.float32)
    if wave.ndim > 1:
        wave = np.mean(wave, axis=-1)

    if input_sr != target_sr and len(wave) > 0:
        new_len = max(1, int(round(len(wave) * target_sr / float(input_sr))))
        wave = signal.resample(wave, new_len).astype(np.float32)

    target_len = int(target_sr * seconds)
    if len(wave) > target_len:
        wave = wave[:target_len].copy()
    elif len(wave) < target_len:
        wave = np.pad(wave, (0, target_len - len(wave)), mode="constant")

    peak = float(np.max(np.abs(wave)))
    if peak > 1e-4:
        wave = (wave / peak) * min(peak, 0.95)
    return wave.astype(np.float32)


@functools.lru_cache(maxsize=4)
def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    n_freqs = 1 + n_fft // 2
    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sample_rate).astype(int)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], max(bins[m], bins[m - 1] + 1), max(bins[m + 1], bins[m] + 1)
        for k in range(left, min(center, n_freqs)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
) -> np.ndarray:
    """Computes a (128, 63) Log-Mel Spectrogram via log(1 + power)."""
    emphasized = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])
    padded = np.pad(emphasized, (n_fft // 2, n_fft // 2), mode="reflect")

    num_frames = 1 + (len(padded) - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, n_fft),
        strides=(padded.strides[0] * hop_length, padded.strides[0]),
    ).copy()

    power = (np.abs(np.fft.rfft(frames * np.hanning(n_fft), n=n_fft, axis=1)) ** 2) / n_fft
    mel = np.dot(power, _mel_filterbank(sample_rate, n_fft, n_mels).T).T
    log_mel = np.log1p(np.maximum(mel, 0.0))

    # Enforce fixed 63 frames for 2.0s audio
    if log_mel.shape[1] >= 63:
        return log_mel[:, :63].astype(np.float32)
    return np.pad(log_mel, ((0, 0), (0, 63 - log_mel.shape[1])), mode="edge").astype(np.float32)


class VoiceSpoofNet(nn.Module):
    """
    Lightweight countermeasure returning raw logits (use BCEWithLogitsLoss for FP16 safety).
    Input: (batch, 128, 63) Log-Mel Spectrogram -> Output: (batch, 1) spoof logit.
    """

    def __init__(self, n_mels: int = 128, hidden_1: int = 64, hidden_2: int = 32) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(n_mels, hidden_1, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(hidden_1, hidden_2, batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        self.attn = nn.Linear(hidden_2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # Per-sample min-max normalization for gain invariance
        x_min = log_mel.amin(dim=(1, 2), keepdim=True)
        x_max = log_mel.amax(dim=(1, 2), keepdim=True)
        x = (log_mel - x_min) / (x_max - x_min + 1e-6)

        x = x.permute(0, 2, 1)  # (batch, 63, 128)
        out1, _ = self.lstm1(x)
        out2, (h_n, _) = self.lstm2(self.drop1(out1))

        weights = torch.softmax(self.attn(out2), dim=1)
        context = torch.sum(weights * out2, dim=1)
        summary = 0.5 * self.drop2(h_n.squeeze(0)) + 0.5 * context
        return self.head(summary)  # raw logits


def compute_eer(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Computes Equal Error Rate (FAR == FRR) where label 1 = spoof, 0 = bona fide."""
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float32).ravel()
    real_scores = y_prob[y_true == 0.0]
    fake_scores = y_prob[y_true == 1.0]
    if len(real_scores) == 0 or len(fake_scores) == 0:
        return 0.5

    thresholds = np.linspace(0.0, 1.0, 1001)
    fars = np.array([np.mean(fake_scores < t) for t in thresholds])
    frrs = np.array([np.mean(real_scores >= t) for t in thresholds])
    idx = int(np.argmin(np.abs(fars - frrs)))
    return float((fars[idx] + frrs[idx]) / 2.0)


if __name__ == "__main__":
    # Minimal runnable self-check
    dummy = np.random.randn(32000).astype(np.float32) * 0.1
    mel = log_mel_spectrogram(dummy)
    assert mel.shape == (128, 63), f"Expected (128, 63), got {mel.shape}"
    out = VoiceSpoofNet()(torch.from_numpy(mel).unsqueeze(0))
    assert out.shape == (1, 1), f"Expected (1, 1), got {out.shape}"
    print("model.py self-check passed.")