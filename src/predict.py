"""Interactive CLI to pick a local .wav/.mp3/.flac voice clip and score it with VoiceSpoofNet."""

from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog

import soundfile as sf
import torch

try:
    from src.model import VoiceSpoofNet, log_mel_spectrogram, normalize_window
except ModuleNotFoundError:
    from model import VoiceSpoofNet, log_mel_spectrogram, normalize_window

DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "voxshield_m1.pt"


def pick_audio_file() -> Path:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select a voice clip (.wav, .mp3, .flac)",
        filetypes=[("Audio Files", "*.wav *.mp3 *.flac"), ("All Files", "*.*")],
    )
    root.destroy()
    if not selected:
        raise SystemExit("No file selected.")
    return Path(selected)


def load_audio(audio_path: Path) -> tuple:
    try:
        wave, sr = sf.read(audio_path, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        return wave, int(sr)
    except Exception:
        import librosa

        wave, sr = librosa.load(audio_path, sr=None, mono=True)
        return wave, int(sr)


def predict_file(
    audio_path: Path,
    checkpoint_path: Path = DEFAULT_CKPT,
    threshold: float = 0.5,
) -> float:
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    wave, sr = load_audio(audio_path)

    # ponytail: single 2s window inference; switch to sliding-window averaging when scoring clips longer than 5s
    mel = log_mel_spectrogram(normalize_window(wave, input_sr=sr))
    x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VoiceSpoofNet().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        prob = float(torch.sigmoid(model(x.to(device))).item())

    assert 0.0 <= prob <= 1.0
    label = "SPOOF" if prob >= threshold else "BONA FIDE"
    print(f"{label} | Spoof Probability: {prob * 100:.2f}% | File: {audio_path.name}")
    return prob


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else pick_audio_file()
    predict_file(target)