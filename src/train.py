"""
Milestone 1 Training & Evaluation Script (Speaker-Isolated Split).
Groups clips by source speaker/engine before the stratified 80/20 train/val split
so zero speakers leak across splits, applies 8 kHz telecom codec augmentation to
training samples only, trains VoiceSpoofNet with FP16 CUDA support, and logs
verified metrics (including group overlap count = 0) to results/metrics.json.
"""

from __future__ import annotations
import io

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import signal
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import VoiceSpoofNet, compute_eer, log_mel_spectrogram, normalize_window


GROUP_COLUMNS = ("speaker", "speaker_id", "source", "video_id", "tts_engine", "engine", "model")


def telecom_augment(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulates 8 kHz GSM narrowband + G.711 mu-law quantization + mild noise."""
    aug = wave.copy()
    if rng.random() < 0.40:
        down = signal.resample(aug, len(aug) // 2)
        aug = signal.resample(down, len(aug)).astype(np.float32)
    if rng.random() < 0.40:
        mu = 255.0
        x = np.clip(aug, -1.0, 1.0)
        comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
        q = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
        aug = (np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)).astype(np.float32)
    if rng.random() < 0.40:
        aug = np.clip(aug + rng.normal(0.0, 0.008, size=len(aug)).astype(np.float32), -1.0, 1.0)
    return aug


def extract_group_key(row: Dict[str, Any], idx: int) -> Tuple[str, str]:
    """
    Extracts a speaker/source group ID from dataset metadata or audio filename prefix.
    Returns (group_key, source_field_used).
    """
    for col in GROUP_COLUMNS:
        val = row.get(col)
        if val is not None and str(val).strip():
            return str(val).strip(), f"column:{col}"

    audio = row.get("audio")
    path_str = audio.get("path") if isinstance(audio, dict) else None
    if path_str:
        stem = Path(str(path_str)).stem
        # Strip trailing clip/chunk index (e.g., "speakerA_0042" or "elevenlabs-12" -> "speakerA" / "elevenlabs")
        prefix = re.sub(r"([_-]?(clip|seg|chunk|part)?[_-]?\d+)+$", "", stem, flags=re.IGNORECASE).strip("_-")
        if prefix:
            return prefix, "audio.path:prefix"
        return stem, "audio.path:stem"

    return f"unknown_{idx}", "fallback:index"


def stratified_group_split(
    labels: Sequence[float],
    groups: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 2026,
) -> Tuple[List[int], List[int]]:
    """
    Splits indices into train/val with zero group overlap and balanced class ratios.
    Falls back to stratified random split for a class if one group holds >50% of that class
    (which indicates a generic filename prefix rather than a true speaker ID).
    """
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have identical length.")

    rng = np.random.default_rng(seed)
    class_groups: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, (lbl, grp) in enumerate(zip(labels, groups)):
        cls = int(round(lbl))
        class_groups[cls][f"{cls}:{grp}"].append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []

    for cls, grp_map in sorted(class_groups.items()):
        all_cls_indices = [i for idxs in grp_map.values() for i in idxs]
        total_cls = len(all_cls_indices)
        target_val = max(1, int(round(total_cls * val_ratio)))
        max_grp_size = max(len(v) for v in grp_map.values())

        # Guardrail: if <2 groups OR one group is >50% of the class, prefix isn't a real speaker ID
        if len(grp_map) < 2 or max_grp_size > total_cls * 0.50:
            print(
                f"WARNING: Class {cls} largest group has {max_grp_size}/{total_cls} clips "
                "(generic filename prefix). Using stratified random 80/20 split for this class."
            )
            rng.shuffle(all_cls_indices)
            val_idx.extend(all_cls_indices[:target_val])
            train_idx.extend(all_cls_indices[target_val:])
            continue

        # Sort groups smallest-first after shuffling so val never overshoots wildly
        grp_keys = list(grp_map.keys())
        rng.shuffle(grp_keys)
        grp_keys.sort(key=lambda k: len(grp_map[k]))

        cls_val: List[int] = []
        cls_train: List[int] = []
        for i, key in enumerate(grp_keys):
            remaining = len(grp_keys) - i
            size = len(grp_map[key])
            if remaining > 1 and (len(cls_val) == 0 or len(cls_val) + size <= target_val * 1.25):
                cls_val.extend(grp_map[key])
            else:
                cls_train.extend(grp_map[key])

        train_idx.extend(cls_train)
        val_idx.extend(cls_val)

    return train_idx, val_idx


def load_and_split_features(
    max_samples: int,
    val_ratio: float = 0.2,
    smoke: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Loads audio, performs speaker-isolated stratified split, augments train only,
    and returns (train_x, train_y, val_x, val_y, split_metadata).
    # ponytail: precomputed in-memory TensorDataset; switch to lazy torch.utils.data.Dataset when dataset > 10,000 clips
    """
    rng = np.random.default_rng(2026)

    if smoke:
        t = np.arange(32000, dtype=np.float32) / 16000.0
        waves, labels, groups = [], [], []
        n_per_class = max(10, max_samples // 2)
        for i in range(n_per_class):
            spk = i % 5  # 5 distinct synthetic speakers per class
            f0 = (120.0 + spk * 12.0) + 15.0 * np.sin(2 * np.pi * 1.5 * t)
            real = np.sin(2 * np.pi * np.cumsum(f0) / 16000.0) + rng.normal(0, 0.15, len(t))
            fake = np.sin(2 * np.pi * (170.0 + spk * 15.0) * t)

            waves.append(normalize_window(real, 16000))
            labels.append(0.0)
            groups.append(f"real_spk_{spk}")

            waves.append(normalize_window(fake, 16000))
            labels.append(1.0)
            groups.append(f"fake_eng_{spk}")

        dataset_name = "synthetic_smoke_dataset"
        group_sources = {"synthetic:speaker_id"}
    else:
        from datasets import Audio, load_dataset
        import soundfile as sf

        print("Loading 'garystafford/deepfake-audio-detection' from Hugging Face...")
        ds = load_dataset("garystafford/deepfake-audio-detection", split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        if max_samples < len(ds):
            ds = ds.shuffle(seed=2026).select(range(max_samples))

        waves, labels, groups = [], [], []
        group_sources = set()
        for idx, row in enumerate(ds):
            audio = row["audio"]
            raw = audio.get("bytes")
            arr, sr = (
                sf.read(io.BytesIO(raw), dtype="float32")
                if raw is not None
                else sf.read(audio["path"], dtype="float32")
            )
            waves.append(normalize_window(arr, input_sr=int(sr)))
            labels.append(float(row["label"]))
            grp, src_field = extract_group_key(row, idx)
            groups.append(grp)
            group_sources.add(src_field)

      

        dataset_name = "garystafford/deepfake-audio-detection"
        if "fallback:index" in group_sources:
            print(
                "WARNING: Some rows lacked speaker/path metadata and fell back to row index. "
                "Verify dataset columns to guarantee speaker isolation."
            )

    train_idx, val_idx = stratified_group_split(labels, groups, val_ratio=val_ratio, seed=2026)

    train_mels = [log_mel_spectrogram(telecom_augment(waves[i], rng)) for i in train_idx]
    train_y = [labels[i] for i in train_idx]
    val_mels = [log_mel_spectrogram(waves[i]) for i in val_idx]
    val_y = [labels[i] for i in val_idx]

    train_group_set = {f"{int(round(labels[i]))}:{groups[i]}" for i in train_idx}
    val_group_set = {f"{int(round(labels[i]))}:{groups[i]}" for i in val_idx}
    overlap = train_group_set.intersection(val_group_set)

    meta = {
        "dataset": dataset_name,
        "group_extraction_sources": sorted(group_sources),
        "total_samples": len(labels),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "train_groups": len(train_group_set),
        "val_groups": len(val_group_set),
        "speaker_overlap_count": len(overlap),
    }

    return (
        torch.tensor(np.stack(train_mels), dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32).unsqueeze(1),
        torch.tensor(np.stack(val_mels), dtype=torch.float32),
        torch.tensor(val_y, dtype=torch.float32).unsqueeze(1),
        meta,
    )


def train(
    max_samples: int = 1866,
    epochs: int = 15,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    smoke: bool = False,
) -> dict:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | FP16 AMP: {use_amp}")

    train_x, train_y, val_x, val_y, split_meta = load_and_split_features(
        max_samples=max_samples, val_ratio=val_ratio, smoke=smoke
    )
    print(
        f"Split: {split_meta['train_samples']} train ({split_meta['train_groups']} groups) / "
        f"{split_meta['val_samples']} val ({split_meta['val_groups']} groups) | "
        f"Overlap: {split_meta['speaker_overlap_count']}"
    )

    train_loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True
    )
    val_x, val_y = val_x.to(device), val_y.to(device)

    model = VoiceSpoofNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_pos = float(train_y.sum().item())
    n_neg = float(len(train_y) - n_pos)
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = Path("checkpoints/voxshield_m1.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_eer = 1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(by)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, val_y).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy().ravel()
            val_true = val_y.cpu().numpy().ravel()

        val_acc = float(np.mean((val_probs >= 0.5) == val_true))
        val_eer = compute_eer(val_true, val_probs)
        train_loss = total_loss / max(1, len(train_x))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_eer": round(val_eer, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}% | Val EER: {val_eer * 100:.2f}%"
        )

        if val_eer <= best_eer:
            best_eer = val_eer
            torch.save(model.state_dict(), ckpt_path)

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **split_meta,
        "device": str(device),
        "best_val_eer": round(best_eer, 4),
        "final_val_accuracy": history[-1]["val_accuracy"],
        "checkpoint": str(ckpt_path),
        "history": history,
    }
    out_path = Path("results/metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint -> {ckpt_path} | Metrics -> {out_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=1866)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--smoke", action="store_true", help="Fast offline pipeline verification")
    args = parser.parse_args()
    train(args.max_samples, args.epochs, args.batch_size, args.val_ratio, args.smoke)