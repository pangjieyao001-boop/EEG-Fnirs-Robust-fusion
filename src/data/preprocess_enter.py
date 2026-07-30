#!/usr/bin/env python3
"""Preprocess the ENTER EEG-fNIRS emotion dataset into trial-level feature vectors.

ENTER is released as preprocessed (but not feature-extracted) trial-level time series:
  EEG:  preprocessed_EEG/<sid>/EEG_<tid>.mat  -> (62, N_eeg) at 1000 Hz
  HbO:  preprocessed_NIRS_HbO/<sid>/HBO_<tid>.mat -> (18, N_fnirs) at 11 Hz
  HbR:  preprocessed_NIRS_HbR/<sid>/HBR_<tid>.mat -> (18, N_fnirs) at 11 Hz

Trial indices map to discrete emotions (from dataset description.pdf):
  1--15   : sad
  16--30  : happy
  31--45  : calm
  46--60  : fear

These are mapped to binary valence / arousal and continuous SAM-scale proxies.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import welch

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ENTER acquisition parameters.
ENTER_EEG_CHANNELS = 62
ENTER_FNIRS_CHANNELS = 18
ENTER_EEG_SF = 1000.0  # Hz
ENTER_FNIRS_SF = 11.0  # Hz
ENTER_N_TRIALS = 60

# Frequency bands for EEG Welch PSD (same as REFED).
EEG_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 31.0),
    "gamma": (31.0, 47.0),
}

# Trial-index -> emotion mapping from the ENTER dataset description.
TRIAL_EMOTION_MAP = {i: "sad" for i in range(1, 16)}
TRIAL_EMOTION_MAP.update({i: "happy" for i in range(16, 31)})
TRIAL_EMOTION_MAP.update({i: "calm" for i in range(31, 46)})
TRIAL_EMOTION_MAP.update({i: "fear" for i in range(46, 61)})

# Emotion -> binary valence/arousal + continuous proxy (SAM 0--255 midpoint split).
EMOTION_TO_LABEL = {
    "sad": {"valence": 0, "arousal": 0},
    "happy": {"valence": 1, "arousal": 1},
    "calm": {"valence": 1, "arousal": 0},
    "fear": {"valence": 0, "arousal": 1},
}


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess ENTER into trial-level feature vectors")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "enter" / "ENTER dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "enter_features_v1",
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    return parser.parse_args()


def extract_eeg_features(eeg: np.ndarray, sf: float = ENTER_EEG_SF) -> np.ndarray:
    """Extract 62 x 5 log band-power features from a single EEG trial using Welch PSD.

    Parameters
    ----------
    eeg : np.ndarray, shape (62, N)
        Preprocessed EEG trial.

    Returns
    -------
    feats : np.ndarray, shape (310,)
        Log band-power features.
    """
    # Common average reference.
    eeg = eeg - eeg.mean(axis=0, keepdims=True)

    # Welch PSD; use a 2-s window (~2000 samples) with 50% overlap.
    nperseg = min(2048, eeg.shape[1])
    freqs, psd = welch(eeg, fs=sf, nperseg=nperseg, axis=1)

    feats = []
    for low, high in EEG_BANDS.values():
        band_mask = (freqs >= low) & (freqs <= high)
        power = psd[:, band_mask].mean(axis=1) + 1e-12
        feats.append(np.log10(power))
    return np.concatenate(feats).astype(np.float32)


def extract_fnirs_features(hbo: np.ndarray, hbr: np.ndarray) -> np.ndarray:
    """Extract 18 x 3 x 3 fNIRS features (mean, std, slope) from HbO/HbR/HbT.

    Returns
    -------
    feats : np.ndarray, shape (162,)
    """
    hbt = hbo + hbr
    feats = []
    for signal in [hbo, hbr, hbt]:
        mean_ = signal.mean(axis=1)
        std_ = signal.std(axis=1)
        # Linear slope via least squares.
        t = np.arange(signal.shape[1])
        slope = np.array([np.polyfit(t, ch, 1)[0] for ch in signal])
        feats.extend([mean_, std_, slope])
    return np.concatenate(feats).astype(np.float32)


def load_trial(raw_dir: Path, subject: int, trial: int) -> dict[str, np.ndarray]:
    """Load EEG, HbO, HbR for one subject/trial."""
    eeg_path = raw_dir / "preprocessed_EEG" / str(subject) / f"EEG_{trial}.mat"
    hbo_path = raw_dir / "preprocessed_NIRS_HbO" / str(subject) / f"HBO_{trial}.mat"
    hbr_path = raw_dir / "preprocessed_NIRS_HbR" / str(subject) / f"HBR_{trial}.mat"

    for p in [eeg_path, hbo_path, hbr_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing ENTER file: {p}")

    eeg = loadmat(str(eeg_path), squeeze_me=True)[f"EEG_{trial}"]
    hbo = loadmat(str(hbo_path), squeeze_me=True)[f"HBO_{trial}"]
    hbr = loadmat(str(hbr_path), squeeze_me=True)[f"HBR_{trial}"]

    return {
        "eeg": eeg.astype(np.float32),
        "hbo": hbo.astype(np.float32),
        "hbr": hbr.astype(np.float32),
    }


def process_subject(raw_dir: Path, output_dir: Path, subject: int) -> dict[str, int | float]:
    """Process one ENTER subject and write an .npz file."""
    eeg_feats_list = []
    fnirs_feats_list = []
    labels_emotion = []
    valence_bin = []
    arousal_bin = []
    valence = []
    arousal = []
    trial_ids = []

    for trial in range(1, ENTER_N_TRIALS + 1):
        try:
            data = load_trial(raw_dir, subject, trial)
        except FileNotFoundError as exc:
            print(f"  S{subject:02d} T{trial:02d}: SKIP {exc}")
            continue

        eeg_feat = extract_eeg_features(data["eeg"])
        fnirs_feat = extract_fnirs_features(data["hbo"], data["hbr"])

        emotion = TRIAL_EMOTION_MAP[trial]
        mapping = EMOTION_TO_LABEL[emotion]

        eeg_feats_list.append(eeg_feat)
        fnirs_feats_list.append(fnirs_feat)
        labels_emotion.append(emotion)
        valence_bin.append(mapping["valence"])
        arousal_bin.append(mapping["arousal"])
        valence.append(192.0 if mapping["valence"] == 1 else 64.0)
        arousal.append(192.0 if mapping["arousal"] == 1 else 64.0)
        trial_ids.append(trial)

    eeg = np.stack(eeg_feats_list, axis=0)
    fnirs = np.stack(fnirs_feats_list, axis=0)
    valence = np.array(valence, dtype=np.float32)
    arousal = np.array(arousal, dtype=np.float32)
    valence_bin = np.array(valence_bin, dtype=np.int64)
    arousal_bin = np.array(arousal_bin, dtype=np.int64)
    trial_ids = np.array(trial_ids, dtype=np.int64)
    subject_ids = np.full(len(trial_ids), subject, dtype=np.int64)

    out_path = output_dir / f"subject_{subject:02d}.npz"
    np.savez(
        out_path,
        eeg=eeg,
        fnirs=fnirs,
        valence=valence,
        arousal=arousal,
        valence_bin=valence_bin,
        arousal_bin=arousal_bin,
        video_id=trial_ids,
        subject_id=subject_ids,
    )

    return {
        "subject": subject,
        "samples": len(trial_ids),
        "eeg_dim": eeg.shape[1],
        "fnirs_dim": fnirs.shape[1],
    }


def build_config() -> dict:
    return {
        "dataset": "ENTER",
        "eeg_channels": ENTER_EEG_CHANNELS,
        "fnirs_channels": ENTER_FNIRS_CHANNELS,
        "eeg_sf": ENTER_EEG_SF,
        "fnirs_sf": ENTER_FNIRS_SF,
        "n_trials": ENTER_N_TRIALS,
        "eeg_feature_names": [f"eeg_ch{ch}_{band}" for ch in range(ENTER_EEG_CHANNELS) for band in EEG_BANDS.keys()],
        "fnirs_feature_names": [
            f"{t}_ch{ch}_{stat}"
            for t in ["HbO", "HbR", "HbT"]
            for ch in range(ENTER_FNIRS_CHANNELS)
            for stat in ["mean", "std", "slope"]
        ],
        "trial_emotion_map": TRIAL_EMOTION_MAP,
        "label_threshold": 128,
    }


def main() -> int:
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    subjects = args.subjects or list(range(1, 51))
    summary = []
    for subject in subjects:
        print(f"Processing ENTER subject {subject:02d} ...", end=" ", flush=True)
        try:
            info = process_subject(args.raw_dir, args.output_dir, subject)
            print(f"{info['samples']} trials, EEG dim {info['eeg_dim']}, fNIRS dim {info['fnirs_dim']}")
            summary.append(info)
        except Exception as exc:
            print(f"FAILED: {exc}")
            summary.append({"subject": subject, "samples": 0, "error": str(exc)})

    config = build_config()
    config["summary"] = summary
    config_path = args.output_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved config to {config_path}")
    total = sum(s.get("samples", 0) for s in summary)
    print(f"Total trials across processed subjects: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
