#!/usr/bin/env python3
"""Preprocess the REFED EEG-fNIRS dataset into sliding-window feature vectors.

This script converts the raw .mat files into a set of per-subject NumPy archives
(`*.npz`) containing aligned EEG features, fNIRS features, and dynamic valence /
arousal labels.  It is designed to be lightweight and CPU-only.

Output structure
----------------
data/processed/refed_features_v1/
    subject_01.npz  -> keys: eeg (N, D_eeg), fnirs (N, D_fnirs),
                       valence (N,), arousal (N,), valence_bin (N,),
                       arousal_bin (N,), video_id (N,), subject_id (N,)
    subject_02.npz
    ...
    config.json     -> feature names, band definitions, window parameters
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

warnings.filterwarnings("ignore", category=RuntimeWarning)

EEG_FS = 1000.0
FNIRS_FS = 47.62  # from REFED README
FNIRS_TYPES = ["HbO", "HbR", "HbT"]
EEG_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 31.0),
    "gamma": (31.0, 47.0),
}


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess REFED into features")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "refed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "refed_features_v1",
    )
    parser.add_argument("--window-sec", type=float, default=4.0)
    parser.add_argument("--step-sec", type=float, default=1.0)
    parser.add_argument("--baseline-correct", action="store_true", default=True)
    parser.add_argument("--no-baseline-correct", action="store_false", dest="baseline_correct")
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    return parser.parse_args()


def load_video_info(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "Video_info.csv"
    df = pd.read_csv(path)
    # Clean column names that may contain BOM / spaces
    df.columns = [c.strip("\ufeff").strip() for c in df.columns]
    return df


def load_bad_channels(raw_dir: Path, subject: int) -> set[int]:
    """Return 0-indexed channel indices marked as bad (0 in reservations file)."""
    path = raw_dir / "fNIRS_reservations.csv"
    df = pd.read_csv(path)
    row = df.loc[df.iloc[:, 0] == subject]
    if row.empty:
        return set()
    vals = row.iloc[0, 1:].astype(int).values
    return {i for i, v in enumerate(vals) if v == 0}


def load_annotations(raw_dir: Path, subject: int, video_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous valence and arousal annotations (length = video seconds)."""
    path = raw_dir / "annotations" / f"{subject}_label.mat"
    mat = loadmat(str(path), squeeze_me=False)
    key = f"video_{video_id}"
    labels = mat[key]  # shape (T, 2)
    # Column ordering inferred from README: 2 * time -> valence, arousal
    return labels[:, 0].astype(np.float32), labels[:, 1].astype(np.float32)


def load_video_signals(
    raw_dir: Path,
    subject: int,
    video_id: int,
    modality: str,
) -> np.ndarray:
    """Load EEG or fNIRS video signals for one subject/video."""
    mod_dir = raw_dir / "data" / str(subject)
    fname = f"{modality}_videos.mat"
    mat = loadmat(str(mod_dir / fname), squeeze_me=False)
    return mat[f"video_{video_id}"]


def load_baseline_signals(
    raw_dir: Path,
    subject: int,
    video_id: int,
    modality: str,
) -> np.ndarray | None:
    """Load baseline signal for a specific video if available."""
    mod_dir = raw_dir / "data" / str(subject)
    fname = f"{modality}_baselines.mat"
    path = mod_dir / fname
    if not path.exists():
        return None
    mat = loadmat(str(path), squeeze_me=False)
    key = f"video_{video_id}"
    if key not in mat:
        return None
    return mat[key]


def _samples_for_seconds(sec: float, fs: float, total_samples: int) -> int:
    """Return integer sample count for a duration, bounded by total length."""
    n = int(round(sec * fs))
    return min(n, total_samples)


def extract_eeg_features(
    signal: np.ndarray,
    fs: float = EEG_FS,
    nperseg: int = 1000,
    noverlap: int = 500,
) -> np.ndarray:
    """Extract log band-power features from an EEG window.

    A 1-47 Hz bandpass filter and common average reference (CAR) are applied
    before the Welch estimate.

    Parameters
    ----------
    signal : ndarray, shape (n_channels, n_samples)

    Returns
    -------
    features : ndarray, shape (n_channels * n_bands,)
    """
    n_channels, n_samples = signal.shape
    n_bands = len(EEG_BANDS)

    # Bandpass filter (1-47 Hz)
    sos = butter(4, [1.0, 47.0], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, signal, axis=1)
    # Common average reference
    filtered = filtered - filtered.mean(axis=0, keepdims=True)

    feats = np.zeros(n_channels * n_bands, dtype=np.float32)
    freqs, psd = welch(filtered, fs=fs, nperseg=nperseg, noverlap=noverlap, axis=1)
    for b_idx, (band_name, (low, high)) in enumerate(EEG_BANDS.items()):
        mask = (freqs >= low) & (freqs < high)
        # Integrate power in band; use log(x + eps) so tiny EEG powers are
        # mapped to a meaningful log scale instead of being collapsed by log1p.
        power = psd[:, mask].sum(axis=1)
        log_power = np.log(power + 1e-12)
        feats[b_idx * n_channels : (b_idx + 1) * n_channels] = log_power
    return feats


def extract_fnirs_features(
    signal: np.ndarray,
    fs: float = FNIRS_FS,
) -> np.ndarray:
    """Extract statistical features from an fNIRS window.

    Parameters
    ----------
    signal : ndarray, shape (6 signal types, 51 channels, n_samples)

    Returns
    -------
    features : ndarray, shape (3 signal types * 51 channels * 3 stats,)
    """
    n_samples = signal.shape[-1]
    n_types = len(FNIRS_TYPES)
    n_channels = signal.shape[1]
    n_stats = 3  # mean, std, slope
    feats = np.zeros(n_types * n_channels * n_stats, dtype=np.float32)
    time = np.arange(n_samples, dtype=np.float32) / fs
    for t_idx, t_name in enumerate(FNIRS_TYPES):
        type_idx = t_idx  # HbO/HbR/HbT are the first three
        for ch in range(n_channels):
            x = signal[type_idx, ch, :].astype(np.float32)
            offset = (t_idx * n_channels + ch) * n_stats
            feats[offset] = np.mean(x)
            feats[offset + 1] = np.std(x)
            if n_samples > 1:
                feats[offset + 2] = np.polyfit(time, x, 1)[0]
            else:
                feats[offset + 2] = 0.0
    return feats


def mask_bad_fnirs_features(
    features: np.ndarray,
    bad_channels: set[int],
    n_channels: int = 51,
    n_stats: int = 3,
) -> np.ndarray:
    """Zero out features corresponding to bad fNIRS channels."""
    feats = features.copy()
    for ch in bad_channels:
        for t_idx in range(len(FNIRS_TYPES)):
            offset = (t_idx * n_channels + ch) * n_stats
            feats[offset : offset + n_stats] = 0.0
    return feats


def process_subject(
    raw_dir: Path,
    output_dir: Path,
    subject: int,
    window_sec: float,
    step_sec: float,
    baseline_correct: bool,
    video_df: pd.DataFrame,
) -> dict[str, int]:
    """Extract features for one subject and write an .npz file."""
    eeg_list, fnirs_list = [], []
    val_list, aro_list = [], []
    val_bin_list, aro_bin_list = [], []
    vid_list, sub_list = [], []

    bad_channels = load_bad_channels(raw_dir, subject)
    n_videos = len(video_df)

    for video_id in range(1, n_videos + 1):
        # Load signals
        eeg = load_video_signals(raw_dir, subject, video_id, "EEG")  # (64, T_eeg)
        fnirs = load_video_signals(raw_dir, subject, video_id, "fNIRS")  # (6, 51, T_fnirs)
        valence, arousal = load_annotations(raw_dir, subject, video_id)
        duration = len(valence)

        # Optional baseline correction
        if baseline_correct:
            eeg_base = load_baseline_signals(raw_dir, subject, video_id, "EEG")
            fnirs_base = load_baseline_signals(raw_dir, subject, video_id, "fNIRS")
            if eeg_base is not None:
                eeg = eeg - eeg_base.mean(axis=1, keepdims=True)
            if fnirs_base is not None:
                fnirs = fnirs - fnirs_base.mean(axis=2, keepdims=True)

        # Per-video sample rates (handles tiny rounding differences)
        eeg_sps = eeg.shape[1] / duration
        fnirs_sps = fnirs.shape[2] / duration

        window_eeg_samples = int(round(window_sec * eeg_sps))
        window_fnirs_samples = int(round(window_sec * fnirs_sps))
        step_eeg_samples = int(round(step_sec * eeg_sps))
        step_fnirs_samples = int(round(step_sec * fnirs_sps))

        max_start_sec = duration - int(window_sec)
        for start_sec in range(0, max_start_sec + 1, int(step_sec)):
            eeg_start = int(round(start_sec * eeg_sps))
            eeg_end = eeg_start + window_eeg_samples
            fnirs_start = int(round(start_sec * fnirs_sps))
            fnirs_end = fnirs_start + window_fnirs_samples

            # Guard against rounding overflow on the last window
            if eeg_end > eeg.shape[1]:
                eeg_end = eeg.shape[1]
            if fnirs_end > fnirs.shape[2]:
                fnirs_end = fnirs.shape[2]

            eeg_win = eeg[:, eeg_start:eeg_end]
            fnirs_win = fnirs[:, :, fnirs_start:fnirs_end]

            eeg_feats = extract_eeg_features(eeg_win)
            fnirs_feats = extract_fnirs_features(fnirs_win)
            fnirs_feats = mask_bad_fnirs_features(fnirs_feats, bad_channels)

            # Label at the end of the window
            label_idx = min(start_sec + int(window_sec) - 1, duration - 1)

            eeg_list.append(eeg_feats)
            fnirs_list.append(fnirs_feats)
            val_list.append(valence[label_idx])
            aro_list.append(arousal[label_idx])
            val_bin_list.append(int(valence[label_idx] > 128))
            aro_bin_list.append(int(arousal[label_idx] > 128))
            vid_list.append(video_id)
            sub_list.append(subject)

    out_path = output_dir / f"subject_{subject:02d}.npz"
    np.savez(
        out_path,
        eeg=np.asarray(eeg_list, dtype=np.float32),
        fnirs=np.asarray(fnirs_list, dtype=np.float32),
        valence=np.asarray(val_list, dtype=np.float32),
        arousal=np.asarray(aro_list, dtype=np.float32),
        valence_bin=np.asarray(val_bin_list, dtype=np.int64),
        arousal_bin=np.asarray(aro_bin_list, dtype=np.int64),
        video_id=np.asarray(vid_list, dtype=np.int64),
        subject_id=np.asarray(sub_list, dtype=np.int64),
    )
    return {
        "subject": subject,
        "samples": len(eeg_list),
        "eeg_dim": eeg_list[0].shape[0] if eeg_list else 0,
        "fnirs_dim": fnirs_list[0].shape[0] if fnirs_list else 0,
    }


def build_config(args: argparse.Namespace) -> dict:
    return {
        "eeg_fs": EEG_FS,
        "fnirs_fs": FNIRS_FS,
        "window_sec": args.window_sec,
        "step_sec": args.step_sec,
        "baseline_correct": args.baseline_correct,
        "eeg_bands": EEG_BANDS,
        "fnirs_types": FNIRS_TYPES,
        "eeg_feature_names": [f"{band}_{ch}" for band in EEG_BANDS for ch in range(64)],
        "fnirs_feature_names": [
            f"{t}_{ch}_{stat}"
            for t in FNIRS_TYPES
            for ch in range(51)
            for stat in ["mean", "std", "slope"]
        ],
        "label_threshold": 128,
    }


def main() -> int:
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    video_df = load_video_info(args.raw_dir)
    n_videos = len(video_df)
    print(f"Found {n_videos} videos in Video_info.csv")

    subjects = args.subjects or list(range(1, 33))
    summary = []
    for subject in subjects:
        print(f"Processing subject {subject:02d} ...", end=" ", flush=True)
        try:
            info = process_subject(
                raw_dir=args.raw_dir,
                output_dir=args.output_dir,
                subject=subject,
                window_sec=args.window_sec,
                step_sec=args.step_sec,
                baseline_correct=args.baseline_correct,
                video_df=video_df,
            )
            print(f"{info['samples']} windows")
            summary.append(info)
        except Exception as exc:
            print(f"FAILED: {exc}")
            summary.append({"subject": subject, "samples": 0, "error": str(exc)})

    config = build_config(args)
    config["summary"] = summary
    config_path = args.output_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved config to {config_path}")
    total = sum(s.get("samples", 0) for s in summary)
    print(f"Total windows across processed subjects: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
