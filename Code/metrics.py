# -*- coding: utf-8 -*-
"""
metrics.py
----------
Multi-metric spectral feature suite M for the perturbation sensitivity
index S_i and the per-clip feature scalars used by the Sobol analysis.

Exact configuration:
    STFT     : n_fft = 1024, hop = 256, Hann window
               log-power stabilised as log10(|STFT|^2 + 1e-8)
    Log-Mel  : 128 mel filter banks spanning 20–8000 Hz (HTK mel scale,
               triangular filters), log10(mel-power + 1e-8)
    MFCC     : first 40 coefficients (orthonormal DCT-II of the log-mel)
    Metrics M: {RMS difference, log-STFT L2, log-Mel L2, MFCC L2,
                spectral-centroid difference} — all deviations taken
               against the baseline clip G(p_base)
    S_i      : per-metric min-max normalisation to [0,1] ACROSS the G sweep
               steps, then the mean over metrics and sweep steps (Eq. 1)

Implementation is pure numpy/scipy (no librosa dependency).
All functions expect CONDITIONED clips (see conditioning.condition_clip:
exact length + -23 LUFS) so that deviations reflect structure, not gain.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from conditioning import SAMPLE_RATE

# ── Configuration ──────────────────────────────────────────────────────────────
N_FFT   = 1024
HOP     = 256
EPS     = 1e-8
N_MELS  = 128
FMIN_HZ = 20.0
FMAX_HZ = 8000.0
N_MFCC  = 40

METRIC_NAMES = ["rms", "log_stft", "log_mel", "mfcc", "centroid"]

_WIN   = np.hanning(N_FFT)
_FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLE_RATE)      # [513]


# ── Mel filterbank (HTK scale, triangular) ─────────────────────────────────────

def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(n_mels: int = N_MELS, fmin: float = FMIN_HZ,
                   fmax: float = FMAX_HZ) -> np.ndarray:
    """Triangular mel filterbank [n_mels, n_bins] on the HTK mel scale."""
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts  = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(_FREQS)), dtype=np.float64)
    for m in range(n_mels):
        lo, ctr, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        rising  = (_FREQS - lo) / max(ctr - lo, 1e-12)
        falling = (hi - _FREQS) / max(hi - ctr, 1e-12)
        fb[m] = np.clip(np.minimum(rising, falling), 0.0, None)
    return fb


_MEL_FB = mel_filterbank()


# ── Core transforms ────────────────────────────────────────────────────────────

def power_stft(audio: np.ndarray) -> np.ndarray:
    """Power spectrogram |STFT|^2 of shape [513, T]. No centre padding."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP] * _WIN
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T


def log_power(P: np.ndarray) -> np.ndarray:
    """log10(|STFT|^2 + eps) as specified."""
    return np.log10(P + EPS)


def log_mel(P: np.ndarray) -> np.ndarray:
    """Log mel-power spectrogram [128, T] from a power spectrogram."""
    return np.log10(_MEL_FB @ P + EPS)


def mfcc(LM: np.ndarray) -> np.ndarray:
    """First N_MFCC coefficients [40, T] via orthonormal DCT-II of log-mel."""
    return dct(LM, type=2, norm="ortho", axis=0)[:N_MFCC]


def centroid_track(P: np.ndarray) -> np.ndarray:
    """Per-frame spectral centroid (Hz) [T] from a power spectrogram."""
    mag = np.sqrt(P)
    return (_FREQS @ mag) / (mag.sum(axis=0) + EPS)


def spectral_centroid(P: np.ndarray) -> float:
    """Clip-level spectral centroid (Hz): per-frame amplitude-weighted mean
    frequency, averaged over frames."""
    return float(centroid_track(P).mean())


def rms_envelope(audio: np.ndarray) -> np.ndarray:
    """Frame-wise RMS energy [T] (same 1024/256 framing as the STFT, no
    window) — the sound's temporal envelope."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    return np.sqrt((frames ** 2).mean(axis=1) + 1e-12)


def rms(audio: np.ndarray) -> float:
    x = np.asarray(audio, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


# ── Feature pack (STFT computed once per clip) ─────────────────────────────────

def features(audio: np.ndarray) -> dict:
    """All representations needed by the metric suite, for one conditioned clip."""
    P  = power_stft(audio)
    LP = log_power(P)
    LM = log_mel(P)
    return {
        "rms":      rms(audio),
        "log_stft": LP,                      # [513, T]
        "log_mel":  LM,                      # [128, T]
        "mfcc":     mfcc(LM),                # [40, T]
        "centroid": spectral_centroid(P),    # scalar (Hz)
    }


def deviations(feat: dict, feat_base: dict) -> dict[str, float]:
    """Scalar deviation per metric between one sweep clip and the baseline clip.
    delta_m( G(p^(g)), G(p_base) ) of Eq. 1."""
    return {
        "rms":      abs(feat["rms"] - feat_base["rms"]),
        "log_stft": float(np.linalg.norm(feat["log_stft"] - feat_base["log_stft"])),
        "log_mel":  float(np.linalg.norm(feat["log_mel"]  - feat_base["log_mel"])),
        "mfcc":     float(np.linalg.norm(feat["mfcc"]     - feat_base["mfcc"])),
        "centroid": abs(feat["centroid"] - feat_base["centroid"]),
    }


# ── Sensitivity index S_i (Eq. 1) ──────────────────────────────────────────────

def minmax_columns(matrix: np.ndarray) -> np.ndarray:
    """Min-max normalise each column to [0,1] across rows (sweep steps).
    A constant column (zero range) maps to all-zeros."""
    m = np.asarray(matrix, dtype=np.float64)
    lo = m.min(axis=0)
    rng = m.max(axis=0) - lo
    out = np.zeros_like(m)
    nz = rng > 0
    out[:, nz] = (m[:, nz] - lo[nz]) / rng[nz]
    return out


def sensitivity_index(dev_rows: list[dict[str, float]],
                      noise_floor: dict[str, float] | None = None,
                      gate_k: float = 3.0,
                      ) -> tuple[float, dict[str, float], list[str]]:
    """Compute S_i from the G per-step deviation dicts.

    noise_floor: optional per-metric render-to-render noise level — the
    deviations between two renders of the SAME parameter vector. Min-max
    scaling would otherwise stretch pure render noise of an unresponsive
    parameter to the full [0,1] range (S_i ≈ 0.5 artefact on
    non-deterministic backends). Any metric whose maximum raw deviation
    across the sweep does not exceed gate_k × its noise floor is treated
    as unresponsive (column zeroed). Deterministic backends have a zero
    noise floor, making the gate a no-op there.

    Returns (S_i, per_metric_means, gated_metrics) where per_metric_means
    are the min-max-normalised per-metric averages (transparency columns)."""
    matrix = np.array([[row[m] for m in METRIC_NAMES] for row in dev_rows])
    gated: list[str] = []
    if noise_floor is not None:
        for j, m in enumerate(METRIC_NAMES):
            if matrix[:, j].max() <= gate_k * float(noise_floor.get(m, 0.0)):
                matrix[:, j] = 0.0
                gated.append(m)
    norm   = minmax_columns(matrix)                    # [G, 5]
    per_metric = norm.mean(axis=0)                     # (1/G) sum_g, per metric
    s_i = float(per_metric.mean())                     # (1/|M|) sum_m
    return s_i, dict(zip(METRIC_NAMES, per_metric.astype(float))), gated


# ── Feature maps for the Variance Test ────────────────────────────────────────

VARIANCE_MAP_NAMES = ["log_stft", "log_mel", "mfcc", "rms_env", "centroid"]


def variance_maps(audio: np.ndarray) -> dict[str, np.ndarray]:
    """The five per-clip feature maps whose per-cell variance across K clips
    yields V_i. 2-D maps: log-STFT [513,T], log-mel [128,T], MFCC [40,T];
    1-D maps: RMS envelope [T], centroid track [T]. Headline map for the
    V_i ranking: log_stft."""
    P  = power_stft(audio)
    LM = log_mel(P)
    return {
        "log_stft": log_power(P),
        "log_mel":  LM,
        "mfcc":     mfcc(LM),
        "rms_env":  rms_envelope(audio),
        "centroid": centroid_track(P),
    }


# ── Per-clip feature scalars (retained; used by legacy checks/tests) ───────────

def feature_scalars(audio: np.ndarray) -> dict[str, float]:
    """Five scalar summaries per clip: RMS, mean log-STFT power, mean log-mel
    power, L2 norm of the time-averaged MFCC vector, and spectral centroid."""
    P  = power_stft(audio)
    LP = log_power(P)
    LM = log_mel(P)
    return {
        "rms":             rms(audio),
        "log_stft_energy": float(LP.mean()),
        "log_mel_energy":  float(LM.mean()),
        "mfcc_norm":       float(np.linalg.norm(mfcc(LM).mean(axis=1))),
        "centroid":        spectral_centroid(P),
    }
