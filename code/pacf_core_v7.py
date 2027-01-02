# -*- coding: utf-8 -*-
"""v7 core: Myrov pACF / lifetime from 4-s cleaned EEG epochs (valid-filtered segments).

Implements:
- complex Morlet filtering with omega0 = 7.5 cycles (Myrov et al. 2024 public code)
- valid convolution only (no phase pairs across epoch boundaries)
- pACF C1(tau) = |sum_epochs sum_t u(t+k) conj(u(t))| / sum_epochs (Lv-k)
- lag grid in cycles 0..max cycles, step 0.1; integer lag samples via rint(c*fs/f)
- mean instantaneous frequency (diagnostic / Myrov correction sensitivity)
- Myrov code-faithful lifetime (plateau-trimmed CDF) and paper/simple full-sum CDF
- analytic Gaussian C1 curve from PSD * |H|^2
- finite-record PSD-matched Gaussian and Fourier phase-randomised surrogates
"""
from __future__ import annotations
import numpy as np
from scipy.fft import rfft, irfft, fft, ifft, next_fast_len
from pdr_core import morlet_kernel

FS = 500.0
CYCLES_ORIG = np.arange(200) / 10.0          # 0.0 ... 19.9
CYCLES_COMMON = np.arange(161) / 10.0        # 0.0 ... 16.0 (feasible for all IAF>=7.25)


def filter_valid_batch(data, kernel):
    """data (E,C,T) real; kernel (K,) complex. Valid linear convolution per epoch/channel."""
    data = np.asarray(data, dtype=float)
    E, C, T = data.shape
    K = len(kernel)
    Lv = T - K + 1
    if Lv <= 0:
        raise ValueError("kernel longer than epoch")
    n = next_fast_len(T + K - 1)
    X = fft(data, n=n, axis=-1)
    H = fft(kernel, n=n)
    y = ifft(X * H[None, None, :], axis=-1)
    # valid convolution starts at K-1 (same as scipy.signal.fftconvolve(mode='valid'))
    return y[:, :, K - 1:K - 1 + Lv]


def unit_phasors(W):
    """Unit phasors of complex filtered signal; zeros -> 0 with zero weight."""
    mag = np.abs(W)
    u = np.zeros_like(W)
    ok = mag > 1e-15
    u[ok] = W[ok] / mag[ok]
    return u, mag


def autocorr_sum(u):
    """Return S[k]=sum_epochs sum_t u(t+k) conj(u(t)) for k=0..Lv-1, and counts.
    u: (E,C,Lv) complex.
    Returns S (C,Lv) complex, N (Lv,) float (pairs per channel same)."""
    E, C, Lv = u.shape
    n = next_fast_len(2 * Lv)
    F = fft(u, n=n, axis=-1)
    ac = ifft(F * np.conj(F), axis=-1)[:, :, :Lv]   # complex autocorr, k>=0
    S = ac.sum(axis=0)
    N = E * (Lv - np.arange(Lv))
    return S, N.astype(float)


def pacf_from_u(u, cycles, f_ref, fs=FS):
    """Observed pACF curve(s) for unit phasors u (E,C,Lv)."""
    S, N = autocorr_sum(u)
    Lv = u.shape[-1]
    k = np.rint(np.asarray(cycles) * fs / f_ref).astype(int)
    if k.max() >= Lv:
        return None, k
    vals = S[:, k] / N[k][None, :]
    return np.abs(vals), k


def pacf_from_autocorr(S, N, cycles, f_ref, fs=FS):
    Lv = S.shape[-1]
    k = np.rint(np.asarray(cycles) * fs / f_ref).astype(int)
    ok = k < Lv
    out = np.full((S.shape[0], len(cycles)), np.nan)
    if ok.any():
        out[:, ok] = np.abs(S[:, k[ok]] / N[k[ok]][None, :])
    return out, k


def mean_inst_freq(u, fs=FS):
    """Mean instantaneous frequency per epoch/channel from phase increments within valid segment."""
    # angle of consecutive unit phasors; ignores zeros
    d = np.angle(u[..., 1:] * np.conj(u[..., :-1]))
    return d.mean(axis=-1, keepdims=False) * fs / (2 * np.pi)


def gaussian_C1(r):
    """F_1(r) = (pi/4) r 2F1(1/2,1/2;2;r^2)."""
    from scipy.special import hyp2f1
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1.0)
    return (np.pi / 4.0) * r * hyp2f1(0.5, 0.5, 2.0, r * r)


def gaussian_r_curve(psd, freqs, kernel, taus, fs=FS):
    """Spectral prediction r(tau) using one-sided PSD and FFT of complex Morlet kernel."""
    # kernel response at positive bins 0..F-1 of the corresponding real-FFT length
    n = 2 * (len(freqs) - 1)
    H = np.fft.fft(kernel, n=n)[:len(freqs)]
    G = np.asarray(psd, float) * (np.abs(H) ** 2)
    ph = np.exp(2j * np.pi * freqs[:, None] * np.asarray(taus)[None, :])
    return np.abs((G[:, None] * ph).sum(axis=0) / G.sum())


def spectral_centroid(psd, freqs, kernel):
    n = 2 * (len(freqs) - 1)
    H = np.fft.fft(kernel, n=n)[:len(freqs)]
    G = np.asarray(psd, float) * (np.abs(H) ** 2)
    return float((freqs * G).sum() / G.sum())


def cdf_lifetime_myrov(C):
    """Port of Myrov transform_to_cdf + argmax cumulative threshold 0.9.

    Plateau detection: first index with 3 consecutive |diff(C)| <= 1e-3; drop from that
    index onward (matching np.convolve(..., full) argmax used in public code).
    Returns lifetime in cycles-grid index value (caller maps to cycles).
    If no plateau detected, fallback to full-curve CDF (documented in v7 plan),
    flagged by returned flag=1; if sum<=0 -> nan, flag=2."""
    C = np.asarray(C, float)
    C = np.where(np.isfinite(C), C, 0.0)
    d = np.abs(np.diff(C))
    th = np.convolve((d <= 1e-3).astype(int), np.ones(3, dtype=int))
    baseline = int(np.argmax(th)) if th.size else 0
    flag = 0
    if baseline == 0:
        baseline = len(C)  # full-curve fallback
        flag = 1
    c2 = C.copy()
    if baseline < len(C):
        c2[baseline:] = 0.0
    s = c2.sum()
    if not np.isfinite(s) or s <= 0:
        return np.nan, flag, 2
    cdf = np.cumsum(c2) / s
    idx = int(np.argmax(cdf > 0.9))
    if cdf[idx] <= 0.9:
        return float(len(C) - 1), flag, 0
    return float(idx), flag, 0


def lifetime_from_curve(C, grid_cycles, method="myrov"):
    """Return lifetime in cycles. myrov: plateau-trimmed CDF; paper: full-sum CDF."""
    C = np.asarray(C, float)
    grid_cycles = np.asarray(grid_cycles, float)
    if method == "paper":
        c = np.where(np.isfinite(C), C, 0.0)
        s = c.sum()
        if s <= 0:
            return np.nan, 2
        cdf = np.cumsum(c) / s
        idx = int(np.argmax(cdf > 0.9))
        return float(grid_cycles[idx]), 0
    idx, flag, status = cdf_lifetime_myrov(C)
    if not np.isfinite(idx):
        return np.nan, status
    return float(grid_cycles[int(idx)]), flag


def smooth_gaussian_noise_epochs(psd, freqs, E, T, rng, fs=FS):
    """Generate PSD-matched Gaussian real epochs by inverse rFFT (one-sided PSD).
    Each epoch independent, periodic; finite-record periodic continuation effects
    removed by the caller's valid filtering only? We instead generate longer records
    and extract central T samples to avoid periodic endpoint artificiality."""
    # Generate length T only for memory; caller may request T_long. We keep API simple:
    F = len(freqs)
    # rfft bins 0..1000; PSD at f=k*fs/2000; equal split? For real signal rfft coefficient variance
    # E|X_k|^2 proportional to one-sided PSD; use sqrt(PSD*scale/2) for complex amplitudes.
    # Normalise PSD arbitrary units only by shape; scale fixed so time variance ~ sum PSD.
    df = freqs[1] - freqs[0]
    amp = np.sqrt(np.maximum(psd, 0.0) * df)
    amp = amp / np.sqrt(np.mean(amp ** 2) + 1e-30) * 20.0  # arbitrary fixed scale
    zr = rng.standard_normal((E, F)); zi = rng.standard_normal((E, F))
    spec = (zr + 1j * zi) * amp[None, :] / np.sqrt(2.0)
    spec[:, 0] = 0.0
    if F % 2 == 1:  # 1001 bins -> Nyquist index 1000 is Nyquist for N=2000
        spec[:, -1] = np.real(spec[:, -1])
    x = irfft(spec, n=T, axis=-1)
    return x


def fourier_surrogate_epochs(data, rng):
    """Phase-randomise each epoch channel preserving magnitudes; common rotation across C."""
    data = np.asarray(data, float)  # (E,C,T)
    E, C, T = data.shape
    X = rfft(data, axis=-1)  # (E,C,F)
    F = X.shape[-1]
    # common random phase across channels, per epoch/frequency, Hermitian-consistent
    phi = rng.uniform(0, 2 * np.pi, size=(E, F))
    rot = np.exp(1j * phi)
    rot[:, 0] = 1.0
    if T % 2 == 0:
        rot[:, -1] = 1.0
    Y = X * rot[:, None, :]
    return irfft(Y, n=T, axis=-1)
