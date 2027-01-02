# -*- coding: utf-8 -*-
"""PDR core: phase diffusion/resetting simulation, Morlet observation, circular moments,
model fitting and held-out prediction.

Implements docs/PDR_WHITEPAPER_KO_v1.0.md sections 2-9 and Appendix A.
All arrays are float64 unless noted.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import least_squares

# ----------------------------------------------------------------------------- simulation
def simulate_phase_batch(fs, seconds, f, D, lam, n_rep, seed):
    """Exact discrete-time simulation of dphi = omega dt + sqrt(2D) dB + Poisson uniform reset.

    D, lam may be scalars or per-step arrays of length N-1 (seconds in s units).
    Returns exp(i phi) with shape (n_rep, N).
    """
    rng = np.random.default_rng(seed)
    N = int(round(fs * seconds))
    if N < 2:
        raise ValueError("need at least 2 samples")
    Dv = np.broadcast_to(np.asarray(D, dtype=float), (N - 1,))
    lv = np.broadcast_to(np.asarray(lam, dtype=float), (N - 1,))
    if np.any(Dv < 0) or np.any(lv < 0) or np.any(~np.isfinite(Dv)) or np.any(~np.isfinite(lv)):
        raise ValueError("D and lambda must be finite and nonnegative")
    omega = 2 * np.pi * f / fs
    p = -np.expm1(-lv / fs)
    steps = omega + np.sqrt(2 * Dv / fs)[None, :] * rng.normal(size=(n_rep, N - 1))
    reset = rng.random((n_rep, N - 1)) < p[None, :]
    fresh = rng.uniform(-np.pi, np.pi, size=(n_rep, N))
    phi = np.empty((n_rep, N), dtype=float)
    cur = rng.uniform(-np.pi, np.pi, size=n_rep)
    phi[:, 0] = cur
    for j in range(N - 1):
        cur = np.where(reset[:, j], fresh[:, j + 1], cur + steps[:, j])
        phi[:, j + 1] = cur
    return np.exp(1j * phi)


def simulate_jump_batch(fs, seconds, f, D, rate, jump_angles, n_rep, seed):
    """Compound-Poisson jumps: at rate `rate` add J drawn uniformly from jump_angles (rad).

    jump_angles=None gives uniform independent resets over [-pi, pi).
    Non-event steps diffuse with coefficient D.
    """
    rng = np.random.default_rng(seed)
    N = int(round(fs * seconds))
    omega = 2 * np.pi * f / fs
    p = -np.expm1(-np.asarray(rate, dtype=float) / fs)
    steps = omega + np.sqrt(2 * D / fs) * rng.normal(size=(n_rep, N - 1))
    ev = rng.random((n_rep, N - 1)) < p
    if jump_angles is None:
        jumps = rng.uniform(-np.pi, np.pi, size=(n_rep, N - 1))
    else:
        ja = np.asarray(jump_angles, dtype=float)
        jumps = ja[rng.integers(0, len(ja), size=(n_rep, N - 1))]
    phi = np.empty((n_rep, N), dtype=float)
    cur = rng.uniform(-np.pi, np.pi, size=n_rep)
    phi[:, 0] = cur
    for j in range(N - 1):
        cur = cur + steps[:, j] + np.where(ev[:, j], jumps[:, j], 0.0)
        phi[:, j + 1] = cur
    return np.exp(1j * phi)


def simulate_ar1_batch(fs, seconds, f, g, n_rep, seed):
    """Circular complex Gaussian AR(1) with autocov exp(-g|k|/fs + i omega k/fs).

    Returns the real part (variance 1/2), matching real cos(phi) variance.
    """
    rng = np.random.default_rng(seed)
    N = int(round(fs * seconds))
    a = np.exp((-g + 1j * 2 * np.pi * f) / fs)
    s = np.sqrt(1 - abs(a) ** 2)
    z = np.empty((n_rep, N), dtype=complex)
    cur = (rng.normal(size=n_rep) + 1j * rng.normal(size=n_rep)) / np.sqrt(2)
    z[:, 0] = cur
    eps = (rng.normal(size=(n_rep, N - 1)) + 1j * rng.normal(size=(n_rep, N - 1))) / np.sqrt(2)
    for j in range(N - 1):
        cur = a * cur + s * eps[:, j]
        z[:, j + 1] = cur
    return z.real


# ----------------------------------------------------------------------------- Morlet observation
def morlet_kernel(fs, f, omega0=6.0):
    """Zero-mean complex Morlet as specified (sigma_t = omega0/(2 pi f), +-5 sigma support).

    h(s) = K exp(-s^2/(2 sigma^2)) (exp(i 2 pi f s) - exp(-omega0^2/2)),  sum |h|^2 = 1.
    Positive frequency sine gives positive phase slope.
    """
    if not (0 < f < fs / 2):
        raise ValueError("invalid frequency")
    sigma = omega0 / (2 * np.pi * f)
    k = int(np.ceil(5 * sigma * fs))
    t = np.arange(-k, k + 1, dtype=float) / fs
    h = np.exp(-0.5 * (t / sigma) ** 2) * (np.exp(2j * np.pi * f * t) - np.exp(-0.5 * omega0 ** 2))
    h = h / np.sqrt(np.sum(np.abs(h) ** 2))
    return h


def morlet_apply(x, h):
    """Valid linear convolution of a real 1-D segment with the complex kernel."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("one clean 1-D segment required")
    if len(x) <= len(h):
        raise ValueError("segment shorter than kernel")
    return fftconvolve(x, h, mode="valid")


def morlet_epochs(x_epochs, fs, f, omega0=6.0):
    """Apply Morlet independently to each epoch (valid region only)."""
    h = morlet_kernel(fs, f, omega0)
    return [morlet_apply(x, h) for x in np.asarray(x_epochs)]


# ----------------------------------------------------------------------------- moments
def moments_from_segments(segments, lags, max_order=3):
    """Complex circular moments averaged over all valid pairs within each segment.

    segments: iterable of 1-D complex arrays (filtered phase proxies) or list of lists.
    Any non-finite / zero entry breaks a segment (no pair crosses a break).
    Returns M (max_order, n_lags) complex, counts (n_lags,) int.
    """
    lags = np.asarray(lags, dtype=int)
    if np.any(lags < 1):
        raise ValueError("positive sample lags required")
    sums = np.zeros((max_order, len(lags)), dtype=complex)
    counts = np.zeros(len(lags), dtype=np.int64)
    for z in segments:
        z = np.asarray(z, dtype=complex).ravel()
        if z.size == 0:
            continue
        mag = np.abs(z)
        good = np.isfinite(z) & (mag > 0)
        if good.all():
            pieces = [(0, z.size)]
        else:
            edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(np.int8)))
            pieces = list(edges.reshape(-1, 2))
        for a, b in pieces:
            if b - a <= 1:
                continue
            u = z[a:b] / np.abs(z[a:b])
            for j, k in enumerate(lags):
                if k >= len(u):
                    continue
                v = u[k:] * np.conj(u[:-k])
                counts[j] += len(v)
                vp = v
                for n in range(1, max_order + 1):
                    sums[n - 1, j] += np.sum(vp)
                    vp = vp * v
    if len(lags) and np.any(counts == 0):
        raise ValueError("no valid pairs for at least one lag")
    M = sums / np.maximum(counts, 1)[None, :]
    return M, counts


def moments_fixed_epochs(z_epochs, lags, max_order=3):
    """Fast path for equal-length, all-valid filtered epochs: sums within each epoch row.

    z_epochs: (E, L) complex array (rows are independent continuous segments).
    Equivalent to moments_from_segments(list(z_epochs), lags, max_order) when all entries
    are finite and nonzero (falls back otherwise).
    """
    Z = np.asarray(z_epochs, dtype=complex)
    if Z.ndim == 1:
        Z = Z[None, :]
    if not (np.isfinite(Z).all() and np.all(np.abs(Z) > 0)):
        return moments_from_segments([Z[i] for i in range(Z.shape[0])], lags, max_order)
    U = Z / np.abs(Z)
    E, L = U.shape
    lags = np.asarray(lags, dtype=int)
    sums = np.zeros((max_order, len(lags)), dtype=complex)
    counts = np.zeros(len(lags), dtype=np.int64)
    for j, k in enumerate(lags):
        if k >= L:
            continue
        v = U[:, k:] * np.conj(U[:, :L - k])
        counts[j] = E * (L - k)
        vp = v
        for n in range(1, max_order + 1):
            sums[n - 1, j] = np.sum(vp)
            vp = vp * v
    if np.any(counts == 0):
        raise ValueError("no valid pairs for at least one lag")
    return sums / counts[None, :], counts


def lag_table(fs, f, cycles=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)):
    ks = np.unique(np.rint(np.asarray(cycles, dtype=float) * fs / f).astype(int))
    ks = ks[ks > 0]
    tau = ks / fs
    cyc = tau * f
    return ks, tau, cyc


# ----------------------------------------------------------------------------- theory & fitting
def curve(tau, D, lam, orders=(1, 2, 3)):
    tau = np.asarray(tau, dtype=float)
    orders = np.asarray(orders, dtype=float)
    return np.exp(-(D * orders[:, None] ** 2 + lam) * tau[None, :])


def _start_values(tau, y):
    """Moment-based starts from lag-wise Gamma estimates (C1, C2 rows)."""
    c1 = np.clip(y[0].astype(float), 1e-9, 1.0)
    c2 = np.clip(y[1].astype(float), 1e-9, 1.0)
    D_lag = np.log(c1 / c2) / (3 * tau)
    lam_lag = np.log(c2 / c1 ** 4) / (3 * tau)
    D0 = float(np.nanmedian(D_lag))
    l0 = float(np.nanmedian(lam_lag))
    D0 = float(np.clip(D0 if np.isfinite(D0) else 0.5, 1e-3, 50.0))
    l0 = float(np.clip(l0 if np.isfinite(l0) else 0.5, 1e-3, 50.0))
    return D0, l0


def fit12(tau, y, fast=False, tol=1e-10, models=("D", "R", "DR")):
    """Fit models D (lambda=0), R (D=0), DR to C1 and C2 (PDR section 7.1 / Appendix A).

    tau: (m,) seconds. y: (2, m) observed C1,C2.
    Returns dict model -> dict(D, lam, sse, boundary, converged, identifiable, jac_cond, nfev).
    """
    tau = np.asarray(tau, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.shape != (2, len(tau)) or not np.isfinite(y).all():
        raise ValueError("y must be finite shape (2, n_lags)")
    if np.any(tau <= 0) or np.any(y < 0) or np.any(y > 1 + 1e-9):
        raise ValueError("invalid lags or magnitudes")
    D0, l0 = _start_values(tau, y)
    n2 = np.array([1.0, 4.0])[:, None]
    rows = len(tau)

    def expand(model, p):
        if model == "D":
            return float(p[0]), 0.0
        if model == "R":
            return 0.0, float(p[0])
        return float(p[0]), float(p[1])

    def make_res_jac(model):
        def residual(p):
            D, lam = expand(model, p)
            P = np.exp(-(D * n2 + lam) * tau[None, :])
            return (P - y).ravel()

        def jac(p):
            D, lam = expand(model, p)
            P = np.exp(-(D * n2 + lam) * tau[None, :])
            J = np.empty((2 * rows, 2 if model == "DR" else 1), dtype=float)
            J[:, 0] = (-(n2 * tau[None, :]) * P).ravel()  # d/dD (also used for R col)
            if model == "R":
                J[:, 0] = (-tau[None, :] * P).ravel()  # d/dlambda
            elif model == "DR":
                J[:, 1] = (-tau[None, :] * P).ravel()
            return J

        return residual, jac

    out = {}
    starts_by_model = {
        "D": [max(1e-3, D0 + l0), 0.1, 1.0],
        "R": [max(1e-3, D0 + l0), 0.1, 1.0],
        "DR": [(D0, l0), (max(D0, 0.1), max(l0, 0.1)), (0.1, 0.1), (1.0, 1.0)],
    }
    if fast:
        starts_by_model = {
            "D": [max(1e-3, D0 + l0), 0.5],
            "R": [max(1e-3, D0 + l0), 0.5],
            "DR": [(D0, l0), (0.5, 0.5)],
        }
    for model in models:
        residual, jac = make_res_jac(model)
        dim = 2 if model == "DR" else 1
        best = None
        for st in starts_by_model[model]:
            if dim == 1:
                x0 = np.array([max(1e-6, float(st))])
            else:
                x0 = np.array([max(1e-6, float(st[0])), max(1e-6, float(st[1]))])
            try:
                r = least_squares(residual, x0, jac=jac, bounds=(0, np.inf),
                                  gtol=tol, xtol=tol, ftol=tol, max_nfev=200)
            except Exception:
                continue
            if best is None or (r.cost < best.cost):
                best = r
        if best is None:
            out[model] = dict(D=np.nan, lam=np.nan, sse=np.nan, boundary=False,
                              converged=False, identifiable=False, jac_cond=np.nan, nfev=0)
            continue
        D, lam = expand(model, best.x)
        J = best.jac
        try:
            sv = np.linalg.svd(J, compute_uv=False)
            cond = float(sv[0] / max(sv[-1], 1e-300))
            s_min = float(sv[-1])
        except Exception:
            cond, s_min = np.inf, 0.0
        boundary = bool((D < 1e-4 and model in ("D", "DR")) or (lam < 1e-4 and model in ("R", "DR")))
        converged = bool(best.success and np.isfinite(best.cost))
        identifiable = bool(converged and np.isfinite(cond) and cond < 1e7 and
                            max(D, lam) < 1e3 and s_min > 1e-9)
        out[model] = dict(D=float(D), lam=float(lam), sse=float(2 * best.cost),
                          boundary=boundary, converged=converged, identifiable=identifiable,
                          jac_cond=cond, nfev=int(best.nfev))
    # Appendix A contract: DR is the best of the three (boundary solutions allowed)
    if "DR" in out and ("D" in out or "R" in out):
        pure = [m for m in ("D", "R") if m in out]
        bm = min(pure, key=lambda m: out[m]["sse"] if np.isfinite(out[m]["sse"]) else np.inf)
        if np.isfinite(out[bm]["sse"]) and out["DR"]["sse"] > out[bm]["sse"] + 1e-18:
            src = out[bm]
            out["DR"] = dict(D=src["D"], lam=src["lam"], sse=src["sse"], boundary=True,
                             converged=src["converged"], identifiable=src["identifiable"],
                             jac_cond=src["jac_cond"], nfev=src["nfev"])
    return out


def heldout_loss(tau, fits, C3_obs):
    """Mean squared prediction error on held-out order-3 curve for each model."""
    tau = np.asarray(tau, dtype=float)
    c3 = np.asarray(C3_obs, dtype=float)
    out = {}
    for name, f in fits.items():
        pred = curve(tau, f["D"], f["lam"], orders=(3,))[0]
        out[name] = float(np.mean((pred - c3) ** 2))
    return out


def curve_loss(tau, D, lam, obs, order=3):
    pred = curve(tau, D, lam, orders=(order,))[0]
    return float(np.mean((pred - obs) ** 2))


# ----------------------------------------------------------------------------- IAF / spectra
def periodogram_epoch(x, fs):
    """One 4 s Hann-window periodogram (linear PSD, uV^2/Hz), detrend constant."""
    from scipy.signal import periodogram
    x = np.asarray(x, dtype=float)
    f, P = periodogram(x, fs=fs, window="hann", detrend="constant", scaling="density", nfft=len(x))
    return f, P


def select_iaf(freqs, psd, lo=7.0, hi=14.0):
    """Interior local maximum in [lo,hi] with largest PSD; ties -> lower freq.

    Returns (freq or nan, status). Boundary points and missing bins are not peaks.
    """
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    idx = np.flatnonzero((freqs > lo) & (freqs < hi) & np.isfinite(psd))
    cand = []
    for i in idx:
        if i - 1 < 0 or i + 1 >= len(psd):
            continue
        if not np.isfinite(psd[i - 1]) or not np.isfinite(psd[i + 1]):
            continue
        if psd[i] > psd[i - 1] and psd[i] > psd[i + 1]:
            cand.append(i)
    if not cand:
        return np.nan, "no_peak"
    # largest PSD; exact ties -> lowest frequency
    best_val = max(psd[i] for i in cand)
    tied = [i for i in cand if psd[i] == best_val]
    i = min(tied)
    return float(freqs[i]), "ok"


def iaf_psd_fast(x, fs):
    """Vectorized average Hann periodogram over epochs & channels; matches periodogram_epoch
    shape (relative scaling identical in 7-14 Hz). x: (E,C,T) real. Returns freqs, psd."""
    from scipy.signal import get_window
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[:, None, :]
    E, C, T = x.shape
    w = get_window("hann", T, fftbins=True)
    xd = x - x.mean(axis=-1, keepdims=True)
    X = np.fft.rfft(xd * w[None, None, :], axis=-1)
    P = (np.abs(X) ** 2).mean(axis=(0, 1)) * (2.0 / (fs * np.sum(w ** 2)))
    f = np.fft.rfftfreq(T, d=1.0 / fs)
    return f, P


def iaf_full_epochs(x, fs, lo=7.0, hi=14.0):
    """IAF from 4 s epochs (already valid segments): average linear PSD over epochs & channels.

    x: array (E, C, T) of real signal (channels e.g. O1,O2).
    Returns (iaf, freqs, psd_avg, status, n_epochs).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[:, None, :]
    E, C, T = x.shape
    psd_sum = None
    freqs = None
    n = 0
    for e in range(E):
        for c in range(C):
            f, P = periodogram_epoch(x[e, c], fs)
            freqs = f
            psd_sum = P if psd_sum is None else psd_sum + P
            n += 1
    if n == 0:
        return np.nan, None, None, "no_epochs", 0
    avg = psd_sum / n
    iaf, status = select_iaf(freqs, avg, lo, hi)
    return iaf, freqs, avg, status, n


# ----------------------------------------------------------------------------- surrogates
def phase_randomize_epochs(x, rng, shared_rotation=True, eps_machine=True):
    """Fourier phase randomization within each continuous epoch.

    x: (E, C, T) real. Positive frequencies get uniform random phase; negative are conjugate;
    DC and Nyquist unchanged. If shared_rotation, the same rotation is applied to all channels.
    Returns real array with same shape (rFFT-based exact reconstruction).
    """
    x = np.asarray(x, dtype=float)
    E, C, T = x.shape
    X = np.fft.rfft(x, axis=-1)  # (E,C,F)
    F = X.shape[-1]
    n_pos = F - 1 if T % 2 == 0 else F  # exclude DC; exclude Nyquist if even
    if T % 2 == 0:
        lo, hi = 1, F - 1  # positive non-Nyquist bins [1, F-1)
    else:
        lo, hi = 1, F
    R = np.ones((E, C, F), dtype=complex)
    if shared_rotation:
        ang = rng.uniform(0, 2 * np.pi, size=(E, 1, hi - lo))
        R[:, :, lo:hi] = np.exp(1j * ang)
    else:
        ang = rng.uniform(0, 2 * np.pi, size=(E, C, hi - lo))
        R[:, :, lo:hi] = np.exp(1j * ang)
    Xr = X * R
    out = np.fft.irfft(Xr, n=T, axis=-1)
    return out


# ----------------------------------------------------------------------------- stats helpers
def bootstrap_mean_ci(x, n_boot=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = x[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), (float(lo), float(hi))


def icc_a1(x, y):
    """ICC(A,1) per McGraw & Wong (two-way random, absolute agreement, single measure)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 3:
        return np.nan
    M = np.column_stack([x, y])
    k = 2
    grand = M.mean()
    rm = M.mean(axis=1)
    cm = M.mean(axis=0)
    SSR = k * ((rm - grand) ** 2).sum()
    SSC = n * ((cm - grand) ** 2).sum()
    SSE = ((M - rm[:, None] - cm[None, :] + grand) ** 2).sum()
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    return float((MSR - MSE) / denom) if denom > 0 else np.nan
