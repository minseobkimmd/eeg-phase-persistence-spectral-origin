# -*- coding: utf-8 -*-
"""Standalone reference preprocessing script for Dortmund Vital Study (OpenNeuro ds005385).

Implements the exact raw-to-epoch pipeline described in Methods Section 4.1:
  - 24 common 10-20 EEG channels (excluding FCz recording reference)
  - Resample 1,000 Hz -> 500 Hz
  - 50/100-Hz spectrum-fit notch filter
  - PyPREP RANSAC bad-channel interpolation and average referencing (random_state=97)
  - Zero-phase FIR bandpass: 0.5-100 Hz analysis copy; 1.0-100 Hz ICA fitting copy
  - Four-tier robust ICA cascade (extended Infomax -> extended Picard -> 125-Hz
    Infomax/Picard -> 125-Hz FastICA)
  - ICLabel artifact rejection (eye blink, eye movement, muscle, heart beat,
    channel noise; confidence >= 0.80)
  - AutoReject on non-overlapping 4.0-s epochs (random_state=97), capped at 29 clean epochs

Usage:
  python 06_code/preprocess_dortmund_ds005385.py --edf input.edf --out-npz output.npz --qc-json qc.json
"""
import argparse
import json
import os
import re
import time
import numpy as np
import mne

CANON24 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4", "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]
ARTIFACT_LABELS = {"eye blink", "eye movement", "muscle artifact", "heart beat", "channel noise"}
ICLABEL_CLASSES = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"]


def fit_ica_robust(ica_raw, n_comp):
    """Four-tier deterministic ICA convergence cascade matching the study pipeline."""
    from mne.preprocessing import ICA

    attempts = []

    def _try(raw_in, k, method, fit_params, max_iter, seed, tier, decim=1):
        t0 = time.time()
        try:
            ica = ICA(n_components=k, method=method, fit_params=fit_params, max_iter=max_iter, random_state=seed)
            ica.fit(raw_in)
            ok = bool(ica.n_iter_ < max_iter)
            rec = dict(tier=tier, solver=method, seed=seed, decim=decim, n_iter=int(ica.n_iter_), ok=ok,
                       seconds=round(time.time() - t0, 1), error="")
            if ok:
                return ica, rec
        except Exception as exc:
            rec = dict(tier=tier, solver=method, seed=seed, decim=decim, n_iter=None, ok=False,
                       seconds=round(time.time() - t0, 1), error=f"{type(exc).__name__}: {exc}"[:160])
        attempts.append(rec)
        return None, rec

    infomax = dict(extended=True)
    picard = dict(ortho=False, extended=True)
    # Tier 1: full-rate extended Infomax (seeds 97-101)
    for seed in (97, 98, 99, 100, 101):
        ica, rec = _try(ica_raw, n_comp, "infomax", infomax, 1000, seed, "T1")
        if ica is not None:
            return ica, dict(**rec, attempts=attempts)
    # Tier 2: full-rate extended Picard
    for seed in (97, 98, 99):
        ica, rec = _try(ica_raw, n_comp, "picard", picard, 500, seed, "T2")
        if ica is not None:
            return ica, dict(**rec, attempts=attempts)
    # Tiers 3-4: 125-Hz resampled fallback copy
    raw_d = ica_raw.copy().resample(125.0, npad="auto")
    k_d = max(1, min(n_comp, raw_d.info["nchan"] - 1))
    for seed in (97, 98):
        ica, rec = _try(raw_d, k_d, "infomax", infomax, 1000, seed, "T3", decim=4)
        if ica is not None:
            return ica, dict(**rec, attempts=attempts)
    for seed in (97, 98):
        ica, rec = _try(raw_d, k_d, "picard", picard, 500, seed, "T3", decim=4)
        if ica is not None:
            return ica, dict(**rec, attempts=attempts)
    for seed in (97, 98):
        ica, rec = _try(raw_d, k_d, "fastica", dict(algorithm="parallel"), 1000, seed, "T4", decim=4)
        if ica is not None:
            return ica, dict(**rec, attempts=attempts)
    return None, dict(tier="none", solver="none", seed=None, decim=0, n_iter=None, ok=False,
                      seconds=0.0, error="all solvers failed", attempts=attempts)


def preprocess_edf(edf_path, out_npz, qc_json, subject=None, iclabel_conf=0.80, max_epochs=29):
    """Run raw-to-epoch preprocessing on one OpenNeuro ds005385 eyes-closed EDF recording."""
    from pyprep import PrepPipeline
    from autoreject import AutoReject
    from mne_icalabel.iclabel import iclabel_label_components

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    raw.pick("eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, on_missing="warn")
    have = [c for c in CANON24 if c in raw.ch_names]
    if len(have) < 24:
        raise ValueError(f"Expected 24 CANON24 channels, found {len(have)}")
    raw.pick(have)
    raw.resample(500.0)
    raw.notch_filter(freqs=[50.0, 100.0], method="spectrum_fit")

    prep_params = {"ref_chs": "eeg", "reref_chs": "eeg", "line_freqs": []}
    prep = PrepPipeline(raw.copy(), prep_params, montage, ransac=True, random_state=97)
    prep.fit()

    ica_raw = prep.raw.copy().filter(l_freq=1.0, h_freq=100.0)
    ana_raw = prep.raw.copy().filter(l_freq=0.5, h_freq=100.0)
    rank = int(mne.compute_rank(ana_raw, rank=None).get("eeg", len(have)))
    n_comp = max(1, rank - 1)

    ica, ica_info = fit_ica_robust(ica_raw, n_comp)
    exclude = []
    if ica is not None:
        proba = np.asarray(iclabel_label_components(ica_raw, ica, inplace=False))
        labels = [ICLABEL_CLASSES[int(np.argmax(proba[k]))] for k in range(proba.shape[0])]
        scores = [float(proba[k].max()) for k in range(proba.shape[0])]
        exclude = [k for k, lab in enumerate(labels) if lab in ARTIFACT_LABELS and scores[k] >= iclabel_conf]
        ica.exclude = exclude
        ica.apply(ana_raw)

    epochs = mne.make_fixed_length_epochs(ana_raw, duration=4.0, overlap=0.0, preload=True)
    ar = AutoReject(n_jobs=1, random_state=97, verbose=False)
    ar.fit(epochs)
    rlog = ar.get_reject_log(epochs)
    clean = epochs[~np.asarray(rlog.bad_epochs)]
    epo_data = clean[:max_epochs].get_data().astype(np.float32)

    m_sub = re.match(r"^(sub-[A-Za-z0-9]+)", os.path.basename(edf_path))
    sub_id = subject or (m_sub.group(1) if m_sub else os.path.splitext(os.path.basename(edf_path))[0])
    np.savez_compressed(out_npz, data=epo_data, channels=np.array(have), sfreq=np.float64(500.0))
    qc = dict(
        subject=sub_id,
        session="ses-1",
        condition="restEC",
        qc=dict(
            n_channels=len(have),
            interpolated_channels=sorted(prep.interpolated_channels),
            still_noisy_channels=sorted(prep.still_noisy_channels),
            ica_tier=ica_info.get("tier"),
            ica_solver=ica_info.get("solver"),
            ica_seed=ica_info.get("seed"),
            ica_n_excluded=len(exclude),
            n_epochs_total=len(epochs),
            n_epochs_clean=len(clean),
            n_epochs_saved=int(epo_data.shape[0]),
        ),
    )
    with open(qc_json, "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)
    return qc


def main():
    parser = argparse.ArgumentParser(description="Preprocess one Dortmund Vital Study (ds005385) EDF recording.")
    parser.add_argument("--edf", required=True, help="Input EDF file path")
    parser.add_argument("--out-npz", required=True, help="Output epo_data.npz path storing cleaned 4-s epochs (keys: data, channels, sfreq)")
    parser.add_argument("--qc-json", required=True, help="Output QC summary .json path (keys: subject, session, condition, qc)")
    parser.add_argument("--subject", default=None, help="Optional participant identifier stored in qc.json")
    args = parser.parse_args()
    qc = preprocess_edf(args.edf, args.out_npz, args.qc_json, subject=args.subject)
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
