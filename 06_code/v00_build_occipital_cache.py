# -*- coding: utf-8 -*-
"""Build occipital (O1, O2) 4-s epoch NPZ caches from preprocessed EEG archives.

Converts per-subject preprocessed 4-s epoch directories containing:
  - epo_data.npz : keys 'data' (n_epochs, n_channels, 2000) float32 at 500 Hz
                   and 'channels' (1D array of channel labels including O1, O2)
  - qc.json      : JSON metadata with 'subject', 'session', and optional 'condition'

Outputs:
  <out-dir>/cache_tdbrain/<subject>.npz
  <out-dir>/cache_dortmund/<subject>.npz

Each output NPZ contains:
  data (E, 2, 2000) float32, channels ['O1', 'O2'], fs=500.0, subject, session.

Environment variables (overridden by CLI flags):
  TDBRAIN_PREPROC_DIR   Path to preprocessed TDBRAIN restEC subject directories
  DORTMUND_PREPROC_DIR  Path to preprocessed Dortmund ds005385 subject directories
  EEG_RESULTS_DIR       Output directory (defaults to results/ or 04_results/)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import numpy as np

FS = 500.0
SAMPLES_PER_EPOCH = 2000
TARGET_CH = ["O1", "O2"]


def _default_roots():
    v13_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj_root = v13_root if os.path.isdir(os.path.join(v13_root, "code")) else os.path.dirname(v13_root)
    res_dir = os.environ.get(
        "EEG_RESULTS_DIR",
        os.path.join(proj_root, "results")
        if os.path.isdir(os.path.join(proj_root, "results"))
        else os.path.join(v13_root, "04_results"),
    )
    td_dir = os.environ.get("TDBRAIN_PREPROC_DIR", os.path.join(proj_root, "data", "tdbrain_preprocessed"))
    do_dir = os.environ.get("DORTMUND_PREPROC_DIR", os.path.join(proj_root, "data", "dortmund_preprocessed"))
    return td_dir, do_dir, res_dir


def _extract_o1_o2(epo_path: str):
    z = np.load(epo_path, allow_pickle=False)
    data = z["data"]
    ch = [str(c) for c in z["channels"]]
    if data.ndim != 3 or data.shape[1] != len(ch):
        return None, "shape"
    if not all(c in ch for c in TARGET_CH):
        return None, "channels"
    if data.shape[2] != SAMPLES_PER_EPOCH:
        return None, f"samples_{data.shape[2]}"
    idx = [ch.index(c) for c in TARGET_CH]
    return np.ascontiguousarray(data[:, idx, :].astype(np.float32)), None


def build_tdbrain(td_dir: str, out_dir: str) -> int:
    if not os.path.isdir(td_dir):
        print(f"[SKIP] TDBRAIN directory not found: {td_dir}", flush=True)
        return 0
    cache_dir = os.path.join(out_dir, "cache_tdbrain")
    os.makedirs(cache_dir, exist_ok=True)
    recs = []
    for d in sorted(os.listdir(td_dir)):
        p = os.path.join(td_dir, d)
        qpath = os.path.join(p, "qc.json")
        epath = os.path.join(p, "epo_data.npz")
        if not (os.path.isdir(p) and os.path.exists(qpath) and os.path.exists(epath)):
            continue
        with open(qpath, encoding="utf-8") as fh:
            meta = json.load(fh)
        sub = str(meta.get("subject") or d)
        ses = str(meta.get("session") or "ses-1")
        m = re.search(r"ses-(\d+)", ses)
        ses_num = int(m.group(1)) if m else 1
        recs.append((sub, ses_num, ses, epath))

    # Keep earliest session per unique participant
    chosen = {}
    for sub, ses_num, ses, epath in sorted(recs, key=lambda r: (r[0], r[1], r[2])):
        if sub not in chosen:
            chosen[sub] = (ses, epath)

    saved = 0
    for sub, (ses, epath) in sorted(chosen.items()):
        d2, err = _extract_o1_o2(epath)
        if err is not None:
            print(f"[WARN] TDBRAIN {sub} skipped ({err})", flush=True)
            continue
        np.savez(
            os.path.join(cache_dir, f"{sub}.npz"),
            data=d2,
            channels=np.array(TARGET_CH),
            fs=np.float32(FS),
            subject=str(sub),
            session=str(ses),
        )
        saved += 1
    print(f"[OK] TDBRAIN cache built: {saved} participants -> {cache_dir}", flush=True)
    return saved


def build_dortmund(do_dir: str, out_dir: str) -> int:
    if not os.path.isdir(do_dir):
        print(f"[SKIP] Dortmund directory not found: {do_dir}", flush=True)
        return 0
    cache_dir = os.path.join(out_dir, "cache_dortmund")
    os.makedirs(cache_dir, exist_ok=True)
    saved = 0
    for d in sorted(os.listdir(do_dir)):
        p = os.path.join(do_dir, d)
        qpath = os.path.join(p, "qc.json")
        epath = os.path.join(p, "epo_data.npz")
        if not (os.path.isdir(p) and os.path.exists(qpath) and os.path.exists(epath)):
            continue
        with open(qpath, encoding="utf-8") as fh:
            meta = json.load(fh)
        sub = str(meta.get("subject") or d)
        ses = str(meta.get("session") or "ses-1")
        d2, err = _extract_o1_o2(epath)
        if err is not None:
            print(f"[WARN] Dortmund {sub} skipped ({err})", flush=True)
            continue
        np.savez(
            os.path.join(cache_dir, f"{sub}.npz"),
            data=d2,
            channels=np.array(TARGET_CH),
            fs=np.float32(FS),
            subject=str(sub),
            session=str(ses),
        )
        saved += 1
    print(f"[OK] Dortmund cache built: {saved} participants -> {cache_dir}", flush=True)
    return saved


def main():
    td_def, do_def, out_def = _default_roots()
    ap = argparse.ArgumentParser(description="Build O1/O2 4-s epoch NPZ caches for Mode 2 reproduction.")
    ap.add_argument("--tdbrain-dir", default=td_def, help="Preprocessed TDBRAIN restEC directory")
    ap.add_argument("--dortmund-dir", default=do_def, help="Preprocessed Dortmund ds005385 directory")
    ap.add_argument("--out-dir", default=out_def, help="Output directory for cache_tdbrain/ and cache_dortmund/")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    n_td = build_tdbrain(args.tdbrain_dir, args.out_dir)
    n_do = build_dortmund(args.dortmund_dir, args.out_dir)
    if n_td == 0 and n_do == 0:
        raise SystemExit(
            "No caches built. Provide --tdbrain-dir / --dortmund-dir or set "
            "TDBRAIN_PREPROC_DIR / DORTMUND_PREPROC_DIR."
        )


if __name__ == "__main__":
    main()
