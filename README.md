# Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG

Reproducible downstream analysis code, occipital cache-extraction utilities, simulation scripts, canonical aggregate result tables, and publication figures accompanying the manuscript:

> **Kim, M. S.** (2027). *Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG.* (Submitted to *NeuroImage*)

**Author:**  
- **Min Seob Kim, MD, PhD** — City Hall Station Saint Mary's Psychiatric Clinic, 74 Sejong-daero, Jung-gu, Seoul 04526, Republic of Korea · ORCID: https://orcid.org/0000-0002-6192-5870 · Corresponding author: minseobkim.md@gmail.com

---

## Overview

Across two independent eyes-closed human resting-state EEG cohorts (**TDBRAIN**, *n* = 570; **Dortmund Vital Study**, *n* = 606; total *N* = 1,176), this repository reproduces all analyses showing that epoch-resolved Fourier magnitudes alone recover the reproducible component of short-lag phase persistence:

- **External out-of-cohort prediction (48 s occipital alpha):** Calibrated epoch-wise Gaussian spectral estimates (`A_E`, *Q*² = 0.716) and epoch-normalized mean spectra (`A_N`, *Q*² = 0.713) outperformed direct phase measurements (`P`, *Q*² = 0.685), reducing prediction MSE by 9.96% and 8.94%, respectively. An ensemble of phase-randomized surrogates (`S19`) also outperformed direct phase even without calibration (+10.89% at 48 s; +17.31% pooled).
- **Negligible incremental phase gain & direct replacement:** Restoring observed phase added +0.02% above `A_N` and −0.11% above `A_E` (one-sided 95% upper bound: +0.90% raw, +1.10% recentered); replacing observed phase with `A_E` inside the arithmetic mean-PSD (`A_M`) model changed MSE by +0.06% (95% CI, −2.45 to +3.39; pooled −0.06%).
- **Spectral aggregation mechanism:** Arithmetic mean PSD (`A_M`) cannot uniquely identify multi-epoch phase persistence. By an exact covariance identity, `ρ_M − ρ_N = Cov_e(E_e, ρ_e) / Ē`. Phase-preserving epoch amplitude rescaling shifted apparent phase gain above `A_M` from 0.02% to 26.48% while holding all Fourier phases and targets fixed.
- **Whole-scalp generalization & fingerprinting (24 channels × 5–30 Hz, 624 cells):** Epoch-wise circular-moment spectra (`A_E`) reduced mean apparent phase gain by 80.5% (valid) and 91.9% (matched circular), reproduced cross-cohort rhythmicity topographies (*r* = 0.809 vs. 0.800 for direct phase), and identified held-out individual phase maps more accurately than direct phase (67.2% vs. 59.3%; matched support 71.6% vs. 69.1%).

---

## Repository Structure

```text
.
├── code/              # 5 core shared signal-processing & surrogate helper modules
├── 06_code/           # 62 portable analysis, preprocessing, simulation, unit-test, figure & build scripts
├── 04_results/        # 93 aggregate & synthetic CSV result tables (zero participant identifiers)
├── figures/           # 10 final publication figures (PDF and PNG, 20 files)
├── CHANGELOG.md       # Release notes for v1.0.6
├── LICENSE            # MIT License
├── README.md          # This guide
└── requirements.txt   # Python dependencies
```

No participant-level raw EEG recordings, upstream clinical/OpenNeuro preprocessed participant-level epoch archives, **or participant-level derived CSVs containing source subject identifiers** are redistributed in this repository. Thirteen subject-level intermediate CSVs from local analyses are intentionally excluded to respect dataset Data Use Agreement non-redistribution safeguards (TDBRAIN V3 DUA). All reported aggregate results, bootstrap/jackknife intervals, and statistical summaries are preserved in `04_results/` (93 aggregate/synthetic CSVs, including de-identified `V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv` and `V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv`; verified free of participant identifiers and hardcoded local paths). All scripts resolve paths relative to the repository root (or optional environment variables) and run with fixed random seeds (primary unified both-cohort paired bootstrap: 5,000 draws, `seed = 42`).

---

## Public Datasets

All empirical analyses use two publicly available, de-identified eyes-closed human resting-state EEG datasets:

1. **TDBRAIN** (*n* = 570 included): Brainclinics Foundation — https://brainclinics.com/resources  
   van Dijk, H., van Wingen, G., Denys, D., Olbrich, S., van Ruth, R., & Arns, M. (2022). *Scientific Data*, 9, 333. https://doi.org/10.1038/s41597-022-01409-z
2. **Dortmund Vital Study** (*n* = 606 included): OpenNeuro `ds005385` — https://openneuro.org/datasets/ds005385  
   Getzmann, S., Gajewski, P. D., Schneider, D., & Wascher, E. (2024). *Scientific Data*, 11, 988. https://doi.org/10.1038/s41597-024-03797-w

---

## Installation

Analyses were executed with **Python 3.13**. Install dependencies in a clean virtual environment:

```bash
python -m pip install -r requirements.txt
```

---

## Reproduction Guide

### 1. Out-of-the-Box Verification & Aggregate-Only Figure Regeneration (No Raw EEG Required)

All commands below were tested in a clean extracted copy of this repository without raw EEG data or external caches (scripts resolve paths relative to the repository root and write regenerated figures to both `04_results/` and `figures/`):

```bash
# Run the 10 synthetic complex-autocorrelation analytic estimator unit tests
# (optional real-participant test is skipped automatically when cache_tdbrain/ is absent)
python 06_code/v25_analytic_unit_tests.py

# Regenerate aggregate-only Main & Supplementary figures from 04_results/*.csv
python 06_code/v87_figure1_and_s1_v32.py             # Figure 1 & Figure S1
python 06_code/v62_figure5_v22.py                    # Figure 3 & Figure S3
python 06_code/v65_figure5_whole_scalp_v22.py        # Figure 4
python 06_code/v72_figures_v24.py --fig5-only        # Figure 5
python 06_code/v51_publication_figures_v18.py --fig-s1-only  # Figure S2
python 06_code/v67_figure_s4_lifetime_vs_auc.py      # Figure S5
```

> **Note on Figures 2 and S4:** **Figure 1** and **Figure S1** are fully reproducible out-of-the-box via `v87_figure1_and_s1_v32.py` using public aggregate tables (`V45_*`, `V37_TEMPORAL_SUPPORT_CONTROLS.csv`, and `V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv`). Regenerating **Figure 2** (`v59_figures_v21.py`) and **Figure S4** (`v72_figures_v24.py` without `--fig5-only`) requires participant-level intermediate files excluded from this public release (`V36_SHAPLEY_RAW.csv`, `V42_EXP_C_CONSTRUCTIVE_PAIRS.csv`, `V42_EXP_C_DEMO_CURVES.npz`), which are reproduced by running Mode 2 below after obtaining authorized dataset access.

### 2. Full End-to-End Downstream Pipeline (From Preprocessed Public EEG)

Upstream raw-to-epoch preprocessing for OpenNeuro `ds005385` (Dortmund Vital Study) can be executed with the standalone reference script `06_code/preprocess_dortmund_ds005385.py` (500 Hz resampling, 50/100-Hz spectrum-fit notch, PyPREP, 0.5–100 Hz FIR bandpass, four-tier robust ICA/ICLabel ≥ 0.80, AutoReject, 4-s clean epochs). TDBRAIN used a pre-existing automated preprocessing archive under its data-use agreement. Provide the resulting per-subject directories via environment variables (no script editing required; all hardcoded developer paths have been eliminated):

```bash
export TDBRAIN_PREPROC_DIR=/path/to/tdbrain_preprocessed_restEC
export DORTMUND_PREPROC_DIR=/path/to/dortmund_preprocessed
export EEG_RESULTS_DIR=/path/to/working_results_dir   # optional; defaults to results/ or 04_results/
# Optional metadata paths used only by cohort demographics table generation (v78):
export TDBRAIN_PARTICIPANTS_XLSX=/path/to/TDBRAIN_participants_V3.1.xlsx
export DORTMUND_PARTICIPANTS_TSV=/path/to/dortmund_participants.tsv
```

**Expected input schemas:**

- **`TDBRAIN_PREPROC_DIR/<subject_or_session_dir>/`** and **`DORTMUND_PREPROC_DIR/<subject_dir>/`**:
  - `epo_data.npz`: `data` (`float32`, shape `(n_epochs, n_channels, 2000)`, non-overlapping 4-s epochs at `fs = 500 Hz`) and `channels` (1D string array covering the 24 common 10–20 channels: `Fp1, Fp2, F7, F3, Fz, F4, F8, FC3, FC4, T7, C3, Cz, C4, T8, CP3, CP4, P7, P3, Pz, P4, P8, O1, Oz, O2`).
  - `qc.json`: JSON object containing `{"subject": "<id>", "session": "ses-1", "condition": "restEC", "qc": {...}}`.
- **`EEG_RESULTS_DIR/cache_tdbrain/<subject>.npz`** and **`cache_dortmund/<subject>.npz`** (generated by Step 0 below):
  - `data` (`float32`, shape `(n_epochs, 2, 2000)` for `['O1', 'O2']`), `channels` (`['O1', 'O2']`), `fs` (`500.0`), `subject`, `session`.

Run the pipeline in strict topological dependency order (producing the participant-level intermediates required for Figures 1, 2, and S3 as well as all aggregate tables in `04_results/`):

0. **Occipital (`O1`, `O2`) 4-s epoch cache extraction**
   - `python 06_code/v00_build_occipital_cache.py` (reads `epo_data.npz` + `qc.json`, writes `cache_tdbrain/` and `cache_dortmund/`)
1. **Duration scaling, overlap filtering, analytic duration curves, unit tests & 4-s replication** *(strict order)*
   - `python 06_code/v18_duration_scaling.py` → writes `DURATION_SCALING_RAW.csv`, `DURATION_SCALING_RESULTS.csv`
   - `python 06_code/v19_spectral_replacement.py` → reads `DURATION_SCALING_RAW.csv`, writes `V19_DURATION_FILTERED_RAW.csv`, `V19_EPOCH_COUNTS.csv`
   - `python 06_code/v23_analytic_duration.py` → reads `V19_DURATION_FILTERED_RAW.csv`, writes `ANALYTIC_DURATION_RAW.csv`
   - `python 06_code/v25_analytic_unit_tests.py` → writes `ANALYTIC_UNIT_TESTS.csv`
   - `python 06_code/v26_analytic_4s_all.py` → reads `ANALYTIC_DURATION_RAW.csv`
2. **Interventional surrogate & transplantation benchmarks**
   - `python 06_code/v14_phase_randomization_audited.py`
   - `python 06_code/v14_transplantation_audited.py`
   - `python 06_code/v15_marginalization_audited.py`
   - `python 06_code/v17_infinite_corrected.py`
   - `python 06_code/v21_transplantation_ci.py`
3. **Exact decomposition, 2×2 Shapley, temporal-support controls, Gaussian nulls, interventions & primary bootstrap audits**
   - `python 06_code/v30_exact_decomposition_audited.py` → reads `ANALYTIC_DURATION_RAW.csv`, writes `V30_DECOMPOSITION_RAW.csv`
   - `python 06_code/v36_shapley_2x2_and_invariance.py` → reads `V30_DECOMPOSITION_RAW.csv`, writes `V36_SHAPLEY_RAW.csv`
   - `python 06_code/v32_rich_mean_psd_and_nonlinear_stress.py`
   - `python 06_code/v33_generality_stress_tests.py`
   - `python 06_code/v37_temporal_support_and_nxn_grid.py`
   - `python 06_code/v31_zero_phase_null_simulation.py`
   - `python 06_code/v38_stationary_gaussian_and_2x2_null.py`
   - `python 06_code/v39_myrov_lifetime_averaging_order.py`
   - `python 06_code/v42_v15_core_experiments.py`
   - `python 06_code/v45_v16_redundancy_and_unified_ci.py`
   - `python 06_code/v53_v19_operator_interaction.py`
   - `python 06_code/v56_v20_common_denom_contrast.py`
   - `python 06_code/v61_v22_external_risk_and_unified_alpha.py`
   - `python 06_code/v64_v22_lifetime_vs_auc_mechanism.py`
   - `python 06_code/v80_v30_final_surgical_audits.py`
   - `python 06_code/v83_primary_bootstrap_bias_audit.py`
4. **Whole-scalp 24×26 generalization, map reconstruction & final audits** *(reads `epo_data.npz` via `TDBRAIN_PREPROC_DIR` / `DORTMUND_PREPROC_DIR`)*
   - `python 06_code/v63_v22_whole_scalp_freq_generalization.py`
   - `python 06_code/v68_v23_rhythmicity_map_reconstruction.py`
   - `python 06_code/v71_v24_audits_and_idiosyncratic_maps.py`
   - `python 06_code/v78_v29_final_p0_p1_audits.py`
   - `python 06_code/v84_whole_scalp_jackknife.py`
   - `python 06_code/v85_matched_support_controls.py`
   - `python 06_code/v86_carbon_major_revisions.py`
5. **Figures, document compilation & 14-point automated audit**
   - `python 06_code/v59_figures_v21.py`
   - `python 06_code/v62_figure5_v22.py`
   - `python 06_code/v65_figure5_whole_scalp_v22.py`
   - `python 06_code/v67_figure_s4_lifetime_vs_auc.py`
   - `python 06_code/v72_figures_v24.py`
   - `python 06_code/v87_figure1_and_s1_v32.py`
   - `python 06_code/v83_build_and_audit_v32.py`

> **Note:** Scripts in `06_code/` import shared helpers from `code/` (`pacf_core_v7.py`, `pdr_core.py`, `v12_1_gauss_channels.py`, `v14_phase_randomization.py`, `v14_transplantation.py`). All local imports and hardcoded-path exclusions are verified automatically inside `v83_build_and_audit_v32.py` (Audits 9 and 14).

---

## Aggregate Result Table Naming Guide (`04_results/`)

Result CSV filenames retain their pipeline-stage version prefixes (`V19`–`V86`) for direct script traceability:

| Prefix / File | Manuscript / Supplementary Location |
|---|---|
| `V19_*`, `V20_*`, `ANALYTIC_*` | Section 2.1, Table S1a–c, Table S2b–c |
| `V30_*`, `V31_*`, `V32_*`, `V33_*`, `V36_*`, `V37_*`, `V38_*` | Tables 2–4, Tables S3b–d, S4b–g, S5a–c |
| `V42_*`, `V45_*`, `V48_*`, `V53_*`, `V56_*` | Table 2 (`V45`), Figures 1–3, Table 4 (`V48`), Tables S3e–h, S4a, S5b, S5d–e |
| `V61_*`, `V63_*`, `V64_*`, `V68_*` | Figures 4–5, Figure S3, Figure S5, Tables S4h, S6a–c |
| `V71_*`, `V78_*` | Table S3a, Table S3i, Tables S6a–b (FWER, map recovery, ID uncertainty) |
| `V80_*` | Table 3 (`D_replace`), Table S1d (uncalibrated audit) |
| `V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv` | Methods 4.4, Table S4a (primary occipital bootstrap bias & recentered UB) |
| `V84_WHOLE_SCALP_JACKKNIFE.csv` | Table 4, Table S6a Part 2 (duplicate-free two-sample delete-1 jackknife & test-only SEs) |
| `V85_*` | Table 4, Table S5a Part 2, Table S6a Part 3 (matched 4-s circular 2×2 phase randomization & 624-cell circular jackknife) |
| `V86_*` | Table S4g Part 2 (within-cohort 10-fold CV & TDBRAIN stratification), Table S6b Part 2 (group-map delete-1 jackknife), de-identified Figure S1 / Table S1c & Figure 2C tables |

---

## Figure File Mapping (`figures/`)

| Manuscript Figure | File Stem |
|---|---|
| **Figure 1** — Analysis pipeline & external out-of-cohort prediction | `FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION.{pdf,png}` |
| **Figure 2** — Non-identifiability constructive proof | `FIG1_V21_NONIDENTIFIABILITY.{pdf,png}` |
| **Figure 3** — Unified phase-preserving amplitude intervention | `FIG2_V22_UNIFIED_INTERVENTION.{pdf,png}` |
| **Figure 4** — Whole-scalp, frequency-resolved generalization (24×26) | `FIG5_V22_WHOLE_SCALP_GENERALIZATION.{pdf,png}` |
| **Figure 5** — Rhythmicity map reconstruction & fingerprinting | `FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION.{pdf,png}` |
| **Figure S1** — Gaussian approximation gap vs. Jensen modulus bias | `FIG_S1_V32_GAUSSIAN_APPROXIMATION.{pdf,png}` |
| **Figure S2** — Cross-subject spectral transplantation | `FIG_S1_V18_TRANSPLANTATION.{pdf,png}` |
| **Figure S3** — Duration grid & external risk decomposition | `FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.{pdf,png}` |
| **Figure S4** — Dual mechanism & phase-randomization factorial | `FIG4_V24_DUAL_MECHANISM.{pdf,png}` |
| **Figure S5** — Lag-resolved CDF lifetime vs. integrated AUC | `FIG_S4_V22_LIFETIME_VS_AUC.{pdf,png}` |

---

## Release & Archive

Release **v1.0.6** packages the aggregate-only reproducibility archive (`SPECTRAL_ORIGIN_CODE_PACKAGE_v32.zip`) accompanying the *NeuroImage* submission, including 93 aggregate CSV tables, 67 portable Python scripts (`06_code/` and `code/`), the standalone Dortmund preprocessing script (`06_code/preprocess_dortmund_ds005385.py`), and all 10 publication figures. A permanent archival DOI (Zenodo) will be linked upon publication.

---

## Citation

If you use this code or aggregate results, please cite:

```bibtex
@article{kim2027epoch_resolved_fourier,
  author  = {Kim, Min Seob},
  title   = {Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG},
  year    = {2027},
  note    = {Submitted to NeuroImage. Code: https://github.com/minseobkim-md/eeg-phase-persistence-spectral-origin}
}
```

---

## License

This code is released under the [MIT License](LICENSE). Copyright (c) 2026–2027 Min Seob Kim.
