# -*- coding: utf-8 -*-
"""v82 Gold Master NeuroImage Submission Builder & 9-Point Auditor for v31 Package.

Builds:
  - 08_manuscript/SUPPLEMENTARY_v31.md (strict S1->S2->S3->S4 figure order, zero revision
    memos, updated Table S1d bias phrasing, regenerated S2/S3 figures with Sec. S4 / Sec. S1,
    uniform Main Equation (5) parentheses, standalone Supplementary Reference)
  - 08_manuscript/MANUSCRIPT_v31.docx & .pdf (& .html)
  - 08_manuscript/SUPPLEMENTARY_v31.docx & .pdf (& .html)
  - 08_manuscript/COVER_LETTER_NEUROIMAGE_v31.docx & .pdf (& .html)
  - 08_manuscript/HIGHLIGHTS_NEUROIMAGE_v31.docx & .pdf (& .html)
  - 08_manuscript/SPECTRAL_ORIGIN_CODE_PACKAGE_v31.zip (clean submission-locked archive)

Audits (strict assertions):
  1. Abstract word count <= 250 words, zero 'et al.' in References, zero unverified EMG claims.
  2. Highlights: 3-5 bullets, each <= 85 characters including spaces (Elsevier rule).
  3. Zero orphan Supplementary Tables (32) and zero orphan Supplementary Figures (4).
  4. Manuscript-vs-Code-Archive numerical cross-check against canonical 04_results/*.csv files.
  5. Native Word OMML XML integrity, zero leaked LaTeX/markdown, zero broken ORCID hrefs,
     and zero trailing-space subscripts/superscripts in both HTML and DOCX.
  6. 100% of .csv filenames cited in MANUSCRIPT_v31.md and SUPPLEMENTARY_v31.md exist inside
     SPECTRAL_ORIGIN_CODE_PACKAGE_v31.zip.
  7. Strict monotonic Supplementary Figure ordering (['S1','S2','S3','S4']) & zero editorial
     revision memos ("moved from Main Text", "streamline narrative").
  8. OMML operand & prime integrity: every <m:nary> has non-empty <m:e> operand text, and no
     <m:sSub> has "'" or "′" as its base <m:e> text.
  9. Reproducibility ZIP AST local-import closure: zero missing helper modules from ../code
     or 06_code.
"""
import ast
import glob
import html as html_mod
import os
import re
import sys
import zipfile
import pandas as pd
from lxml import etree
from docx import Document

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
sys.path.insert(0, os.path.join(V13_ROOT, "06_code"))

import v41_build_manuscript_v14 as b
import v66_build_manuscript_v22 as v66

V31_EXTRA = [
    (r"\\log(?=\s*[\}_])", "log"),
    (r"\\ln(?=\s*[\}_])", "ln"),
    (r"\\arg(?=\s*[\}_])", "arg"),
    (r"\\\|", "‖"),
    (r"\\widehat\{\\text\{([^}]+)\}\}", r"\1̂"),
    (r"\\bar\{\\theta\}", "θ̄"),
    (r"\\hat\{\\theta\}", "θ̂"),
    (r"\\hat\{\\rho\}", "ρ̂"),
    (r"\\widetilde\{([A-Za-z])\}", r"\1̃"),
    (r"\\tilde\{([A-Za-z])\}", r"\1̃"),
    (r"\\bar\{([A-Za-z])\}", r"\1̄"),
    (r"\\hat\{([A-Za-z])\}", r"\1̂"),
    (r"\\overline\{([^\}]*)\}", r"\1̄"),
    (r"\\mathcal\{N\}", "N"),
    (r"\\mathrm\{AUC\}", "AUC"),
    (r"\\mathrm\{const\}", "const"),
    (r"\\text\{Raw\}", "Raw"),
    (r"\\text\{PeakExcl1f\}", "PeakExcl1f"),
    (r"\\psi", "ψ"),
    (r"\\prime", "′"),
]
b.LATEX_SYMBOLS = V31_EXTRA + b.LATEX_SYMBOLS
b.EQ_DIR = os.path.join(b.MAN_DIR, "_eq_renders_v32")
os.makedirs(b.EQ_DIR, exist_ok=True)
# Switch display equations to STIX matching STIXGeneral so tall \right) delimiters never hit cmex10 '!' fallback
b.plt.rcParams["mathtext.fontset"] = "stix"
for _old_eq_png in glob.glob(os.path.join(b.EQ_DIR, "*.png")):
    os.remove(_old_eq_png)
# Use Cambria Math stack for inline math so Greek combining circumflexes center properly
_old_math_css = ".math {\n  font-family: Georgia, 'Times New Roman', serif;"
_new_math_css = ".math {\n  font-family: 'Cambria Math', 'Times New Roman', Georgia, serif;"
assert _old_math_css in b.CSS_TEMPLATE, "Expected .math CSS rule not found in v41.CSS_TEMPLATE"
b.CSS_TEMPLATE = b.CSS_TEMPLATE.replace(_old_math_css, _new_math_css, 1)

_orig_latex_inline_to_tokens = b.latex_inline_to_tokens


def _v31_latex_inline_to_tokens(expr):
    toks = _orig_latex_inline_to_tokens(expr)
    return [(t.strip() if st in ("sub", "sup") else t, st) for t, st in toks]


b.latex_inline_to_tokens = _v31_latex_inline_to_tokens


def _linkify_url_clean(m):
    url = m.group(1)
    trail = ""
    while url:
        last = url[-1]
        if last in ".,;":
            trail = last + trail
            url = url[:-1]
        elif last == ")" and url.count(")") > url.count("("):
            trail = last + trail
            url = url[:-1]
        elif last == "]" and url.count("]") > url.count("["):
            trail = last + trail
            url = url[:-1]
        else:
            break
    return f'<a href="{url}">{url}</a>{trail}'


def _v31_inline_md_to_html(text):
    math_store = []

    def _stash_math(m):
        toks = b.latex_inline_to_tokens(m.group(1))
        h = []
        for t, st in toks:
            esc = html_mod.escape(t)
            if st == "sub":
                h.append(f"<sub>{esc}</sub>")
            elif st == "sup":
                h.append(f"<sup>{esc}</sup>")
            else:
                h.append(esc)
        idx = len(math_store)
        math_store.append(f'<span class="math">{"".join(h)}</span>')
        return f"@@MATH{idx}@@"

    s = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", _stash_math, text)
    s = html_mod.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    s = s.replace(r"\*", "*")
    s = re.sub(r"(https?://[^\s<]+)", _linkify_url_clean, s)
    for idx, m_html in enumerate(math_store):
        s = s.replace(f"@@MATH{idx}@@", m_html)
    return s


b.inline_md_to_html = _v31_inline_md_to_html

v66.OMML_SYMBOLS["|"] = "‖"
v66.OMML_SYMBOLS["prime"] = "′"
_orig_parse_base = v66._OmmlParser.parse_base_only
_orig_parse_atom = v66._OmmlParser.parse_atom

_NARY_STOP_CHARS = set("+-=,.;)]")
_NARY_STOP_CMDS = {"right", "approx", "equiv", "leq", "le", "geq", "ge", "neq", "ne", "quad", "qquad"}


def _parse_nary_operand(parser):
    nodes = []
    pdepth = 0
    while parser.pos < len(parser.toks):
        t = parser.peek()
        if t is None or t[0] == "}":
            break
        if t == ("CMD", "right") and pdepth == 0:
            break
        if pdepth == 0:
            if t[0] == "CHAR" and t[1] in _NARY_STOP_CHARS:
                break
            if t[0] == "CMD" and t[1] in _NARY_STOP_CMDS:
                break
        if t[0] == "CHAR" and t[1] in "([":
            pdepth += 1
        elif t[0] == "CHAR" and t[1] in ")]" and pdepth > 0:
            pdepth -= 1
        atom = parser.parse_atom()
        if atom is not None:
            nodes.extend(atom if isinstance(atom, list) else [atom])
    return nodes


def _v31_parse_atom(self):
    t = self.peek()
    if t is not None and t[0] == "CMD" and t[1] in ("sum", "int", "prod"):
        cmd = self.next()[1]
        sym = {"sum": "∑", "int": "∫", "prod": "∏"}[cmd]
        sub_nodes = None
        sup_nodes = None
        while self.peek() is not None and self.peek()[0] in ("_", "^"):
            k = self.next()[0]
            g = self.parse_group()
            if k == "_":
                sub_nodes = g
            else:
                sup_nodes = g
        nary = etree.Element(v66.M + "nary")
        naryPr = etree.SubElement(nary, v66.M + "naryPr")
        etree.SubElement(naryPr, v66.M + "chr").set(v66.M + "val", sym)
        etree.SubElement(naryPr, v66.M + "limLoc").set(v66.M + "val", "subSup" if cmd == "int" else "undOvr")
        if sub_nodes is None:
            etree.SubElement(naryPr, v66.M + "subHide").set(v66.M + "val", "1")
        if sup_nodes is None:
            etree.SubElement(naryPr, v66.M + "supHide").set(v66.M + "val", "1")
        nary.append(v66._wrap_container("sub", sub_nodes or []))
        nary.append(v66._wrap_container("sup", sup_nodes or []))
        op_nodes = _parse_nary_operand(self)
        nary.append(v66._wrap_container("e", op_nodes))
        return nary

    base = self.parse_base_only()
    if base is None:
        return None
    sub_nodes = None
    sup_nodes = None
    while self.peek() is not None and (
        self.peek()[0] in ("_", "^") or (self.peek()[0] == "CHAR" and self.peek()[1] == "'")
    ):
        tk = self.next()
        if tk[0] == "CHAR" and tk[1] == "'":
            prime_run = v66._m_run("′", roman=True)
            if sup_nodes is None:
                sup_nodes = [prime_run]
            else:
                sup_nodes.append(prime_run)
        else:
            g = self.parse_group()
            if tk[0] == "_":
                sub_nodes = g
            else:
                if sup_nodes is None:
                    sup_nodes = g
                else:
                    sup_nodes.extend(g)

    base_list = base if isinstance(base, list) else [base]
    if sub_nodes is not None and sup_nodes is not None:
        ss = etree.Element(v66.M + "sSubSup")
        ss.append(v66._wrap_container("e", base_list))
        ss.append(v66._wrap_container("sub", sub_nodes))
        ss.append(v66._wrap_container("sup", sup_nodes))
        return ss
    elif sub_nodes is not None:
        ss = etree.Element(v66.M + "sSub")
        ss.append(v66._wrap_container("e", base_list))
        ss.append(v66._wrap_container("sub", sub_nodes))
        return ss
    elif sup_nodes is not None:
        ss = etree.Element(v66.M + "sSup")
        ss.append(v66._wrap_container("e", base_list))
        ss.append(v66._wrap_container("sup", sup_nodes))
        return ss
    return base_list


def _v31_parse_base_only(self):
    t = self.peek()
    if t is not None and t[0] == "CMD" and t[1] == "overline":
        self.next()
        inner = self.parse_group()
        bar = etree.Element(v66.M + "bar")
        barPr = etree.SubElement(bar, v66.M + "barPr")
        etree.SubElement(barPr, v66.M + "pos").set(v66.M + "val", "top")
        bar.append(v66._wrap_container("e", inner))
        return bar
    if t is not None and t[0] == "CMD" and t[1] in ("widetilde", "tilde"):
        self.next()
        inner = self.parse_group()
        acc = etree.Element(v66.M + "acc")
        accPr = etree.SubElement(acc, v66.M + "accPr")
        etree.SubElement(accPr, v66.M + "chr").set(v66.M + "val", "\u0303")
        acc.append(v66._wrap_container("e", inner))
        return acc
    return _orig_parse_base(self)


v66._OmmlParser.parse_atom = _v31_parse_atom
v66._OmmlParser.parse_base_only = _v31_parse_base_only


def build_supplementary_v32():
    src = os.path.join(b.MAN_DIR, "SUPPLEMENTARY_v30.md")
    dst = os.path.join(b.MAN_DIR, "SUPPLEMENTARY_v32.md")
    with open(src, "r", encoding="utf-8") as f:
        txt = f.read().replace("\r\n", "\n")

    # 1. Sync title, update archive name uniformly to v32, link public GitHub repo, and add Roadmap
    old_sup_title = "**Epoch-Resolved Fourier Magnitudes Recover Reproducible Phase Persistence in Human Resting-State EEG**"
    new_sup_title = "**Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG**"
    assert old_sup_title in txt, "old_sup_title not found in SUPPLEMENTARY_v30.md"
    txt = txt.replace(old_sup_title, new_sup_title)

    txt = txt.replace("SPECTRAL_ORIGIN_CODE_PACKAGE_v30.zip", "SPECTRAL_ORIGIN_CODE_PACKAGE_v32.zip")
    old_author = "**Author:** Min Seob Kim, MD, PhD (ORCID: https://orcid.org/0000-0002-6192-5870; City Hall Station Saint Mary's Psychiatric Clinic, Seoul, Republic of Korea; minseobkim.md@gmail.com)"
    new_author = (
        "**Author:** Min Seob Kim, MD, PhD (ORCID: https://orcid.org/0000-0002-6192-5870; "
        "City Hall Station Saint Mary's Psychiatric Clinic, 74 Sejong-daero, Jung-gu, Seoul 04526, Republic of Korea; "
        "minseobkim.md@gmail.com)"
    )
    assert old_author in txt, "old_author not found in SUPPLEMENTARY_v30.md"
    txt = txt.replace(old_author, new_author)
    old_avail = "All tables report reproducible aggregate outcomes archived in the accompanying reproducibility code package (`SPECTRAL_ORIGIN_CODE_PACKAGE_v32.zip`)."
    new_avail = "All tables and supplementary figures report reproducible aggregate outcomes openly available in the public GitHub repository (https://github.com/minseobkim-md/eeg-phase-persistence-spectral-origin, release `v1.0.6`; sanitized aggregate-only archive `SPECTRAL_ORIGIN_CODE_PACKAGE_v32.zip`). Exact table-to-file mappings and script execution order are documented in `README.md`."
    assert old_avail in txt, "old_avail not found in SUPPLEMENTARY_v30.md"
    txt = txt.replace(old_avail, new_avail)

    roadmap_block = (
        "\n## Supplementary Roadmap\n\n"
        "| Section | Content Summary | Tables | Figures | Main Text Link |\n"
        "|---|---|---|---|---|\n"
        "| S1 | Theoretical proofs, full definitions, 4-s replication, unit tests, uncalibrated offset | S1a–S1d | S1 | §2.1, §2.3, §4.2–4.4 |\n"
        "| S2 | Spectral transplantation, phase randomization, finite-K decomposition | S2a–S2c | S2 | §2.1, §2.4, §4.5 |\n"
        "| S3 | Cohort flow, Shapley/common-denominator contrasts, duration grid, Ridge, amplitude path | S3a–S3i | — | §2.1–2.4, §4.1 |\n"
        "| S4 | One-sided bounds, bootstrap bias, exact identities, risk decomposition, residuals | S4a–S4h | S3 | §2.2–2.5, §3.1–3.2 |\n"
        "| S5 | 2×2 phase-randomization factorials, nulls, stress tests, lifetimes, random splits | S5a–S5e | S4 | §2.4–2.5, §3.2, §4.5 |\n"
        "| S6 | Whole-scalp 624-cell jackknife/circular results, map recovery, lag-resolved lifetimes | S6a–S6c | S5 | §2.5, §3.2, §4.3–4.4 |\n\n"
        "---\n\n"
    )
    sec1_marker = "## Section S1."
    assert sec1_marker in txt, "sec1_marker not found in SUPPLEMENTARY_v30.md"
    txt = txt.replace("---\n\n" + sec1_marker, "---\n" + roadmap_block + sec1_marker, 1)

    # Fix Table S1c col 8 r(A_E, E[|C|]) typos (0.9854 -> 0.9926, 0.9977 -> 0.9985) and cite anonymized CSV
    old_s1c_rows = (
        "| 4 s | 0.5453 | 0.5647 | 0.6014 | −0.0193 | +0.0367 | 0.9926 | 0.9854 |\n"
        "| 48 s | 0.5063 | 0.5241 | 0.5278 | −0.0178 | +0.0037 | 0.9985 | 0.9977 |"
    )
    new_s1c_rows = (
        "| 4 s | 0.5453 | 0.5647 | 0.6014 | −0.0193 | +0.0367 | 0.9926 | 0.9926 |\n"
        "| 48 s | 0.5063 | 0.5241 | 0.5278 | −0.0178 | +0.0037 | 0.9985 | 0.9985 |"
    )
    assert old_s1c_rows in txt, "old_s1c_rows not found"
    txt = txt.replace(old_s1c_rows, new_s1c_rows)
    old_s1c_cap = "20 Dortmund; channel O1)."
    new_s1c_cap = "20 Dortmund; channel O1; de-identified aggregate table archived in `V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv`; 200 real-EEG constructive pairs for Main Figure 2C archived in `V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv`)."
    assert old_s1c_cap in txt, "old_s1c_cap not found"
    txt = txt.replace(old_s1c_cap, new_s1c_cap)

    # Add 692 MDD/Healthy/ADHD provenance row to Table S3a
    old_s3a_row = "| Preprocessed eyes-closed sessions | 620 (MDD/Healthy/ADHD subset) | 608 (`ses-1`, `acq-pre`) |"
    new_s3a_row = (
        "| MDD / Healthy / ADHD metadata unique IDs | 692 (of 1,303 metadata IDs) | 608 |\n"
        "| Preprocessed eyes-closed sessions | 620 (MDD/Healthy/ADHD archive) | 608 (`ses-1`, `acq-pre`) |"
    )
    assert old_s3a_row in txt, "old_s3a_row not found"
    txt = txt.replace(old_s3a_row, new_s3a_row)

    # Clarify Table S4b unit-of-analysis (subject-channel series vs participant averages) & Figure S3A legend
    old_s4b_rows = (
        "| TDBRAIN ($n=570$) | $5.82\\times 10^{-16}$ | $1.09\\times 10^{-15}$ | $7.78\\times 10^{-16}$ | $3.78\\times 10^{-10}$ | 0.9735 | 1.056 | 0.00635 |\n"
        "| Dortmund ($n=606$) | $5.82\\times 10^{-16}$ | $1.09\\times 10^{-15}$ | $7.78\\times 10^{-16}$ | $3.78\\times 10^{-10}$ | 0.9839 | 1.108 | 0.00850 |"
    )
    new_s4b_rows = (
        "| TDBRAIN (1,140 series: 2 ch × 570) | $5.82\\times 10^{-16}$ | $1.09\\times 10^{-15}$ | $7.78\\times 10^{-16}$ | $3.78\\times 10^{-10}$ | 0.9735 | 1.056 | 0.00635 |\n"
        "| Dortmund (1,212 series: 2 ch × 606) | $5.82\\times 10^{-16}$ | $1.09\\times 10^{-15}$ | $7.78\\times 10^{-16}$ | $3.78\\times 10^{-10}$ | 0.9839 | 1.108 | 0.00850 |"
    )
    assert old_s4b_rows in txt, "old_s4b_rows not found"
    txt = txt.replace(old_s4b_rows, new_s4b_rows)

    # 2. Tighten Table S1d bias phrasing
    old_bias = "At 48 s, $A_E$ exhibits a systematic negative mean offset (−0.0418 vs. observed $P_B$, combining the −0.0178 Gaussian circular-moment gap in Table S1c with finite-window edge effects)"
    new_bias = "At 48 s, $A_E$ exhibits a negative mean offset (−0.0418 vs. observed $P_B$), which is consistent with contributions from Gaussian approximation error (Table S1c) and finite-window effects"
    assert old_bias in txt, "old_bias not found in SUPPLEMENTARY_v30.md"
    txt = txt.replace(old_bias, new_bias)

    # 3. Remove editorial revision memo from mechanistic verification figure caption
    old_memo = "(48 s; moved from Main Text to streamline narrative flow)"
    new_memo = "(48 s)"
    assert old_memo in txt, "old_memo not found"
    txt = txt.replace(old_memo, new_memo)

    # 3b. v32 final precision fixes (Figure S3 near-zero phrasing, Table S3g/S6b captions)
    old_s3_vanish = "whereas stationary nulls (10 replicates) and constant realized-power controls vanish (Table S5b)."
    new_s3_vanish = r"whereas stationary nulls show negligible aggregation contrasts ($\Delta G = +0.04$ and $−0.07$ pp) and constant realized-power drift controls yield near-zero gains above $A_M$ ($−0.01\%$ for bandwidth drift, $−0.06\%$ for frequency drift; Table S5b)."
    assert old_s3_vanish in txt, "old_s3_vanish not found"
    txt = txt.replace(old_s3_vanish, new_s3_vanish)

    old_s3_zero = r"Under strictly constant realized power ($E_e \equiv 1$), peak-frequency drift yields zero mean-PSD gain (−0.06%)"
    new_s3_zero = r"Under strictly constant realized power ($E_e \equiv 1$, where $A_M - A_N = 0$ identically), peak-frequency drift yields near-zero mean-PSD gain (−0.06%)"
    assert old_s3_zero in txt, "old_s3_zero not found"
    txt = txt.replace(old_s3_zero, new_s3_zero)

    old_s3g_ref = r"so $G_{P\mid S}$ matches Main Table 2 identically"
    new_s3g_ref = r"so $G_{P\mid S}$ (adding $P_A$ onto $S \equiv A_{E,A}$ to predict held-out $P_B$) matches Main Tables 1–2 identically, while $G_{S\mid P}$ evaluates adding $A_{E,A}$ onto $P_A$ to predict held-out $A_{E,B}$"
    assert old_s3g_ref in txt, "old_s3g_ref not found"
    txt = txt.replace(old_s3g_ref, new_s3g_ref)

    old_s1_hull = r"and the closure of attainable pooled complex phase-moment vectors sharing the identical mean PSD $\bar{S}(f)$ equals the entire convex hull $\mathrm{conv}\{c_1, \dots, c_K\}$."
    new_s1_hull = r"and within this template-replication construction, the closure of attainable pooled complex phase-moment vectors sharing the identical mean PSD $\bar{S}(f)$ equals the entire convex hull $\mathrm{conv}\{c_1, \dots, c_K\}$."
    assert old_s1_hull in txt, "old_s1_hull not found"
    txt = txt.replace(old_s1_hull, new_s1_hull)

    old_s6b_null = r"mismatched-subject null $r = +0.011\text{ to }+0.020$"
    new_s6b_null = r"mismatched-subject null $r = +0.011\text{ to }+0.020$ across all 9 representations ($+0.015\text{–}+0.016$ for $A_E, A_N, A_M, P_A$)"
    assert old_s6b_null in txt, "old_s6b_null not found"
    txt = txt.replace(old_s6b_null, new_s6b_null)

    old_s5_reg1 = r"and $z_{i,e} \sim \mathcal{N}(0, 1)$: (2) "
    new_s5_reg1 = r"and $z_{i,e} \sim \mathcal{N}(0, 1)$: (1) $\mathrm{SNR}_{i,e} = \mathrm{SNR}_i$, $\gamma_{i,e} = \gamma_i$, $f_{i,e} = f_i$ (parametric stationary); (2) "
    assert old_s5_reg1 in txt, "old_s5_reg1 not found"
    txt = txt.replace(old_s5_reg1, new_s5_reg1)

    # 4. Swap Supplementary Figure S3 <-> Figure S4 cleanly for strict monotonic appearance order S1 -> S2 -> S3 -> S4
    txt = txt.replace("Figure S4", "@@FIG_TEMP_S3@@")
    txt = txt.replace("Figure S3", "Figure S4")
    txt = txt.replace("@@FIG_TEMP_S3@@", "Figure S3")

    # 5. Uniform Main Equation renumbering (7 -> 4 equations) & prime formatting
    txt = txt.replace("in Main Equation 5", "in Main Equation (3)")
    txt = txt.replace("from Main Equation (4)", "from Main Equation (2)")
    txt = txt.replace("x'_e(t)", "x_{e}^{\\prime}(t)")

    # 5b. Preserve 100% of streamlined Main Text equations inside Supplementary Section S1
    old_eq12 = "Main Equations (1)–(2) are the special case $K = 2$, $b_1 = b_2 = 1/2$, $n = 12$ comparing $(6, 6)$ against $(9, 3)$. $\\square$"
    new_eq12 = (
        "Main Equation (1) is the special case $K = 2$, $b_1 = b_2 = 1/2$, $n = 12$ comparing $(6, 6)$ against $(9, 3)$. "
        "For that pair, the pooled complex phase moments $C_A(k) = |\\frac{1}{2} c_a(k) + \\frac{1}{2} c_b(k)|$ and $C_B(k) = |\\frac{3}{4} c_a(k) + \\frac{1}{4} c_b(k)|$ satisfy\n\n"
        "$$C_B(k)^2 - C_A(k)^2 = \\frac{4\\bigl(|c_a(k)|^2 - |c_b(k)|^2\\bigr) + |c_a(k) - c_b(k)|^2}{16},$$\n\n"
        "guaranteeing $C_B(k) > C_A(k)$ whenever $|c_a(k)| \\geq |c_b(k)|$ and $c_a(k) \\neq c_b(k)$. $\\square$"
    )
    assert old_eq12 in txt, "old_eq12 not found"
    txt = txt.replace(old_eq12, new_eq12)

    s1a_anchor = "**Table S1a.** All-subject 4-s out-of-cohort external transfer replication"
    s1_defs = r"""**Complete Mathematical Definitions of Wavelets, Estimands, and Spectral Estimators (Main Sections 2.3 and 4.2–4.4).** For reproducibility, the complete mathematical definitions referenced in Main Sections 2.3 and 4.2–4.4 are consolidated here.

*Complex Morlet wavelet and valid-pair autocorrelation control.* Each 4-s epoch $x_e(t)$ is convolved via valid linear convolution with a unit-energy, zero-mean complex Morlet wavelet truncated at $\pm 5\sigma_t$ ($\sum_t |h(t)|^2 = 1$):

$$h(t) = c\,\bigl(e^{i 2\pi f_0 t} - e^{-\omega_0^2 / 2}\bigr) e^{-t^2 / (2\sigma_t^2)}, \qquad \sigma_t = \frac{\omega_0}{2\pi f_0}.$$

Over the identical valid filtered samples $z_e(t)$ ($t = 0, \dots, L_v - 1$), the matched valid-pair filtered complex autocorrelation control satisfies $|\hat{\rho}_{\text{valid},e}(k)| \leq 1$ by Cauchy–Schwarz and retains temporal waveform arrangement:

$$\hat{\rho}_{\text{valid},e}(k) = \frac{\sum_{t=0}^{L_v - 1 - k} z_e(t+k) z_e^*(t)}{\sqrt{\left(\sum_{t=0}^{L_v - 1 - k} |z_e(t)|^2\right)\left(\sum_{t=0}^{L_v - 1 - k} |z_e(t+k)|^2\right)}}.$$

Stress-test phase estimands evaluate incoherent epoch-averaged persistence $\bar{C}_1(k) = \frac{1}{n}\sum_{e=1}^n |a_e(k)|/(L_v - k)$ and the second circular harmonic $C_2(k) = |\sum_{e=1}^n \sum_{t=0}^{L_v - 1 - k} [u_e(t+k) u_e^*(t)]^2 / [n(L_v - k)]|$.

*Gaussian circular-moment mapping and spectral estimators.* With one-sided filtered epoch periodogram $W_e(m) = |X_e(m)|^2 |H(m)|^2$ ($m = 0, \dots, T/2$), zero-padded inverse FFT yields $E_e = \mathrm{Re}(\mathrm{ac}_e[0])$ and $\rho_e(k) = \mathrm{ac}_e(k)/E_e$, satisfying $\rho_q(k) = \sum_{m=0}^{T/2} q(m) e^{i 2\pi m k / T}$ for $q_e = W_e / \|W_e\|_1$. The proper complex Gaussian $m$-th circular-moment mapping is $\Phi_m(z) = F_m(|z|) z^m / |z|^m$, with $F_m(r) = \frac{\Gamma(m/2 + 1)^2}{m!} r^m \,{}_2F_1(\frac{m}{2}, \frac{m}{2}; m + 1; r^2)$; specifically, $F_1(r) = \frac{\pi}{4} r\,{}_2F_1(\frac{1}{2}, \frac{1}{2}; 2; r^2)$ for $C_1$ and $F_2(r) = \frac{1}{2} r^2 \,{}_2F_1(1, 1; 3; r^2)$ for $C_2$. Written as a functional of the maximal invariant $\mu_i = \frac{1}{n}\sum_{e=1}^n \delta_{q_{i,e}}$, the epoch-wise coherent estimator is:

$$A_{E,i,m}(k) = \left| \int \Phi_m\bigl(\rho_q(k)\bigr)\,d\mu_i(q) \right| = \left| \frac{1}{n}\sum_{e=1}^n \Phi_m\bigl(\rho_{q_{i,e}}(k)\bigr) \right|.$$

Writing $w_e = E_e / \sum_{j=1}^n E_j$, the six deterministic estimators averaged over the 46 prespecified lags ($0.5\text{–}5.0$ cycles) are $A_M(k) = |\Phi_1(\sum_e w_e \rho_e(k))|$, $A_W(k) = |\sum_e w_e \Phi_1(\rho_e(k))|$, $A_{\log}(k)$ computed from the geometric-mean spectrum $\exp(\frac{1}{n}\sum_e \log \max(W_e, 10^{-30}))$, $A_N(k) = |\Phi_1(\frac{1}{n}\sum_e \rho_e(k))|$, $A_E(k) = |\frac{1}{n}\sum_e \Phi_1(\rho_e(k))|$, and $A_{\text{mag}}(k) = \frac{1}{n}\sum_e F_1(|\rho_e(k)|)$. In the constructive non-identifiability pairs (Main Section 4.3), epoch spectral sharpness equals $\frac{1}{46}\sum_d F_1(|\rho_e(k(d))|)$. For $S_{19}$, each split-A epoch $e$ and realization $r = 1, \dots, 19$ rotates $X_e(m)$ ($m = 1, \dots, T/2 - 1$) by $e^{i\theta_{r,e}(m)}$ with independent $\theta_{r,e}(m) \sim \mathrm{Uniform}(0, 2\pi)$ shared across O1 and O2 (DC and Nyquist fixed), inverts via `irfft`, evaluates valid-convolution $P_n^{(r)}$ via Main Equation (4), and averages $S_{19} = \frac{1}{19}\sum_{r=1}^{19} P_n^{(r)}$.

*Directional out-of-cohort calibration contrasts.* Two-channel occipital MSE is $\ell_i = \frac{1}{2}\sum_{\text{ch}\in\{\text{O1},\text{O2}\}}(Y_{i,\text{ch}} - \hat{Y}_{i,\text{ch}})^2$. Relative to the training-cohort mean $\bar{Y}_{\text{tr},\text{ch}}$, out-of-cohort predictive reliability is $Q^2 = 1 - \sum_{i,\text{ch}}(Y_{i,\text{ch}} - \hat{Y}_{i,\text{ch}})^2 / \sum_{i,\text{ch}}(Y_{i,\text{ch}} - \bar{Y}_{\text{tr},\text{ch}})^2$. For transfer direction $d$, relative MSE reduction is $G^{(d)}_{m_1\to m_2} = 1 - R^{(d)}_{m_2}/R^{(d)}_{m_1}$, the common-denominator risk contrast is $D^{(d)}_{M\to E} = [(R^{(d)}_M - R^{(d)}_{MP}) - (R^{(d)}_E - R^{(d)}_{EP})]/R^{(d)}_P$, direct paired replacement contrast is $D^{(d)}_{\text{replace}}(X) = 100(R^{(d)}_{M+X}/R^{(d)}_{M+P} - 1)$ ($X \in \{E, N\}$), and predictive redundancy on $A_M$ is $1 - (R_{ME} - R_{MEP})/(R_M - R_{MP})$.

"""
    assert s1a_anchor in txt, "s1a_anchor not found"
    txt = txt.replace(s1a_anchor, s1_defs + s1a_anchor)

    # 6. v32 editorial & completeness fixes
    txt = txt.replace("(Section 2.3–2.4)", "(Main Section 2.3–2.4)")
    txt = txt.replace("(Section 3.1 & Table S4h)", "(Main Section 3.1 & Table S4h)")

    old_s2a = "5 balanced non-self pairings per participant; two-way recipient-by-donor cluster bootstrap 5,000 draws)."
    new_s2a = "5 random permutations per participant per channel, omitting random fixed points where donor equals recipient, yielding 2,867–2,868 TDBRAIN pairs vs. 2,875 and 3,030–3,038 Dortmund pairs vs. 3,040; two-way recipient-by-donor cluster bootstrap 5,000 draws)."
    assert old_s2a in txt, "old_s2a not found"
    txt = txt.replace(old_s2a, new_s2a)

    old_s3a = "the automated preprocessing cohort (`preprocessed_v1fix/restEC`) covered the three primary diagnostic indications"
    new_s3a = "an investigator-assembled automated preprocessing archive created prior to this study covered the three primary diagnostic indications"
    assert old_s3a in txt, "old_s3a not found"
    txt = txt.replace(old_s3a, new_s3a)

    txt = txt.replace("(`seed = 42`)", "(seed = 42)")
    txt = txt.replace("(`V78_WHOLE_SCALP_FWER_AND_AN_AE.csv`)", "(V78_WHOLE_SCALP_FWER_AND_AN_AE.csv)")
    txt = txt.replace("(`V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv`)", "(V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv)")
    txt = txt.replace(", `seed = 42`;", ", seed = 42;")
    txt = txt.replace("(`seed = 42`;", "(seed = 42;")

    txt = txt.replace("−0.00", "0.00").replace("+0.00", "0.00")

    # Table S1d "+17.31% pooled" disambiguation + same-segment surrogate offset & Table S1c separation
    old_s1d_tail = "(+10.89% at 48 s; +17.31% pooled)."
    new_s1d_tail = (
        "(+10.89% at 48 s; +17.31% averaged across 4–48 s). "
        "Note that the Table S1c discrepancy $A_E - |\\mathbb{E}_\\theta[\\hat{C}]| = -0.0178$ at 48 s places the modulus outside the expectation and therefore reflects circular-FFT versus valid-convolution boundary differences and finite-epoch Gaussian approximation error rather than Jensen's inequality; "
        "separately, Jensen's finite-sample modulus bias $\\mathbb{E}_\\theta[|\\hat{C}|] - |\\mathbb{E}_\\theta[\\hat{C}]|$ equals $+0.0367$ at 4 s and $+0.0037$ at 48 s (Table S1c). "
        "Comparing $S_{19}$ against same-segment phase $P_A$ (from the local participant-level 48-s output of `v36_shapley_2x2_and_invariance.py`, excluded from the public archive under dataset DUA) removes cross-split mean drift ($P_A - P_B = -0.0064$ cohort mean; TDBRAIN $-0.0015$, Dortmund $-0.0112$) and narrows the surrogate gap from $-0.0218$ ($S_{19,A} - P_B$) to $-0.0155$ ($S_{19,A} - P_A$; TDBRAIN $-0.0199$, Dortmund $-0.0110$)."
    )
    txt = txt.replace(old_s1d_tail, new_s1d_tail)
    old_s1_cap = "showing spectral dominance and distance reduction toward the spectrum donor A with 95% two-way recipient-by-donor cluster bootstrap CIs (5,000 draws)."
    new_s1_cap = "showing spectral dominance (blue bars; equal dominance probability = 50% dashed line applies to blue bars only) and distance reduction ($1 - \\bar{d}_{\\text{spectral}}/\\bar{d}_{\\text{phase}}$, green bars; parity = 0%) toward the spectrum donor A with 95% two-way recipient-by-donor cluster bootstrap CIs (5,000 draws)."
    assert old_s1_cap in txt, "old_s1_cap not found"
    txt = txt.replace(old_s1_cap, new_s1_cap)
    old_s6_sig = "significance is reserved wherever the two intervals disagree"
    new_s6_sig = "we refrain from drawing conclusions about statistical significance whenever the two intervals disagree"
    assert old_s6_sig in txt, "old_s6_sig not found"
    txt = txt.replace(old_s6_sig, new_s6_sig)

    # Table S1c +0.0037 sign consistency & Table S3d bootstrap draw note
    old_s1c = "| 48 s | 0.5063 | 0.5241 | 0.5278 | −0.0178 | +0.0037 |"
    if old_s1c not in txt:
        txt = txt.replace("| 48 s | 0.5063 | 0.5241 | 0.5278 | −0.0178 | 0.0037 |", old_s1c)
    old_s3d = "nested 136-feature Ridge replacement evaluated with 200 paired bootstrap draws)."
    new_s3d = "nested 136-feature Ridge replacement evaluated with 200 paired bootstrap draws; the reference $A_E$ row reports the unified 5,000-draw bootstrap CIs from Main Table 2)."
    assert old_s3d in txt, "old_s3d not found"
    txt = txt.replace(old_s3d, new_s3d)

    old_s3d_end = r"selected via 5-fold CV inside the training cohort."
    new_s3d_end = (
        r"selected via 5-fold CV inside the training cohort. "
        r"The nested Ridge replacement sensitivity analysis used 4–20 Hz spectral centroid and bandwidth, "
        r"a 7.5–13 Hz peak-frequency search, and repeated penalty selection within each of 200 bootstrap resamples (`V42_EXP_A_RECOVERY.csv`)."
    )
    assert old_s3d_end in txt, "old_s3d_end not found"
    txt = txt.replace(old_s3d_end, new_s3d_end)

    old_s3d_sub = r"| **Nested magnitude-only replacement on 136-feature Ridge** | | | | |"
    new_s3d_sub = r"| **Nested magnitude-only replacement sensitivity analysis on 136-feature Ridge** | | | | |"
    assert old_s3d_sub in txt, "old_s3d_sub not found"
    txt = txt.replace(old_s3d_sub, new_s3d_sub)

    old_s3d_row = r"| Ridge $\to$ Ridge + $A_E$ (magnitude-only gain) | 137 features + intercept | **+6.67** [−1.82, 11.24] | Residual (Ridge+$A_E \to +P$): +0.62 [−2.21, 3.55] | — |"
    new_s3d_row = r"| Ridge $\to$ Ridge + $A_E$ (magnitude-only gain) | 137 features + intercept | **+6.67** [−0.72, 11.00] | Residual (Ridge+$A_E \to +P$): +0.62 [−2.34, 3.91] | — |"
    assert old_s3d_row in txt, "old_s3d_row not found"
    txt = txt.replace(old_s3d_row, new_s3d_row)

    # 6b. Review 2 minor clarity fixes: Table S2b uncalibrated labeling & Table S4a Part 1/Part 2
    old_s2b_cap = "**Table S2b.** Common-rotation Fourier phase randomization on cleaned 4-s epochs ($K=19$ surrogates per split-A epoch)."
    new_s2b_cap = "**Table S2b.** Uncalibrated common-rotation Fourier phase randomization on cleaned 4-s epochs ($K=19$ surrogates per split-A epoch; zero linear calibration, compare with calibrated 4-s external transfer in Table S1a)."
    assert old_s2b_cap in txt, "old_s2b_cap not found"
    txt = txt.replace(old_s2b_cap, new_s2b_cap)

    old_s2b_hdr = r"| Split-A Real $\to$ B MSE | Split-A Surrogate Mean $\to$ B MSE | MSE Reduction (%) |"
    new_s2b_hdr = r"| Uncalibrated Split-A Real $\to$ B MSE | Uncalibrated Split-A Surrogate Mean $\to$ B MSE | Uncalibrated MSE Reduction (%) |"
    assert old_s2b_hdr in txt, "old_s2b_hdr not found"
    txt = txt.replace(old_s2b_hdr, new_s2b_hdr)

    old_s4a_cap = r"with 0/5,000 crossings reported as $< 0.0002$)."
    new_s4a_cap = r"with 0/5,000 crossings reported as $< 0.0002$; Part 1: one-sided upper bounds and exceedance tail probabilities; Part 2 below reports bootstrap bias and recentered bounds)."
    assert old_s4a_cap in txt, "old_s4a_cap not found"
    txt = txt.replace(old_s4a_cap, new_s4a_cap)

    # 6c. Final pre-submission SI precision fixes (S3b, S4b, S4d, S4h, Fig S2A/B)
    old_s3b_note = "*Note:* 95% CIs for $D_{M\\to E}$:"
    new_s3b_note = "*Note:* Shapley components satisfy $D_{\\text{weight}} + D_{\\text{nonlinear}} = \\Delta_{\\text{tot}} = G_M - G_E$ (distinct from the common-denominator contrast $D_{M\\to E}$); 95% CIs for $D_{M\\to E}$:"
    assert old_s3b_note in txt, "old_s3b_note not found"
    txt = txt.replace(old_s3b_note, new_s3b_note)

    old_s4b_cap = "(plotted in Supplementary Figure S3A)."
    new_s4b_cap = "(plotted in Supplementary Figure S3A across 1,140 TDBRAIN and 1,212 Dortmund subject-channel series; participant-averaged $r = 0.9786$ [95.1% positive, $A_M > A_N$ in 96.8%] and $r = 0.9873$ [94.2% positive, $A_M > A_N$ in 96.0%]; the first four columns report pooled maximum numerical errors across all $N = 1{,}176$ participants, whereas Taylor regression columns are evaluated per cohort)."
    assert old_s4b_cap in txt, "old_s4b_cap not found"
    txt = txt.replace(old_s4b_cap, new_s4b_cap)

    old_s5b_note = "| 4b. Peak-freq drift: **Constant realized power ($E_{i,e}^{\\text{real}} \\equiv 1$)** | +10.23 | **−0.06** | **−0.06** | −0.12 | **+5.86** | +0.06 | **$3.33\\times 10^{-16}$** |"
    new_s5b_note = (
        old_s5b_note + "\n\n"
        "*Note on Regime 2 cross-script comparison:* Figure S3B displays Regimes 1–2 from `V31_PARAMETRIC_REGIMES.csv` (bidirectional train/test transfer mean: power–bandwidth coupled bursting $G_M = +4.80\\%$, $\\Delta G = +5.31$ pp). The companion audit script `v48_v17_audit_fixes.py` (`V48_CONSTANT_POWER_AUDIT.csv`, source of Regimes 3–4 above) evaluates unidirectional train-to-test transfer on the same seeded generative equations (`seed = 20263199`), yielding a smaller positive Regime 2 estimate ($G_M = +1.90\\%$, $\\Delta G = +2.81$ pp) in the same qualitative direction."
    )
    assert old_s5b_note in txt, "old_s5b_note not found"
    txt = txt.replace(old_s5b_note, new_s5b_note)

    old_s4d_cap = "conditional expectation fit strictly on training cohort) at 48 s."
    new_s4d_cap = r"conditional expectation fit strictly on training cohort) at 48 s (here $D_{\text{raw}} \equiv D_i = A_{M,i} - A_{N,i}$ and $\Delta L_i = \ell_{M,i} - \ell_{MP,i}$ denotes participant-level test MSE reduction from adding $P$ to $A_M$)."
    assert old_s4d_cap in txt, "old_s4d_cap not found"
    txt = txt.replace(old_s4d_cap, new_s4d_cap)

    old_s4h_eq_end = r"T_3 = \hat{\beta}_P^2\,\widehat{\mathbb{E}}_{\text{te}}\!\left[(P_{\text{tr}}^\perp)^2\right].$$"
    new_s4h_eq_end = (
        old_s4h_eq_end
        + "\n\nFor reporting in Table S4h and Figure S2B, each contribution is normalized by the baseline risk and expressed as a percentage, "
        + r"$T_j^{(\%)} = 100\,T_j / R_M$ ($j \in \{1, 2, 3\}$), so that $G_M(\%) = 100(R_M - R_{MP})/R_M = T_1^{(\%)} + T_2^{(\%)} - T_3^{(\%)}$."
    )
    assert old_s4h_eq_end in txt, "old_s4h_eq_end not found"
    txt = txt.replace(old_s4h_eq_end, new_s4h_eq_end)

    old_s4h_note = r"while the joint quadratic penalty $T_3 > 0$ across all of $P_{\text{tr}}^\perp$ subtracts $\approx G_M$. Moreover, $T_2 > 0$ reflects alignment"
    new_s4h_note = r"while the joint quadratic penalty $T_3^{(\%)} > 0$ across all of $P_{\text{tr}}^\perp$ subtracts $\approx G_M$. Moreover, $T_2^{(\%)} > 0$ reflects alignment"
    assert old_s4h_note in txt, "old_s4h_note not found"
    txt = txt.replace(old_s4h_note, new_s4h_note)

    old_figs2_cap = (
        r"**Figure S2.** Temporal emergence and exact external prediction risk decomposition. "
        r"**A**, Complete $5 \times 5$ chronological duration grid ($T_A \times T_B$) showing $\Delta G = G_M - G_E$ (pp) across all 25 predictor–target duration pairs (Table S3c). "
        r"**B**, Exact external out-of-cohort prediction risk decomposition of $G_M = T_1 + T_2 - T_3$ at 48 s (Table S4h; unified 5,000-draw paired bootstrap 95% CIs, verified to $1.95 \times 10^{-18}$; the subtracted penalty $T_3 > 0$ is plotted downward as $-T_3$)."
    )
    new_figs2_cap = (
        r"**Figure S2.** Temporal emergence and exact external prediction risk decomposition. "
        r"**A**, Complete $5 \times 5$ chronological duration grid ($T_A \times T_B$) showing $\Delta G = G_M - G_E$ (pp) across all 25 predictor–target duration pairs (Table S3c; bold cells mark the single-epoch $T_A = 4$-s baseline row, the primary $T_A = 48$-s predictor row, and the matched-duration diagonal $T_A = T_B$). "
        r"**B**, Exact external out-of-cohort prediction risk decomposition of $G_M(\%) = T_1^{(\%)} + T_2^{(\%)} - T_3^{(\%)}$ at 48 s (Table S4h; unified 5,000-draw paired bootstrap 95% CIs, verified to $1.95 \times 10^{-18}$; the subtracted penalty $T_3^{(\%)} > 0$ is plotted downward as $-T_3^{(\%)}$)."
    )
    assert old_figs2_cap in txt, "old_figs2_cap not found"
    txt = txt.replace(old_figs2_cap, new_figs2_cap)

    old_s4h_cap = (
        r"**Table S4h.** Exact external out-of-cohort prediction risk decomposition of $G_M = (R_M - R_{MP})/R_M = T_1 + T_2 - T_3$ "
        r"(% of $R_M$, ref = $A_N$; unified 5,000-draw paired both-cohort bootstrap, `seed = 42`, algebraic identity verified to $1.95\times 10^{-18}$). "
        r"All $T_3$ values are reported as positive penalties matching $G_M = T_1 + T_2 - T_3$ identically (e.g., $9.74 + 8.26 - 8.76 = 9.24\%$). "
        r"Decomposition relative to $A_E$ gives virtually identical values at 48 s (bidirectional mean $T_1 = +9.62\%$, $T_2 = +8.38\%$, $T_3 = 8.76\%$)."
    )
    new_s4h_cap = (
        r"**Table S4h.** Exact external out-of-cohort prediction risk decomposition of $G_M(\%) = 100(R_M - R_{MP})/R_M = T_1^{(\%)} + T_2^{(\%)} - T_3^{(\%)}$ "
        r"(normalized by $R_M$, ref = $A_N$; unified 5,000-draw paired both-cohort bootstrap, seed = 42, algebraic identity verified to $1.95\times 10^{-18}$). "
        r"All $T_3^{(\%)}$ values are reported as positive penalties matching $G_M(\%) = T_1^{(\%)} + T_2^{(\%)} - T_3^{(\%)}$ identically (e.g., $9.74 + 8.26 - 8.76 = 9.24\%$). "
        r"Decomposition relative to $A_E$ gives virtually identical values at 48 s (bidirectional mean $T_1^{(\%)} = +9.62\%$, $T_2^{(\%)} = +8.38\%$, $T_3^{(\%)} = 8.76\%$)."
    )
    assert old_s4h_cap in txt, "old_s4h_cap not found"
    txt = txt.replace(old_s4h_cap, new_s4h_cap)

    old_s4h_hdr = r"| Term 1: Aggregation Alignment $T_1$ (%) [95% CI] | Term 2: Post-Norm. Alignment $T_2$ (%) [95% CI] | Term 3: Variance Penalty $T_3$ (%) [95% CI] |"
    new_s4h_hdr = r"| Term 1: Aggregation Alignment $T_1^{(\%)}$ (%) [95% CI] | Term 2: Post-Norm. Alignment $T_2^{(\%)}$ (%) [95% CI] | Term 3: Variance Penalty $T_3^{(\%)}$ (%) [95% CI] |"
    assert old_s4h_hdr in txt, "old_s4h_hdr not found"
    txt = txt.replace(old_s4h_hdr, new_s4h_hdr)

    # 6d. Replace Table S5d verbatim with unified 0.5-kmax (B=2,000, seed=20264800) V48_MYROV09_MULTIRANGE.csv
    df_v48m = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V48_MYROV09_MULTIRANGE.csv"))
    s5d_start = txt.find("**Table S5d.**")
    s5d_end = txt.find("\n\n**Table S5e.**")
    assert s5d_start != -1 and s5d_end != -1, "Table S5d block boundaries not found"
    s5d_labels = {
        "Myrov09_Plateau": r"Myrov 0.9-CDF plateau ($L_{\text{Myrov},0.9}$)",
        "FullSum09_CDF": r"Full-sum 0.9-CDF ($L_{\text{CDF},0.9}$)",
        "FloorSub_Med05": r"Floor-subtracted median ($L_{\text{med},0.5}$)",
        "FullSum_Med05": r"Full-sum median ($L_{\text{full-med},0.5}$)",
        "Curve_AUC": "Curve AUC",
    }
    min_pairs_map = {8: "1,002", 12: "802", 16: "602"}
    def _fmt_ci(pt, lo, hi, dec=2):
        def _s(v):
            r = round(float(v), dec)
            if abs(r) < 1e-12:
                return f"{0.0:.{dec}f}"
            return (f"+{r:.{dec}f}" if r > 0 else f"−{abs(r):.{dec}f}")
        return f"{_s(pt)} [{_s(lo)}, {_s(hi)}]"
    def _fmt_v(v, dec=2):
        r = round(float(v), dec)
        if abs(r) < 1e-12:
            return f"{0.0:.{dec}f}"
        return f"+{r:.{dec}f}" if r > 0 else f"−{abs(r):.{dec}f}"
    s5d_lines = [
        r"**Table S5d.** Unified extended-lag rhythmicity lifetime and curve-AUC sensitivity at 48 s across 0.5–8 cycles ($\geq 1{,}002$ pairs/epoch), 0.5–12 cycles ($\geq 802$ pairs/epoch), and 0.5–16 cycles ($\geq 602$ pairs/epoch). All 15 range-by-metric rows share the identical 0.5-cycle lower bound and a single 2,000-draw paired both-cohort bootstrap (seed = 20264800; `V48_MYROV09_MULTIRANGE.csv`).",
        "",
        r"| Lag Range (Min Pairs/Epoch) | Metric | $G_{P\to E}$ (%) [95% CI] | $G_M$ (%) | $G_N$ (%) | $G_E$ (%) [95% CI] | $\Delta G_{M\to E}$ (pp) [95% CI] |",
        r"|---|---|---:|---:|---:|---:|---:|",
        r"| **Myrov 0.9-CDF threshold criterion ($\mathrm{CDF} > 0.9$)** | | | | | | |",
    ]
    for mc in (8, 12, 16):
        for mt in ("Myrov09_Plateau", "FullSum09_CDF"):
            r = df_v48m[(df_v48m.max_cycles == mc) & (df_v48m.metric == mt)].iloc[0]
            s5d_lines.append(
                f"| 0.5–{mc} cycles ({min_pairs_map[mc]}) | {s5d_labels[mt]} | {_fmt_ci(r.G_P_to_E, r.G_P_to_E_lo, r.G_P_to_E_hi)} | "
                f"{_fmt_v(r.G_M)} | {_fmt_v(r.G_N)} | {_fmt_ci(r.G_E, r.G_E_lo, r.G_E_hi)} | {_fmt_ci(r.Delta_M_E, r.Delta_M_E_lo, r.Delta_M_E_hi)} |"
            )
    s5d_lines.append(r"| **Median-CDF (0.5-quantile) sensitivity & AUC** | | | | | | |")
    for mc in (8, 12, 16):
        for mt in ("FloorSub_Med05", "FullSum_Med05", "Curve_AUC"):
            r = df_v48m[(df_v48m.max_cycles == mc) & (df_v48m.metric == mt)].iloc[0]
            s5d_lines.append(
                f"| 0.5–{mc} cycles ({min_pairs_map[mc]}) | {s5d_labels[mt]} | {_fmt_ci(r.G_P_to_E, r.G_P_to_E_lo, r.G_P_to_E_hi)} | "
                f"{_fmt_v(r.G_M)} | {_fmt_v(r.G_N)} | {_fmt_ci(r.G_E, r.G_E_lo, r.G_E_hi)} | {_fmt_ci(r.Delta_M_E, r.Delta_M_E_lo, r.Delta_M_E_hi)} |"
            )
    txt = txt[:s5d_start] + "\n".join(s5d_lines) + txt[s5d_end:]

    # 6e. Expand Table S5c to include the 7 verified 48-s occipital stress tests from V33_GENERALITY_STRESS_TESTS.csv
    df_v33 = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V33_GENERALITY_STRESS_TESTS.csv"))
    s5c_cond_labels = {
        "2_Incoherent_Target_C1": r"Incoherent epoch-avg target ($\bar{C}_1$, 10 Hz)",
        "3_Kernel_Broad_w5.0": r"Broad Morlet kernel ($\omega_0=5.0$, 10 Hz)",
        "4_Kernel_Narrow_w10.0": r"Narrow Morlet kernel ($\omega_0=10.0$, 10 Hz)",
        "5_Freq_LowerAlpha_9Hz": r"Lower alpha (9 Hz, $\omega_0=7.5$)",
        "6_Freq_UpperAlpha_11Hz": r"Upper alpha (11 Hz, exploratory)",
        "7_Subject_IAF_w7.5": r"Subject-specific IAF (split A, 7.5–13 Hz)",
        "8_Second_Harmonic_C2": r"Second circular harmonic ($C_2$, $F_2$, 10 Hz)",
    }
    s5c_old_cap = "**Table S5c.** Generality stress tests at **16 s** ($n=4$ epochs) across eight methodological axes (2,000 paired both-cohort bootstrap resamples; complete individual 48-s results with 95% CIs are reported in Main Table 3 and archived in `V33_GENERALITY_STRESS_TESTS.csv`)."
    assert s5c_old_cap in txt, "s5c_old_cap not found"
    s5c_new_cap = (
        "**Table S5c.** Generality stress tests at **48 s** ($n=12$ epochs) and **16 s** ($n=4$ epochs) across methodological axes "
        "(2,000 paired both-cohort bootstrap resamples; archived in `V33_GENERALITY_STRESS_TESTS.csv`)."
    )
    txt = txt.replace(s5c_old_cap, s5c_new_cap)

    old_s5c_hdr = r"| Condition (16 s) | Matched Est. | $G_{P\to A}$ (%) [95% CI] | $G_M$ (%) | $G_N$ (%) | $G_A$ (%) | $\Delta G = G_M - G_A$ (pp) [95% CI] |"
    new_s5c_hdr = r"| Condition | Matched Est. | $G_{P\to A}$ (%) [95% CI] | $G_M$ (%) | $G_N$ (%) | $G_A$ (%) [48-s 95% CI] | $\Delta G = G_M - G_A$ (pp) [95% CI] |"
    assert old_s5c_hdr in txt, "old_s5c_hdr not found"
    txt = txt.replace(old_s5c_hdr, new_s5c_hdr)

    s5c_48_rows = [r"| **48 s ($n=12$ epochs; O1/O2)** | | | | | | |"]
    for idx48, cond_key in enumerate(s5c_cond_labels.keys(), start=1):
        r = df_v33[(df_v33.duration_s == 48) & (df_v33.condition == cond_key)].iloc[0]
        est_lbl = r"$A_{\text{mag}}$" if r.primary_est == "Mag" else r"$A_E$"
        s5c_48_rows.append(
            f"| {idx48}. {s5c_cond_labels[cond_key]} | {est_lbl} | "
            f"{_fmt_ci(r.G_P_to_A*100, r.G_P_to_A_lo*100, r.G_P_to_A_hi*100)} | "
            f"{_fmt_v(r.G_M*100)} | {_fmt_v(r.G_N*100)} | "
            f"{_fmt_ci(r.G_A*100, r.G_A_lo*100, r.G_A_hi*100)} | "
            f"{_fmt_ci(r.Delta_M_A*100, r.Delta_M_A_lo*100, r.Delta_M_A_hi*100)} |"
        )
    s5c_48_rows.append(r"| **16 s ($n=4$ epochs; O1/O2)** | | | | | | |")
    s5c_16_anchor = "| 1. Primary (10 Hz, $\\omega_0=7.5$, coh $C_1$) |"
    assert s5c_16_anchor in txt, "s5c_16_anchor not found"
    txt = txt.replace(s5c_16_anchor, "\n".join(s5c_48_rows) + "\n" + s5c_16_anchor)

    # 6f. Append V84_WHOLE_SCALP_JACKKNIFE.csv inference comparison table right after Table S6a footnote
    df_v84 = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V84_WHOLE_SCALP_JACKKNIFE.csv"))
    df_v71b = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V71_WHOLE_SCALP_BAND_BC_CI.csv"))
    s6a_jk_lines = [
        "",
        r"**Table S6a (Part 2).** Whole-scalp frequency-band inference comparison across duplicate-free two-sample delete-1 jackknife (Main Table 3; `V84_WHOLE_SCALP_JACKKNIFE.csv`), fixed-model test-cohort delta-method SE (`V84_WHOLE_SCALP_JACKKNIFE.csv`), and 1,000-draw paired both-cohort bootstrap raw vs. recentered percentile 95% CIs (`V71_WHOLE_SCALP_BAND_BC_CI.csv`).",
        "",
        r"| Band (Cells) | $G_{P\to E}$ JK 95% CI (%) | $G_E$ (%) | $G_E$ JK 95% CI | $G_E$ Test-Only 95% CI | $G_E$ Boot Raw [Rec.] 95% CI | $\Delta G$ JK 95% CI (pp) |",
        r"|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r84 in df_v84.iterrows():
        r71 = df_v71b[df_v71b.band == r84.band].iloc[0]
        rec_lo = float(r71.G_E_raw_lo) - float(r71.G_E_bias)
        rec_hi = float(r71.G_E_raw_hi) - float(r71.G_E_bias)
        s6a_jk_lines.append(
            f"| {r84.band} ({int(r84.n_cells)}) | "
            f"{_fmt_ci(r84.G_P2E, r84.G_P2E_jk_lo, r84.G_P2E_jk_hi)} | "
            f"{_fmt_v(r84.G_E)} | "
            f"[{_fmt_v(r84.G_E_jk_lo)}, {_fmt_v(r84.G_E_jk_hi)}] | "
            f"[{_fmt_v(r84.G_E_test_lo)}, {_fmt_v(r84.G_E_test_hi)}] | "
            f"[{_fmt_v(r71.G_E_raw_lo)}, {_fmt_v(r71.G_E_raw_hi)}] ([{_fmt_v(rec_lo)}, {_fmt_v(rec_hi)}]) | "
            f"{_fmt_ci(r84.Delta_G, r84.Delta_G_jk_lo, r84.Delta_G_jk_hi)} |"
        )
    s6a_end_marker = "supporting predefined band averages and the 624-cell grand mean as primary inferential units."
    assert s6a_end_marker in txt, "s6a_end_marker not found"
    txt = txt.replace(s6a_end_marker, s6a_end_marker + "\n" + "\n".join(s6a_jk_lines))

    # 6g. Append Table S5a (Part 2): Matched circular 4-s x 2x2 phase-randomization factorial & paired RR-NN contrasts
    df_v85f = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv"))
    s5a_p2_labels = {
        "1_REAL_REAL": r"1. Real A $\to$ Real B ($RR$)",
        "2_NULL_A_REAL_B": r"2. Null A $\to$ Real B ($NR$)",
        "3_REAL_A_NULL_B": r"3. Real A $\to$ Null B ($RN$)",
        "4_NULL_BOTH": r"4. Null A $\to$ Null B ($NN$)",
        "5_REAL_MINUS_NULL_BOTH": r"5. Paired $RR - NN$ (Real $-$ Random)",
        "6_INTERACTION_2x2": r"6. Interaction $(RR-NR)-(RN-NN)$",
    }
    s5a_p2_lines = [
        "",
        r"**Table S5a (Part 2).** Paired Real-minus-Random contrasts for original valid convolution (`V38_2X2_FACTORIAL_50REP_RAW.csv`) and complete matched 4-s circular convolution $\times$ 50-repeat $2\times 2$ phase-randomization factorial at 48 s (`V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv`; seed = 20268500).",
        "",
        r"| Support & Factorial Cell (48 s) | $G_{P\to E}$ (%) [2.5%, 97.5%] | $G_M$ (%) [2.5%, 97.5%] | $G_E$ (%) [2.5%, 97.5%] | $\Delta G_{M\to E}$ (pp) [2.5%, 97.5%] |",
        r"|---|---:|---:|---:|---:|",
        r"| **Original valid convolution (paired $RR-NN$ & interaction)** | | | | |",
    ]
    for sup_key, cells in (
        ("Valid_Original", ("5_REAL_MINUS_NULL_BOTH", "6_INTERACTION_2x2")),
        ("Circular_Matched", ("1_REAL_REAL", "2_NULL_A_REAL_B", "3_REAL_A_NULL_B", "4_NULL_BOTH", "5_REAL_MINUS_NULL_BOTH", "6_INTERACTION_2x2")),
    ):
        if sup_key == "Circular_Matched":
            s5a_p2_lines.append(r"| **Matched 4-s circular convolution (50 repeats)** | | | | |")
        for ck in cells:
            r85 = df_v85f[(df_v85f.support == sup_key) & (df_v85f.cell == ck)].iloc[0]
            if ck == "1_REAL_REAL":
                s5a_p2_lines.append(
                    f"| {s5a_p2_labels[ck]} | {_fmt_v(r85.G_P_to_E_mean)} | {_fmt_v(r85.G_M_mean)} | {_fmt_v(r85.G_E_mean)} | {_fmt_v(r85.Delta_M_E_mean)} |"
                )
            else:
                s5a_p2_lines.append(
                    f"| {s5a_p2_labels[ck]} | {_fmt_ci(r85.G_P_to_E_mean, r85.G_P_to_E_q025, r85.G_P_to_E_q975)} | "
                    f"{_fmt_ci(r85.G_M_mean, r85.G_M_q025, r85.G_M_q975)} | "
                    f"{_fmt_ci(r85.G_E_mean, r85.G_E_q025, r85.G_E_q975)} | "
                    f"{_fmt_ci(r85.Delta_M_E_mean, r85.Delta_M_E_q025, r85.Delta_M_E_q975)} |"
                )
    s5a_anchor = "| 5. Interaction $(RR-NR)-(RN-NN)$ | −3.99 $\\pm$ 0.99 | +1.88 $\\pm$ 0.63 [+0.77, +3.02] | +0.22 $\\pm$ 0.39 | +0.09 $\\pm$ 0.38 [−0.74, +0.71] | +1.79 $\\pm$ 0.58 [+0.79, +2.81] |"
    assert s5a_anchor in txt, "s5a_anchor not found"
    txt = txt.replace(s5a_anchor, s5a_anchor + "\n" + "\n".join(s5a_p2_lines))

    # 6h. Append Table S6a (Part 3): Matched 4-s circular 624-cell jackknife & valid-sample-fraction summary
    df_v85b = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv"))
    df_v85q = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv"))
    import numpy as np
    r_lv_orig = float(np.corrcoef(df_v85q["valid_frac"], df_v85q["orig_GP2E"])[0, 1])
    r_lv_circ = float(np.corrcoef(df_v85q["valid_frac"], df_v85q["circ_GP2E"])[0, 1])
    r_lv_diff = float(np.corrcoef(df_v85q["valid_frac"], df_v85q["diff_GP2E"])[0, 1])
    s6a_p3_lines = [
        "",
        r"**Table S6a (Part 3).** Whole-scalp 624-cell matched 4-s circular support summary with duplicate-free two-sample delete-1 jackknife 95% CIs (Main Table 3; `V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv`; per-frequency table with valid-sample fraction $L_v(f)/T$ archived in `V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv`). "
        f"Across the 26 frequencies (5–30 Hz), valid-sample fraction $L_v(f)/T$ correlated at $r = {r_lv_orig:+.3f}$ with original valid $G_{{P\\to E}}$, $r = {r_lv_circ:+.3f}$ with matched circular $G_{{P\\to E}}$, and $r = {r_lv_diff:+.3f}$ with the valid-minus-circular difference.",
        "",
        r"| Band (Cells; $Q^2(A_E)$) | $G_{P\to E}$ (%) [JK 95% CI] | $G_M$ (%) | $G_N$ (%) | $G_E$ (%) [JK 95% CI] | $\Delta G$ (pp) [JK 95% CI] | $G_{P\to E}>0$ / $\Delta G>0$ (%) |",
        r"|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r85b in df_v85b.iterrows():
        s6a_p3_lines.append(
            f"| {r85b.band} ({int(r85b.n_cells)}; {r85b.Q2_E:.3f}) | "
            f"{_fmt_ci(r85b.G_P2E, r85b.G_P2E_jk_lo, r85b.G_P2E_jk_hi)} | "
            f"{_fmt_v(r85b.G_M)} | {_fmt_v(r85b.G_N)} | "
            f"{_fmt_ci(r85b.G_E, r85b.G_E_jk_lo, r85b.G_E_jk_hi)} | "
            f"{_fmt_ci(r85b.Delta_G, r85b.Delta_G_jk_lo, r85b.Delta_G_jk_hi)} | "
            f"{r85b.pct_cells_GP2E_pos:.1f} / {r85b.pct_cells_dG_pos:.1f} |"
        )
    s6a_p2_last = "| All (5-30 Hz) (624) |"
    p2_pos = txt.find(s6a_p2_last)
    assert p2_pos != -1, "s6a_p2_last not found"
    p2_eol = txt.find("\n", p2_pos)
    txt = txt[:p2_eol] + "\n" + "\n".join(s6a_p3_lines) + txt[p2_eol:]

    # 6i. Append Table S4g (Part 2): Within-cohort 10-fold CV & TDBRAIN clinical/age stratification (V86)
    df_v86cv = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv"))
    s4g_p2_lines = [
        "",
        r"**Table S4g (Part 2).** Within-cohort 10-fold cross-validation (20 repeated shuffled partitions; 2,000-draw paired out-of-fold bootstrap 95% CIs) and TDBRAIN clinical/age-stratified plus adult-only cross-cohort transfer (duplicate-free two-sample delete-1 jackknife 95% CIs) at 48 s (`V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv`).",
        "",
        r"| Scope | $n$ | $Q^2(P)$ | $Q^2(A_E)$ | $G_{P\to E}$ (%) [95% CI] | $G_M$ (%) | $G_N$ (%) | $G_E$ (%) [95% CI] | $\Delta G$ (pp) [95% CI] |",
        r"|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    s4g_label_map = {
        "TDBRAIN_Healthy_WithinCV": "TDBRAIN Healthy (all ≥18 y) WithinCV",
        "TDBRAIN_All_Adult_ge18_WithinCV": "TDBRAIN All Adults (≥18 y) WithinCV",
        "TDBRAIN_Pediatric_lt18_WithinCV": "TDBRAIN Pediatric (<18 y) WithinCV",
        "CrossCohort_TDBRAIN_Adult_ge18_vs_Dortmund": "CrossCohort TDBRAIN Adults (≥18 y) vs. Dortmund",
        "CrossCohort_TDBRAIN_HealthyAdult_vs_Dortmund": "CrossCohort TDBRAIN Healthy Adults vs. Dortmund",
    }
    for _, rv in df_v86cv.iterrows():
        if rv.scope == "TDBRAIN_Healthy_Adult_ge18_WithinCV":
            continue
        disp_scope = s4g_label_map.get(rv.scope, rv.scope.replace("_", " "))
        s4g_p2_lines.append(
            f"| {disp_scope} | {int(rv.n_subj)} | {rv.Q2_P:.3f} | {rv.Q2_AE:.3f} | "
            f"{_fmt_ci(rv.G_P2E, rv.G_P2E_lo, rv.G_P2E_hi)} | {_fmt_v(rv.G_M)} | {_fmt_v(rv.G_N)} | "
            f"{_fmt_ci(rv.G_E, rv.G_E_lo, rv.G_E_hi)} | {_fmt_ci(rv.Delta_G, rv.Delta_G_lo, rv.Delta_G_hi)} |"
        )
    s4g_end = "| TDBRAIN (Dortmund) | O2 | 0.098 | [0.012, 0.182] |"
    assert s4g_end in txt, "s4g_end not found"
    txt = txt.replace(s4g_end, s4g_end + "\n" + "\n".join(s4g_p2_lines))

    # 6j. Append Table S6b (Part 2): Delete-1 jackknife CIs for group-map reconstruction on valid & circular targets (V86)
    df_v86m = pd.read_csv(os.path.join(V13_ROOT, "04_results", "V86_MAP_RECONSTRUCTION_JACKKNIFE.csv"))
    s6b_p2_lines = [
        "",
        r"**Table S6b (Part 2).** Duplicate-free two-sample delete-1 jackknife 95% CIs for cross-cohort group-map reconstruction (`V86_MAP_RECONSTRUCTION_JACKKNIFE.csv`) on both original valid $P_B$ and matched 4-s circular $P_{B,\text{circ}}$, replacing with-replacement bootstrap CIs in `V68`/`V71` that suffered downward sample-mean correlation attenuation at low-variance transition frequencies. Note that $1/f$ baselines are scalar amplitude-only residuals excluding peak bandwidth.",
        "",
        r"| Target | Predictor / Contrast | Overall 624-Cell $r$ [JK 95% CI] | 24-Ch Topo $r$ (5–30 Hz) [JK 95% CI] | 24-Ch Topo $r$ (8–30 Hz) [JK 95% CI] |",
        r"|---|---|---:|---:|---:|",
    ]
    for _, rm in df_v86m.iterrows():
        s6b_p2_lines.append(
            f"| {rm['target'].replace('_', ' ')} | {rm['item'].replace('_', ' ')} | "
            f"{rm.overall_r:.3f} [{rm.overall_lo:.3f}, {rm.overall_hi:.3f}] | "
            f"{rm.spatial_r_all:.3f} [{rm.spatial_lo:.3f}, {rm.spatial_hi:.3f}] | "
            f"{rm.spatial_r_8_30:.3f} [{rm.spatial_8_30_lo:.3f}, {rm.spatial_8_30_hi:.3f}] |"
        )
    s6b_end_marker = "![Supplementary Figure S4]"
    assert s6b_end_marker in txt, "s6b_end_marker not found"
    txt = txt.replace(s6b_end_marker, "\n".join(s6b_p2_lines) + "\n\n" + s6b_end_marker, 1)

    s4a_anchor = "| Pooled (4–48 s) | $G_{ME\\to MEP}$ ($A_M+A_E \\to +P$) | **+0.70** | +0.82 | 0.1330 | 0.0092 | 0/5,000 (<0.0002) | 0/5,000 (<0.0002) |"
    s4a_add = s4a_anchor + """

**Table S4a (Part 2).** Primary occipital bootstrap bias audit (unified 5,000-draw paired bootstrap, seed = 42; V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv). Duplicate observations in with-replacement bootstrap samples induce $O(1/n_{\\text{train}})$ training overfitting when refitting nested OLS with a near-null predictor ($P$), slightly shifting percentile draws relative to the observed point estimate.

| Scope | Metric | Point (%) | Boot Mean (%) | Bias (pp) | Bias / SE | Raw 95% CI (%) | Recentered 95% CI (%) | Raw 95% UB (%) | Recentered 95% UB (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 s | $G_E$ ($A_E \\to A_E+P$) | −0.11 | −0.31 | −0.20 | −0.23 | [−2.32, +1.18] | [−2.12, +1.37] | **+0.90** | **+1.10** |
| 48 s | $G_N$ ($A_N \\to A_N+P$) | +0.02 | −0.17 | −0.19 | −0.22 | [−2.18, +1.38] | [−1.99, +1.57] | **+1.10** | **+1.29** |
| 48 s | $G_M$ ($A_M \\to A_M+P$) | +9.24 | +8.95 | −0.29 | −0.13 | [+4.64, +13.50] | [+4.93, +13.79] | +12.75 | +13.05 |
| 48 s | $D_{\\text{replace}}(A_E)$ | +0.06 | +0.23 | +0.17 | +0.12 | [−2.45, +3.39] | [−2.62, +3.22] | **+2.75** | **+2.57** |
| 48 s | $D_{\\text{replace}}(A_N)$ | +0.35 | +0.53 | +0.17 | +0.13 | [−1.98, +3.34] | [−2.15, +3.17] | +2.78 | +2.60 |
| Pooled 4–48 s | $G_E$ ($A_E \\to A_E+P$) | +0.03 | −0.15 | −0.18 | −0.51 | [−0.95, +0.47] | [−0.77, +0.65] | **+0.36** | **+0.55** |
| Pooled 4–48 s | $G_N$ ($A_N \\to A_N+P$) | +0.08 | −0.10 | −0.18 | −0.50 | [−0.89, +0.56] | [−0.71, +0.74] | +0.44 | +0.62 |
| Pooled 4–48 s | $G_M$ ($A_M \\to A_M+P$) | +3.14 | +2.92 | −0.22 | −0.26 | [+1.34, +4.69] | [+1.56, +4.91] | +4.36 | +4.58 |
| Pooled 4–48 s | $D_{\\text{replace}}(A_E)$ | −0.06 | 0.00 | +0.06 | +0.10 | [−1.05, +1.09] | [−1.10, +1.03] | **+0.91** | **+0.85** |
| Pooled 4–48 s | $D_{\\text{replace}}(A_N)$ | +0.06 | +0.12 | +0.06 | +0.10 | [−0.91, +1.20] | [−0.96, +1.15] | +1.01 | +0.96 |"""
    assert s4a_anchor in txt, "s4a_anchor not found"
    txt = txt.replace(s4a_anchor, s4a_add)

    old_s6a_fn = "are presented side by side in Main Table 3"
    new_s6a_fn = "are compared side by side in Table S6a (Part 2) below, alongside the duplicate-free two-sample delete-1 jackknife 95% CIs reported in Main Table 3"
    assert old_s6a_fn in txt, "old_s6a_fn not found"
    txt = txt.replace(old_s6a_fn, new_s6a_fn)

    s6_anchor = "Because $A_M$ inflates $C(k)$ positively across both short and long lags"
    s6_def = (
        "*Operational lifetime definitions (Main Section 2.5, Table S5d, and Table S6c):* All lifetimes are computed on a discrete lag grid $d_0 < d_1 < \\dots < d_M$ spanning $[k_0, K]$ ($0.1$-cycle spacing, $k_0 = 0.5$ cycles). "
        "The **plateau-trimmed 0.9-CDF lifetime** ($L_{\\text{Myrov},0.9}$, ported from the public Myrov et al., 2024 routine) computes a length-3 boxcar convolution (`np.convolve(..., np.ones(3))`) of the binary step-flatness indicator $1[|C(d_{j+1}) - C(d_j)| \\leq 10^{-3}]$, takes its `argmax` index (returning the earliest index achieving the maximum count in $\\{0, 1, 2, 3\\}$, and falling back to the full untrimmed curve whenever the returned `argmax` index is zero), sets $C(d_j) = 0$ from that index onward, and returns the first discrete grid lag where the normalized cumulative sum exceeds $0.9$ (because the flatness threshold $10^{-3}$ is absolute, plateau trimming itself may additionally depend on overall amplitude scale). "
        "The **full-sum / unclipped 0.9-CDF lifetime** ($L_{\\text{CDF},0.9}$) omits plateau truncation and returns the first discrete grid lag where the full-range normalized CDF exceeds $0.9$. "
        "The **floor-subtracted median-CDF lifetime** ($L_{\\text{med},0.5}$) subtracts the long-lag floor $C_{\\min} = \\min_{d \\geq 1.5} C(d)$, truncates negative values to zero ($\\max[C(d) - C_{\\min}, 0]$), and returns the first discrete grid lag where the normalized CDF reaches $0.5$. "
        "Main Section 2.5 and Table S5d report discrete-grid threshold lifetimes (`v48_v17_audit_fixes.py`, unified $B = 2{,}000$ paired bootstrap, seed = 20264800), whereas the first-order sensitivity verification in Table S6c and Figure S4B (`v64_v22_lifetime_vs_auc_mechanism.py`) uses continuous piecewise-linear interpolation between adjacent grid lags at $\\mathrm{CDF} = 0.9$. "
        "Because $A_M$ inflates $C(k)$ positively across both short and long lags"
    )
    assert s6_anchor in txt, "s6_anchor not found"
    txt = txt.replace(s6_anchor, s6_def)

    supp_ref = """

---

## Supplementary Reference

Myrov, V., Siebenhühner, F., Juvonen, J. J., Arnulfo, G., Palva, S., & Palva, J. M. (2024). Rhythmicity of neuronal oscillations delineates their cortical and spectral architecture. *Communications Biology*, 7, 405. https://doi.org/10.1038/s42003-024-06083-y
"""
    txt = txt.rstrip() + supp_ref

    # Option A layout sync: shift existing Supplementary Figures S1..S4 -> S2..S5,
    # shift Main Table 1..3 -> Main Table 2..4 (after promoting Estimator Table to Table 1),
    # and insert new Supplementary Figure S1 right before Table S1d.
    txt = txt.replace("Figure S4", "Figure S5")
    txt = txt.replace("Figure S3", "Figure S4")
    txt = txt.replace("Figure S2", "Figure S3")
    txt = txt.replace("Figure S1", "Figure S2")

    txt = txt.replace("Main Tables 1–2", "Main Tables 2–3")
    txt = txt.replace("Main Table 3", "Main Table 4")
    txt = txt.replace("Main Table 2", "Main Table 3")
    txt = txt.replace("Main Table 1", "Main Table 2")

    new_figs1_block = (
        "![Supplementary Figure S1](../04_results/FIG_S1_V32_GAUSSIAN_APPROXIMATION.png)\n\n"
        "**Figure S1.** High-ensemble ($K = 1{,}000$) phase-randomization separation of boundary/Gaussian approximation error "
        "from finite-sample Jensen modulus bias across 40 participants (20 TDBRAIN, 20 Dortmund; channel O1; Table S1c). "
        "**A**, Deterministic analytic $A_E$ versus the modulus of the complex surrogate "
        "expectation, $|\\mathbb{E}_\\theta[\\hat{C}]|$ ($r = 0.9926$ at 4 s; $r = 0.9985$ at 48 s; dashed line $y = x$). "
        "**B**, Separation of the negative boundary and Gaussian approximation gap ($A_E - |\\mathbb{E}_\\theta[\\hat{C}]|$: "
        "mean $-0.0193$ at 4 s, $-0.0178$ at 48 s) from positive finite-sample Jensen modulus bias "
        "($\\mathbb{E}_\\theta[|\\hat{C}|] - |\\mathbb{E}_\\theta[\\hat{C}]|$: mean $+0.0367$ at 4 s, $+0.0037$ at 48 s; "
        "bars show mean $\\pm$ SD with individual participants overlaid).\n\n"
    )
    s1d_anchor = "**Table S1d.**"
    assert s1d_anchor in txt, "s1d_anchor not found for Figure S1 insertion"
    txt = txt.replace(s1d_anchor, new_figs1_block + s1d_anchor, 1)

    # Strip internal versioned CSV/script names and repetitive 'audit' labels from published SI prose
    # (exact table-to-file mappings live in README.md; verified by upgraded AUDIT 6)
    si_cleanups = [
        (
            "de-identified aggregate table archived in `V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv`; 200 real-EEG constructive pairs for Main Figure 2C archived in `V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv`",
            "de-identified aggregate data and the 200 real-EEG constructive pairs for Main Figure 2C are archived in the public repository",
        ),
        (
            "**Table S1d.** Uncalibrated prediction audit (",
            "**Table S1d.** Uncalibrated prediction analysis (",
        ),
        (
            "(seed = 42; `V80_UNCALIBRATED_AUDIT.csv`)",
            "(seed = 42)",
        ),
        (
            "(from the local participant-level 48-s output of `v36_shapley_2x2_and_invariance.py`, excluded from the public archive under dataset DUA)",
            "(from local participant-level 48-s outputs, excluded from the public archive under dataset data-use agreements)",
        ),
        (
            "($\\geq 24$ cleaned 4-s epochs; archived in `V78_COHORT_DEMOGRAPHICS.csv`).",
            "($\\geq 24$ cleaned 4-s epochs).",
        ),
        (
            "within each of 200 bootstrap resamples (`V42_EXP_A_RECOVERY.csv`).",
            "within each of 200 bootstrap resamples.",
        ),
        (
            "to predict held-out $A_{E,B}$ (`V78_UNIFIED_S3G_AND_AN_AE.csv`).",
            "to predict held-out $A_{E,B}$.",
        ),
        (
            "(unified 5,000-draw bootstrap, seed = 42; `V78_UNIFIED_S3G_AND_AN_AE.csv`) and whole-scalp 624-cell generalization (1,000-draw bootstrap; `V78_WHOLE_SCALP_FWER_AND_AN_AE.csv`).",
            "(unified 5,000-draw bootstrap, seed = 42) and whole-scalp 624-cell generalization (1,000-draw bootstrap).",
        ),
        (
            "**Table S4a (Part 2).** Primary occipital bootstrap bias audit (unified 5,000-draw paired bootstrap, seed = 42; V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv).",
            "**Table S4a (Part 2).** Primary occipital bootstrap bias analysis (unified 5,000-draw paired bootstrap, seed = 42).",
        ),
        (
            "jackknife 95% CIs) at 48 s (`V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv`).",
            "jackknife 95% CIs) at 48 s.",
        ),
        (
            "original valid convolution (`V38_2X2_FACTORIAL_50REP_RAW.csv`) and complete matched 4-s circular convolution $\\times$ 50-repeat $2\\times 2$ phase-randomization factorial at 48 s (`V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv`; seed = 20268500).",
            "original valid convolution and complete matched 4-s circular convolution $\\times$ 50-repeat $2\\times 2$ phase-randomization factorial at 48 s (seed = 20268500).",
        ),
        (
            "*Note on Regime 2 cross-script comparison:* Figure S4B displays Regimes 1–2 from `V31_PARAMETRIC_REGIMES.csv` (bidirectional train/test transfer mean: power–bandwidth coupled bursting $G_M = +4.80\\%$, $\\Delta G = +5.31$ pp). The companion audit script `v48_v17_audit_fixes.py` (`V48_CONSTANT_POWER_AUDIT.csv`, source of Regimes 3–4 above) evaluates unidirectional train-to-test transfer on the same seeded generative equations (`seed = 20263199`), yielding a smaller positive Regime 2 estimate ($G_M = +1.90\\%$, $\\Delta G = +2.81$ pp) in the same qualitative direction.",
            "*Note on Regime 2 transfer direction:* Figure S4B displays Regimes 1–2 under bidirectional train/test transfer (power–bandwidth coupled bursting $G_M = +4.80\\%$, $\\Delta G = +5.31$ pp), whereas the unidirectional train-to-test evaluation used for Regimes 3–4 on the same seeded generative equations (seed = 20263199) yields a smaller positive Regime 2 estimate ($G_M = +1.90\\%$, $\\Delta G = +2.81$ pp) in the same qualitative direction.",
        ),
        (
            "(2,000 paired both-cohort bootstrap resamples; archived in `V33_GENERALITY_STRESS_TESTS.csv`).",
            "(2,000 paired both-cohort bootstrap resamples).",
        ),
        (
            "(seed = 20264800; `V48_MYROV09_MULTIRANGE.csv`).",
            "(seed = 20264800).",
        ),
        (
            "Complete 624-cell table and per-frequency bootstrap sensitivity intervals are archived in `V63_WHOLE_SCALP_FREQ_SUMMARY.csv` and `V71_WHOLE_SCALP_FREQ_BC_CI.csv`.",
            "Complete 624-cell and per-frequency bootstrap sensitivity tables are archived in the public repository.",
        ),
        (
            "across all 624 correlated cells (V78_WHOLE_SCALP_FWER_AND_AN_AE.csv),",
            "across all 624 correlated cells,",
        ),
        (
            "delete-1 jackknife (Main Table 4; `V84_WHOLE_SCALP_JACKKNIFE.csv`), fixed-model test-cohort delta-method SE (`V84_WHOLE_SCALP_JACKKNIFE.csv`), and 1,000-draw paired both-cohort bootstrap raw vs. recentered percentile 95% CIs (`V71_WHOLE_SCALP_BAND_BC_CI.csv`).",
            "delete-1 jackknife (Main Table 4), fixed-model test-cohort delta-method SE, and 1,000-draw paired both-cohort bootstrap raw vs. recentered percentile 95% CIs.",
        ),
        (
            "(Main Table 4; `V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv`; per-frequency table with valid-sample fraction $L_v(f)/T$ archived in `V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv`).",
            "(Main Table 4; per-frequency valid-sample fractions $L_v(f)/T$ are archived in the public repository).",
        ),
        (
            "(plotted in main Figure 5; `V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv` and `V71_IDIOSYNCRATIC_PAIRED_COMPARISONS.csv`).",
            "(plotted in main Figure 5).",
        ),
        (
            "*Top-1 identification paired uncertainty & matched 4-s circular support control (V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv):*",
            "*Top-1 identification paired uncertainty & matched 4-s circular support control:*",
        ),
        (
            "discrete-grid threshold lifetimes (`v48_v17_audit_fixes.py`, unified $B = 2{,}000$ paired bootstrap, seed = 20264800), whereas the first-order sensitivity verification in Table S6c and Figure S5B (`v64_v22_lifetime_vs_auc_mechanism.py`) uses continuous",
            "discrete-grid threshold lifetimes (unified $B = 2{,}000$ paired bootstrap, seed = 20264800), whereas the first-order sensitivity verification in Table S6c and Figure S5B uses continuous",
        ),
        (
            "group-map reconstruction (`V86_MAP_RECONSTRUCTION_JACKKNIFE.csv`) on both original valid $P_B$ and matched 4-s circular $P_{B,\\text{circ}}$, replacing with-replacement bootstrap CIs in `V68`/`V71` that suffered downward",
            "group-map reconstruction on both original valid $P_B$ and matched 4-s circular $P_{B,\\text{circ}}$, replacing with-replacement bootstrap CIs that suffered downward",
        ),
    ]
    for old_s, new_s in si_cleanups:
        assert old_s in txt, f"SI cleanup anchor not found: {old_s[:80]}"
        txt = txt.replace(old_s, new_s)

    with open(dst, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"Built Supplementary v32: {dst}", flush=True)


def audit_abstract_highlights_and_refs():
    man_path = os.path.join(b.MAN_DIR, "MANUSCRIPT_v32.md")
    with open(man_path, "r", encoding="utf-8") as f:
        man_txt = f.read()
    m = re.search(r"## Abstract\s+(.*?)\s+\*\*Keywords:", man_txt, flags=re.S)
    assert m, "Abstract block not found"
    abs_clean = m.group(1)
    abs_clean = re.sub(r"\*\*|\*", "", abs_clean)
    abs_clean = re.sub(r"\$([^$]+)\$", r"\1", abs_clean)
    abs_clean = abs_clean.replace("{,}", ",")
    words = abs_clean.split()
    print(f"[AUDIT 1] Abstract word count: {len(words)} words (limit <= 250)", flush=True)
    assert len(words) <= 250, f"Abstract too long: {len(words)} words"

    body_m = re.search(r"## 1\. Introduction(.*?)## Back Matter", man_txt, flags=re.S)
    body_words = len(re.sub(r"\$\$[^$]+\$\$|\$[^$]+\$", "EQ", body_m.group(1)).split()) if body_m else 0
    print(f"[AUDIT 1a] Main body word count (Intro-Methods): ~{body_words} words", flush=True)

    assert "myogenic" not in man_txt.lower() and "emg" not in man_txt.lower(), "Unverified EMG/myogenic text found!"
    assert "Declaration of generative AI and AI-assisted technologies in the writing process" in man_txt, "Missing official Elsevier AI declaration title!"
    assert "Gemini (Google)" in man_txt and "ChatGPT (OpenAI)" in man_txt, "Missing named AI tools!"
    assert "A93-1" in man_txt, "Missing Dortmund IRB approval A93-1!"
    assert "version 3.1" in man_txt, "Missing TDBRAIN version 3.1 in Methods!"
    assert not re.search(r"\bsub-\d{4,}\b", man_txt), "Participant sub-* ID leaked in manuscript!"
    assert "significance is reserved" not in man_txt.lower(), "Inverted 'significance is reserved' phrasing found in manuscript!"
    assert "release `v1.0.6`" in man_txt, "Expected release v1.0.6 reference in manuscript!"
    assert "Hillebrand" not in man_txt, "Hillebrand et al. citation should be removed in v32!"
    assert "10.1016/j.tics.2012.02.004" in man_txt, "Missing corrected Palva & Palva 2012 DOI!"
    assert "10.1016/j.tics.2012.02.006" not in man_txt, "Old wrong Palva DOI still present!"
    assert "10.1016/j.neuroimage.2015.06.003" in man_txt, "Missing Fransen et al. 2015 DOI!"
    assert "10.1162/IMAG.a.993" in man_txt, "Missing Zhang et al. 2025 DOI!"
    assert "10.1038/s41467-026-73553-8" in man_txt, "Missing Karvat et al. 2026 DOI!"

    ref_m = re.search(r"## References\s+(.*)$", man_txt, flags=re.S)
    assert ref_m, "References section not found"
    ref_txt = ref_m.group(1).strip()
    ref_lines = [ln.strip() for ln in ref_txt.split("\n") if ln.strip()]
    assert not any(re.match(r"^\d+\.\s+", ln) for ln in ref_lines), "Numbered reference entry found!"
    assert "et al." not in ref_txt, "Inconsistent 'et al.' found in References!"
    sort_keys = [re.sub(r"[^a-z]", "", ln.split(",")[0].lower()) for ln in ref_lines]
    assert sort_keys == sorted(sort_keys), f"References not strictly alphabetical: {sort_keys}"
    assert len(ref_lines) == 22, f"Expected 22 references, got {len(ref_lines)}"
    print(f"[AUDIT 1b] References checked: {len(ref_lines)} unnumbered alphabetical Harvard entries, 0 'et al.', Palva/Fransen/Zhang/Karvat DOIs verified, Hillebrand removed, AI declaration present", flush=True)

    hl_path = os.path.join(b.MAN_DIR, "HIGHLIGHTS_NEUROIMAGE_v32.txt")
    with open(hl_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert 3 <= len(lines) <= 5, f"Expected 3-5 highlights, got {len(lines)}"
    print(f"[AUDIT 2] Highlights ({len(lines)} bullets, Elsevier limit <= 85 chars):", flush=True)
    for ln in lines:
        bullet = ln[2:].strip() if ln.startswith("- ") else ln
        print(f"   ({len(bullet):2d} chars) {bullet}", flush=True)
        assert len(bullet) <= 85, f"Highlight exceeds 85 chars ({len(bullet)}): {bullet}"


def audit_supplementary_citations_and_order():
    man_path = os.path.join(b.MAN_DIR, "MANUSCRIPT_v32.md")
    sup_path = os.path.join(b.MAN_DIR, "SUPPLEMENTARY_v32.md")
    with open(man_path, "r", encoding="utf-8") as f:
        man_txt = f.read()
    with open(sup_path, "r", encoding="utf-8") as f:
        sup_txt = f.read()

    def_tables = re.findall(r"\*\*Table (S\d+[a-z]?)\.\*\*", sup_txt)
    def_figs = re.findall(r"\*\*Figure (S\d+)\.\*\*", sup_txt)

    cited_tables = set(re.findall(r"\bS\d+[a-z]\b", man_txt))
    for num, a, z in re.findall(r"\bS(\d+)([a-z])[–-]([a-z])\b", man_txt):
        for ch_ord in range(ord(a), ord(z) + 1):
            cited_tables.add(f"S{num}{chr(ch_ord)}")
    cited_figs = set(re.findall(r"Figure (S\d+)", man_txt))

    orphan_tables = [t for t in def_tables if t not in cited_tables]
    orphan_figs = [fg for fg in def_figs if fg not in cited_figs]
    print(f"[AUDIT 3] Supplementary citations: {len(def_tables)} tables defined, {len(orphan_tables)} orphans; "
          f"{len(def_figs)} figures defined, {len(orphan_figs)} orphans", flush=True)
    assert len(orphan_tables) == 0, f"Orphan Supplementary Tables: {orphan_tables}"
    assert len(orphan_figs) == 0, f"Orphan Supplementary Figures: {orphan_figs}"
    assert "significance is reserved" not in sup_txt.lower(), "Inverted 'significance is reserved' phrasing found in supplementary!"

    # AUDIT 7: Strict monotonic Supplementary Figure ordering & zero editorial revision memos
    expected_order = [f"S{i}" for i in range(1, len(def_figs) + 1)]
    assert def_figs == expected_order, f"Supplementary figures out of order: {def_figs} != {expected_order}"
    for memo_tok in ["moved from main text", "streamline narrative", "v30_2"]:
        assert memo_tok not in sup_txt.lower() and memo_tok not in man_txt.lower(), f"Editorial memo leaked: {memo_tok}"
    print(f"[AUDIT 7] Supplementary Figure order STRICTLY MONOTONIC {def_figs}, 0 editorial revision memos", flush=True)

    # Verify zero stale Main Equation references after 7 -> 4 streamlining
    # (note: 'via Main Equation (4)' is the valid NEW Eq. 4 for primary P_n)
    stale_eqs = []
    for lbl, t in [("MANUSCRIPT", man_txt), ("SUPPLEMENTARY", sup_txt)]:
        for pat in [r"Main Equation \(?[567]\)?", r"from Main Equation \(4\)", r"Equations \(1\)–\(2\)", r"\bEquation \(5\)", r"\bEquation \(6\)", r"\bEquation \(7\)"]:
            m = re.findall(pat, t)
            if m:
                stale_eqs.append((lbl, pat, m))
    assert not stale_eqs, f"Stale equation references found after 7->4 renumbering: {stale_eqs}"
    print("[AUDIT 7b] Equation numbering synchronized (4 Main Equations; 0 stale references)", flush=True)


def audit_numerical_crosscheck():
    res_dir = os.path.join(V13_ROOT, "04_results")
    with open(os.path.join(b.MAN_DIR, "MANUSCRIPT_v32.md"), "r", encoding="utf-8") as f:
        man_txt = f.read()
    with open(os.path.join(b.MAN_DIR, "SUPPLEMENTARY_v32.md"), "r", encoding="utf-8") as f:
        sup_txt = f.read()

    checks = []

    def expect_in(txt, label, val_str):
        assert val_str in txt, f"Cross-check FAILED: expected '{val_str}' ({label}) not found!"
        checks.append((label, val_str))

    # Expanded Table 1 exact V45_UNIFIED_PRIMARY_BOOTSTRAP.csv verification (prevents CI drift permanently)
    df45 = pd.read_csv(os.path.join(res_dir, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    for sc, m_gpe, m_dg in [
        ("dur_4s", "G_P_to_E", "Delta_tot"),
        ("dur_8s", "G_P_to_E", "Delta_tot"),
        ("dur_16s", "G_P_to_E", "Delta_tot"),
        ("dur_32s", "G_P_to_E", "Delta_tot"),
        ("dur_48s", "G_P_to_E_TD2DO", "Delta_ME_TD2DO"),
        ("dur_48s", "G_P_to_E_DO2TD", "Delta_ME_DO2TD"),
        ("dur_48s", "G_P_to_E", "Delta_tot"),
        ("pooled_all", "G_P_to_E", "Delta_tot"),
    ]:
        rg = df45[(df45.scope == sc) & (df45.metric == m_gpe)].iloc[0]
        rd = df45[(df45.scope == sc) & (df45.metric == m_dg)].iloc[0]
        expect_in(man_txt, f"T1_{sc}_{m_gpe}_lo", f"{rg['ci_lo']*100:.2f}".replace("-", "−"))
        expect_in(man_txt, f"T1_{sc}_{m_gpe}_hi", f"{rg['ci_hi']*100:.2f}".replace("-", "−"))
        expect_in(man_txt, f"T1_{sc}_{m_dg}_lo", f"{rd['ci_lo']*100:.2f}".replace("-", "−"))
        expect_in(man_txt, f"T1_{sc}_{m_dg}_hi", f"{rd['ci_hi']*100:.2f}".replace("-", "−"))
    r_q2n_p = df45[(df45.scope == "pooled_all") & (df45.metric == "Q2_N")].iloc[0]
    expect_in(man_txt, "T1_pooled_Q2N", f"{r_q2n_p['point']:.3f}")

    # Expanded Table 3 (headline) & Table S5d exact V48_MYROV09_MULTIRANGE.csv verification
    df48m = pd.read_csv(os.path.join(res_dir, "V48_MYROV09_MULTIRANGE.csv"))
    for mt, lbl in [("Myrov09_Plateau", "T3_Myrov09"), ("Curve_AUC", "T3_AUC16")]:
        r = df48m[(df48m.max_cycles == 16) & (df48m.metric == mt)].iloc[0]
        expect_in(sup_txt, f"{lbl}_GP2E", f"{r['G_P_to_E']:.2f}")
        expect_in(sup_txt, f"{lbl}_GP2E_lo", f"{r['G_P_to_E_lo']:.2f}")
        expect_in(sup_txt, f"{lbl}_GP2E_hi", f"{r['G_P_to_E_hi']:.2f}")
        expect_in(sup_txt, f"{lbl}_GE_lo", f"{abs(r['G_E_lo']):.2f}")
        expect_in(sup_txt, f"{lbl}_GE_hi", f"{r['G_E_hi']:.2f}")
        expect_in(sup_txt, f"{lbl}_dG", f"{r['Delta_M_E']:.2f}")
        expect_in(sup_txt, f"{lbl}_dG_lo", f"{r['Delta_M_E_lo']:.2f}")
        expect_in(sup_txt, f"{lbl}_dG_hi", f"{r['Delta_M_E_hi']:.2f}")
    expect_in(man_txt, "Headline_Myrov09_GP2E", "9.34")
    expect_in(man_txt, "Headline_Myrov09_GE", "0.16")
    expect_in(man_txt, "Headline_Myrov09_dG", "2.01")
    expect_in(man_txt, "Headline_AUC16_dG", "7.85")

    # Table S3d nested Ridge replacement sensitivity exact V42_EXP_A_RECOVERY.csv verification
    df42a = pd.read_csv(os.path.join(res_dir, "V42_EXP_A_RECOVERY.csv"))
    for metric, lbl in [("G_Ridge_to_RidgeE", "S3d_RidgeE"), ("G_RidgeE_to_RidgeEP", "S3d_RidgeEP")]:
        r = df42a[(df42a.scope == "dur_48s_ridge") & (df42a.metric == metric)].iloc[0]
        expect_in(sup_txt, f"{lbl}_pt", f"{r['point']*100:.2f}")
        expect_in(sup_txt, f"{lbl}_lo", f"{r['ci_lo']*100:.2f}".replace("-", "−"))
        expect_in(sup_txt, f"{lbl}_hi", f"{r['ci_hi']*100:.2f}")

    # Common-denominator contrasts archived in Table S3b
    df56 = pd.read_csv(os.path.join(res_dir, "V56_COMMON_DENOM_CONTRAST.csv"))
    for scope, metric, lbl in [
        ("dur_48s", "D_M_minus_E", "D_ME_48s"),
        ("dur_48s", "D_M_minus_N", "D_MN_48s"),
        ("pooled_all", "D_M_minus_E", "D_ME_pool"),
    ]:
        sub = df56[(df56["scope"] == scope) & (df56["metric"] == metric)]
        if len(sub):
            r = sub.iloc[0]
            expect_in(sup_txt, f"{lbl}_pt", f"{r['point_pp']:.2f}")
            expect_in(sup_txt, f"{lbl}_lo", f"{r['ci_lo_pp']:.2f}")
            expect_in(sup_txt, f"{lbl}_hi", f"{r['ci_hi_pp']:.2f}")

    df61 = pd.read_csv(os.path.join(res_dir, "V61_EXTERNAL_RISK_DECOMP.csv"))
    for metric, lbl in [("G_M_pct", "Risk_GM"), ("T1_pct", "Risk_T1"), ("T2_pct", "Risk_T2"), ("T3_pen_pct", "Risk_T3")]:
        r = df61[(df61["ref"] == "A_N") & (df61["scope"] == "dur_48s") & (df61["direction"] == "AVG") & (df61["metric"] == metric)].iloc[0]
        expect_in(sup_txt, f"{lbl}_48s", f"{r['point_pct']:.2f}")
        expect_in(sup_txt, f"{lbl}_48s_lo", f"{r['ci_lo_pct']:.2f}")
        expect_in(sup_txt, f"{lbl}_48s_hi", f"{r['ci_hi_pct']:.2f}")

    df63 = pd.read_csv(os.path.join(res_dir, "V63_WHOLE_SCALP_BAND_SUMMARY.csv"))
    for _, r in df63.iterrows():
        lbl = f"WS_{r['band']}"
        expect_in(man_txt, f"{lbl}_Q2", f"{r['Q2_E']:.3f}")
        expect_in(man_txt, f"{lbl}_GM", f"{r['G_M']:.2f}")
        expect_in(man_txt, f"{lbl}_GN", f"{r['G_N']:.2f}")
        expect_in(man_txt, f"{lbl}_GE", f"{r['G_E']:.2f}")
        expect_in(man_txt, f"{lbl}_dG", f"{r['Delta_G']:.2f}")
        expect_in(man_txt, f"{lbl}_GP2E", f"{r['G_P2E']:.2f}")

    # Duplicate-free two-sample delete-1 jackknife CIs in Main Table 3 & Table S6a (Part 2)
    # V85 matched 4-s circular 2x2 factorial & 624-cell circular jackknife checks
    df85f = pd.read_csv(os.path.join(res_dir, "V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv"))
    for sup_k, cell_k, tag in [
        ("Valid_Original", "4_NULL_BOTH", "V85_val_NN"),
        ("Valid_Original", "5_REAL_MINUS_NULL_BOTH", "V85_val_RRmNN"),
        ("Circular_Matched", "4_NULL_BOTH", "V85_circ_NN"),
        ("Circular_Matched", "5_REAL_MINUS_NULL_BOTH", "V85_circ_RRmNN"),
    ]:
        r85 = df85f[(df85f.support == sup_k) & (df85f.cell == cell_k)].iloc[0]
        expect_in(sup_txt, f"{tag}_GP2E", f"{abs(r85['G_P_to_E_mean']):.2f}")
        expect_in(sup_txt, f"{tag}_GM", f"{abs(r85['G_M_mean']):.2f}")
        expect_in(sup_txt, f"{tag}_GE", f"{abs(r85['G_E_mean']):.2f}")
        expect_in(sup_txt, f"{tag}_M_GP2E", f"{abs(r85['G_P_to_E_mean']):.2f}")
        expect_in(sup_txt, f"{tag}_M_GM", f"{abs(r85['G_M_mean']):.2f}")

    df85b = pd.read_csv(os.path.join(res_dir, "V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv"))
    for _, r in df85b.iterrows():
        lbl = f"JKC_{r['band']}"
        for txt_target, tag in ((man_txt, "M"), (sup_txt, "S")):
            expect_in(txt_target, f"{lbl}_{tag}_GP2E_lo", f"{r['G_P2E_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GP2E_hi", f"{r['G_P2E_jk_hi']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GE_lo", f"{r['G_E_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GE_hi", f"{r['G_E_jk_hi']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_dG_lo", f"{r['Delta_G_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_dG_hi", f"{r['Delta_G_jk_hi']:.2f}".replace("-", "−"))

    df84 = pd.read_csv(os.path.join(res_dir, "V84_WHOLE_SCALP_JACKKNIFE.csv"))
    for _, r in df84.iterrows():
        lbl = f"JK_{r['band']}"
        for txt_target, tag in ((man_txt, "M"), (sup_txt, "S")):
            expect_in(txt_target, f"{lbl}_{tag}_GP2E_lo", f"{r['G_P2E_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GP2E_hi", f"{r['G_P2E_jk_hi']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GE_lo", f"{r['G_E_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_GE_hi", f"{r['G_E_jk_hi']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_dG_lo", f"{r['Delta_G_jk_lo']:.2f}".replace("-", "−"))
            expect_in(txt_target, f"{lbl}_{tag}_dG_hi", f"{r['Delta_G_jk_hi']:.2f}".replace("-", "−"))

    df71 = pd.read_csv(os.path.join(res_dir, "V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv"))
    for _, r in df71.iterrows():
        lbl = f"Map_{r['predictor']}"
        expect_in(sup_txt, f"{lbl}_overall", f"{r['overall_r']:.3f}")
        expect_in(sup_txt, f"{lbl}_topo", f"{r['spatial_r_all']:.3f}")
        expect_in(sup_txt, f"{lbl}_alpha", f"{r['spatial_r_alpha']:.3f}")
        expect_in(sup_txt, f"{lbl}_beta", f"{r['spatial_r_beta']:.3f}")
        expect_in(sup_txt, f"{lbl}_raw", f"{r['subj_raw_med']:.3f}")
        expect_in(sup_txt, f"{lbl}_idio", f"{r['idio_tr_med']:.3f}")
        expect_in(sup_txt, f"{lbl}_top1", f"{r['idio_tr_top1_pct']:.1f}")
        expect_in(sup_txt, f"{lbl}_z", f"{r['idio_z_med']:.3f}")

    # 48-s occipital stress tests verified in Table S5c
    df33 = pd.read_csv(os.path.join(res_dir, "V33_GENERALITY_STRESS_TESTS.csv"))
    for _, r in df33[df33["duration_s"] == 48].iterrows():
        if "Primary" in str(r["condition"]):
            continue
        lbl = f"Stress48_{r['condition']}"
        expect_in(sup_txt, f"{lbl}_GP2A", f"{r['G_P_to_A']*100:.2f}")
        expect_in(sup_txt, f"{lbl}_GM", f"{r['G_M']*100:.2f}")
        expect_in(sup_txt, f"{lbl}_GN", f"{r['G_N']*100:.2f}")
        expect_in(sup_txt, f"{lbl}_dG", f"{r['Delta_M_A']*100:.2f}")

    df78d = pd.read_csv(os.path.join(res_dir, "V78_COHORT_DEMOGRAPHICS.csv"))
    for _, r in df78d.iterrows():
        expect_in(man_txt, f"Demo_{r['cohort']}_age", f"{r['age_mean']:.1f}")
        expect_in(man_txt, f"Demo_{r['cohort']}_fem", f"{r['female_pct']:.1f}%")
        expect_in(sup_txt, f"Demo_{r['cohort']}_n", str(int(r["final_n"])))

    df78u = pd.read_csv(os.path.join(res_dir, "V78_UNIFIED_S3G_AND_AN_AE.csv"))
    r_n2e = df78u[(df78u.scope == "dur_48s") & (df78u.metric == "G_N2E")].iloc[0]
    expect_in(sup_txt, "V78_GN2E_48s", f"{r_n2e['point']*100:.2f}")
    expect_in(sup_txt, "V78_GN2E_48s_sup", f"{r_n2e['point']*100:.2f}")
    r_s3g = df78u[(df78u.scope == "dur_48s") & (df78u.metric == "G_P_given_S")].iloc[0]
    expect_in(sup_txt, "V78_S3g_sync_lo", f"{abs(r_s3g['ci_lo']*100):.2f}")
    expect_in(sup_txt, "V78_S3g_sync_hi", f"{r_s3g['ci_hi']*100:.2f}")

    df78id = pd.read_csv(os.path.join(res_dir, "V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv"))
    r_mc = df78id[(df78id.target == "MatchedCirc_PB") & (df78id.a == "A_E") & (df78id.b == "P_circ")].iloc[0]
    expect_in(sup_txt, "V78_MC_dtop1", f"{r_mc['delta_top1_pp']:.2f}")
    expect_in(sup_txt, "V78_MC_lo", f"{r_mc['paired_ind_lo']:.2f}")
    expect_in(sup_txt, "V78_MC_hi", f"{r_mc['paired_ind_hi']:.2f}")

    df80r = pd.read_csv(os.path.join(res_dir, "V80_D_REPLACE_PAIRED.csv"))
    for scope, metric, lbl in [
        ("48", "D_rep_AE", "Drep_AE_48"),
        ("48", "D_rep_AN", "Drep_AN_48"),
        ("Pooled", "D_rep_AE", "Drep_AE_pool"),
        ("Pooled", "D_rep_AN", "Drep_AN_pool"),
    ]:
        r = df80r[(df80r.scope == scope) & (df80r.direction == "Mean") & (df80r.metric == metric)].iloc[0]
        expect_in(man_txt, f"{lbl}_pt", f"{abs(r['point']):.2f}")
        expect_in(man_txt, f"{lbl}_lo", f"{abs(r['ci_lo']):.2f}")
        expect_in(man_txt, f"{lbl}_hi", f"{r['ci_hi']:.2f}")
        expect_in(man_txt, f"{lbl}_ub", f"{r['ub95']:.2f}")

    df80u = pd.read_csv(os.path.join(res_dir, "V80_UNCALIBRATED_AUDIT.csv"))
    for scope, coh, metric, lbl in [
        ("48", "Mean", "G_uncal_E", "Uncal_E_48"),
        ("48", "Mean", "G_uncal_S19", "Uncal_S19_48"),
        ("48", "TDBRAIN", "G_uncal_E", "Uncal_E_48_TD"),
        ("48", "Dortmund", "G_uncal_E", "Uncal_E_48_DO"),
        ("Pooled", "Mean", "G_uncal_E", "Uncal_E_pool"),
        ("Pooled", "Mean", "G_uncal_S19", "Uncal_S19_pool"),
    ]:
        r = df80u[(df80u.scope == scope) & (df80u.cohort == coh) & (df80u.metric == metric)].iloc[0]
        expect_in(sup_txt, f"{lbl}_pt", f"{abs(r['point']):.2f}")
        expect_in(sup_txt, f"{lbl}_lo", f"{abs(r['ci_lo']):.2f}")
        expect_in(sup_txt, f"{lbl}_hi", f"{abs(r['ci_hi']):.2f}")

    df83 = pd.read_csv(os.path.join(res_dir, "V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv"))
    for scope, metric, lbl in [
        ("48", "G_E", "B83_GE_48"),
        ("48", "G_N", "B83_GN_48"),
        ("48", "D_rep_AE", "B83_DrepAE_48"),
        ("Pooled", "G_E", "B83_GE_pool"),
        ("Pooled", "D_rep_AE", "B83_DrepAE_pool"),
    ]:
        r = df83[(df83.scope == scope) & (df83.metric == metric)].iloc[0]
        expect_in(sup_txt, f"{lbl}_bmean", f"{abs(r['boot_mean']):.2f}")
        expect_in(sup_txt, f"{lbl}_bias", f"{abs(r['boot_bias_pp']):.2f}")
        expect_in(sup_txt, f"{lbl}_ubraw", f"{r['ub95_raw']:.2f}")
        expect_in(sup_txt, f"{lbl}_ubrec", f"{r['ub95_rec']:.2f}")

    # V86 independent-review numerical regression locks
    df86cv = pd.read_csv(os.path.join(res_dir, "V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv"))
    for sc, lbl in [("TDBRAIN_All_WithinCV", "TD_CV"), ("Dortmund_All_WithinCV", "DO_CV"),
                    ("TDBRAIN_Healthy_WithinCV", "TD_H_CV"), ("CrossCohort_TDBRAIN_Adult_ge18_vs_Dortmund", "Adult_XC")]:
        rv = df86cv[df86cv.scope == sc].iloc[0]
        expect_in(sup_txt, f"V86_{lbl}_GE", f"{abs(rv['G_E']):.2f}")
        expect_in(sup_txt, f"V86_{lbl}_dG", f"{rv['Delta_G']:.2f}")
    df86m = pd.read_csv(os.path.join(res_dir, "V86_MAP_RECONSTRUCTION_JACKKNIFE.csv"))
    for tgt, itm, lbl in [("Valid_PB", "A_E", "V86_Val_AE"), ("Valid_PB", "A_E_minus_P", "V86_Val_dP"),
                          ("MatchedCirc_PB", "A_E", "V86_Circ_AE"), ("MatchedCirc_PB", "A_E_minus_P", "V86_Circ_dP")]:
        rm = df86m[(df86m.target == tgt) & (df86m.item == itm)].iloc[0]
        expect_in(sup_txt, f"{lbl}_sp", f"{abs(rm['spatial_r_all']):.3f}")
        expect_in(sup_txt, f"{lbl}_ovr", f"{abs(rm['overall_r']):.3f}")
    expect_in(sup_txt, "S1c_fixed_4s", "0.9926")
    expect_in(sup_txt, "S1c_fixed_48s", "0.9985")

    print(f"[AUDIT 4] Numerical cross-check PASSED ({len(checks)} manuscript/supplementary values verified against canonical CSVs)", flush=True)


def audit_html_and_docx(html_path, docx_path):
    with open(html_path, "r", encoding="utf-8") as f:
        h_txt = f.read()
    bad_hrefs = re.findall(r'href="[^"]*[),;.]"', h_txt)
    assert not bad_hrefs, f"Malformed href trailing punctuation in {html_path}: {bad_hrefs}"
    bad_subs = re.findall(r"<su[bp]>(?:\s+[^<]*|[^<]*\s+)</su[bp]>", h_txt)
    assert not bad_subs, f"Trailing/leading space in sub/sup tag in {html_path}: {bad_subs}"

    doc = Document(docx_path)
    xml_str = etree.tostring(doc.element.body, encoding="unicode")
    n_eq = xml_str.count("<m:oMathPara")
    n_acc = xml_str.count("<m:acc")
    n_bar = xml_str.count("<m:bar>")
    n_nary = xml_str.count("<m:nary")
    n_abs_d = xml_str.count('begChr m:val="|"')

    bad_docx_subs = []
    texts = []
    for p in doc.paragraphs:
        texts.append(p.text)
        for r in p.runs:
            if (r.font.subscript or r.font.superscript) and (r.text != r.text.strip()):
                bad_docx_subs.append(repr(r.text))
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    texts.append(p.text)
                    for r in p.runs:
                        if (r.font.subscript or r.font.superscript) and (r.text != r.text.strip()):
                            bad_docx_subs.append(repr(r.text))
    assert not bad_docx_subs, f"Trailing/leading space in DOCX sub/sup run in {docx_path}: {bad_docx_subs[:10]}"

    joined = "\n".join(texts)
    assert "$" not in joined, f"Raw '$' leaked in DOCX {docx_path}"
    assert "**" not in joined, f"Raw '**' leaked in DOCX {docx_path}"
    assert "`" not in joined, f"Raw backtick '`' leaked in DOCX {docx_path}"
    assert "`" not in h_txt, f"Raw backtick '`' leaked in HTML {html_path}"
    assert "\\widehat" not in joined and "\\tilde" not in joined and "\\bar{" not in joined, \
        f"Raw LaTeX command leaked in DOCX {docx_path}"
    print(f"  [AUDIT 5] HTML+OMML [{os.path.basename(docx_path)}]: eqs={n_eq}, acc={n_acc}, overbar={n_bar}, nary={n_nary}, outer_|·|={n_abs_d}, hrefs=CLEAN, sub/sup=CLEAN, backticks=0", flush=True)

    # AUDIT 8: OMML <m:nary> operand & prime base integrity
    ns = {"m": v66.M_NS}
    empty_nary = 0
    for nr in doc.element.body.findall(".//m:nary", ns):
        e_el = nr.find("m:e", ns)
        e_txt = "".join(t.text or "" for t in e_el.findall(".//m:t", ns)) if e_el is not None else ""
        if not e_txt.strip():
            empty_nary += 1
    bad_prime_sub = 0
    for ssub in doc.element.body.findall(".//m:sSub", ns):
        e_el = ssub.find("m:e", ns)
        e_txt = "".join(t.text or "" for t in e_el.findall(".//m:t", ns)).strip() if e_el is not None else ""
        if e_txt in ("'", "′"):
            bad_prime_sub += 1
    assert empty_nary == 0, f"Found {empty_nary} empty <m:nary> operands in {docx_path}!"
    assert bad_prime_sub == 0, f"Found {bad_prime_sub} <m:sSub> with prime base in {docx_path}!"
    # AUDIT 11: Every OMML equation table has exact non-clipping gridCols=['8424','936'] and tcWs=['8424','936']
    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    w_tag = f"{{{W_NS}}}"
    eq_tbl_count = 0
    for tbl in doc.tables:
        txml = etree.tostring(tbl._tbl, encoding="unicode")
        if "oMathPara" in txml:
            eq_tbl_count += 1
            gcols = [el.attrib.get(w_tag + "w") for el in tbl._tbl.findall(f".//{w_tag}gridCol")]
            tcws = [el.attrib.get(w_tag + "w") for el in tbl._tbl.findall(f".//{w_tag}tcW")]
            assert gcols == ["8424", "936"], f"Equation table gridCols mismatch in {docx_path}: {gcols}"
            assert tcws == ["8424", "936"], f"Equation table tcWs mismatch in {docx_path}: {tcws}"
    print(f"  [AUDIT 8+11] OMML operand/prime/eq-table [{os.path.basename(docx_path)}]: empty_nary={empty_nary}, bad_prime_sub={bad_prime_sub}, eq_tables={eq_tbl_count} (8424/936 dxa CLEAN)", flush=True)


INDIVIDUAL_CSVS_EXCLUDED = {
    "ANALYTIC_DURATION_RAW.csv",
    "ANALYTIC_ESTIMATOR_RESULTS.csv",
    "AVERAGING_INTERMEDIATE_RAW.csv",
    "DURATION_SCALING_RAW.csv",
    "PHASE_MARGINALIZATION_RESULTS.csv",
    "PHASE_RANDOMIZATION_RESULTS.csv",
    "SPECTRAL_TRANSPLANTATION_RESULTS.csv",
    "V19_DURATION_FILTERED_RAW.csv",
    "V19_EPOCH_COUNTS.csv",
    "V30_DECOMPOSITION_RAW.csv",
    "V36_SHAPLEY_RAW.csv",
    "V37_HIGH_K_SURROGATE_SEPARATION.csv",
    "V42_EXP_C_CONSTRUCTIVE_PAIRS.csv",
}


SUPERSEDED_SCRIPTS_EXCLUDED = {
    # Historical manuscript build scripts (superseded by v83_build_and_audit_v32.py)
    "v35_build_manuscript_v13.py",
    "v44_build_manuscript_v15.py",
    "v47_build_manuscript_v16.py",
    "v50_build_manuscript_v17.py",
    "v52_build_manuscript_v18.py",
    "v55_build_manuscript_v19.py",
    "v58_build_manuscript_v20.py",
    "v60_build_manuscript_v21.py",
    "v70_build_manuscript_v23.py",
    "v73_build_manuscript_v24.py",
    "v74_build_and_audit_v25.py",
    "v75_build_and_audit_v26.py",
    "v76_build_and_audit_v27.py",
    "v77_build_and_audit_v28.py",
    "v79_build_and_audit_v29.py",
    "v81_build_and_audit_v30.py",
    "v82_build_and_audit_v31.py",
    # Historical figure scripts (superseded by final publication figure scripts)
    "v34_publication_figures.py",
    "v40_publication_figures_v14.py",
    "v43_publication_figures_v15.py",
    "v46_publication_figures_v16.py",
    "v49_update_fig1_v17.py",
    "v54_publication_figures_v19.py",
    "v57_figure2_v20.py",
    "v69_figures_v23.py",
}


def build_code_package_zip():
    zip_path = os.path.join(b.MAN_DIR, "SPECTRAL_ORIGIN_CODE_PACKAGE_v32.zip")
    code_dir = os.path.join(V13_ROOT, "06_code")
    res_dir = os.path.join(V13_ROOT, "04_results")
    parent_code_dir = os.path.join(PROJ_ROOT, "code")
    helper_files = [
        "pacf_core_v7.py",
        "pdr_core.py",
        "v12_1_gauss_channels.py",
        "v14_phase_randomization.py",
        "v14_transplantation.py",
    ]

    final_figs = [
        "FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION.pdf", "FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION.png",
        "FIG1_V21_NONIDENTIFIABILITY.pdf", "FIG1_V21_NONIDENTIFIABILITY.png",
        "FIG2_V22_UNIFIED_INTERVENTION.pdf", "FIG2_V22_UNIFIED_INTERVENTION.png",
        "FIG4_V24_DUAL_MECHANISM.pdf", "FIG4_V24_DUAL_MECHANISM.png",
        "FIG5_V22_WHOLE_SCALP_GENERALIZATION.pdf", "FIG5_V22_WHOLE_SCALP_GENERALIZATION.png",
        "FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION.pdf", "FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION.png",
        "FIG_S1_V32_GAUSSIAN_APPROXIMATION.pdf", "FIG_S1_V32_GAUSSIAN_APPROXIMATION.png",
        "FIG_S1_V18_TRANSPLANTATION.pdf", "FIG_S1_V18_TRANSPLANTATION.png",
        "FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.pdf", "FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.png",
        "FIG_S4_V22_LIFETIME_VS_AUC.pdf", "FIG_S4_V22_LIFETIME_VS_AUC.png",
    ]
    n_files = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for doc_fn in ["README.md", "CHANGELOG.md", "LICENSE", "requirements.txt"]:
            p = os.path.join(V13_ROOT, doc_fn)
            if os.path.exists(p):
                zf.write(p, arcname=doc_fn)
                n_files += 1
        for hf in helper_files:
            hp = os.path.join(parent_code_dir, hf)
            assert os.path.exists(hp), f"Required helper module missing on disk: {hp}"
            zf.write(hp, arcname=f"code/{hf}")
            n_files += 1
        for fn in sorted(os.listdir(code_dir)):
            if fn.endswith(".py") and fn not in SUPERSEDED_SCRIPTS_EXCLUDED:
                zf.write(os.path.join(code_dir, fn), arcname=f"06_code/{fn}")
                n_files += 1
        for fn in sorted(os.listdir(res_dir)):
            if fn.endswith(".csv") and fn not in INDIVIDUAL_CSVS_EXCLUDED:
                zf.write(os.path.join(res_dir, fn), arcname=f"04_results/{fn}")
                n_files += 1
        for fn in final_figs:
            p = os.path.join(res_dir, fn)
            if os.path.exists(p):
                zf.write(p, arcname=f"figures/{fn}")
                n_files += 1
    sz_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Built Code Archive: {zip_path} ({n_files} files, {sz_mb:.2f} MB)", flush=True)
    return zip_path


def audit_zip_local_imports(zip_path):
    code_dir = os.path.join(V13_ROOT, "06_code")
    parent_code_dir = os.path.join(PROJ_ROOT, "code")
    missing_local = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        py_entries = [n for n in zf.namelist() if n.endswith(".py")]
        archived_mods = {os.path.splitext(os.path.basename(n))[0] for n in py_entries}
        for rel in py_entries:
            src = zf.read(rel).decode("utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module.split(".")[0]]
                for mod in mods:
                    if mod in archived_mods:
                        continue
                    in_parent = os.path.exists(os.path.join(parent_code_dir, f"{mod}.py"))
                    in_06 = os.path.exists(os.path.join(code_dir, f"{mod}.py"))
                    if in_parent or in_06:
                        missing_local.append((rel, mod))
    print(f"[AUDIT 9] ZIP AST local-import closure: {len(py_entries)} .py files checked, {len(missing_local)} missing local helpers", flush=True)
    assert not missing_local, f"Missing local helper modules in ZIP: {missing_local}"


def audit_csv_filenames_in_zip(zip_path):
    """AUDIT 6: Confirm ZERO internal versioned filenames in published prose AND all canonical CSVs exist in ZIP."""
    leaked = []
    for fn in ["MANUSCRIPT_v32.md", "SUPPLEMENTARY_v32.md"]:
        with open(os.path.join(b.MAN_DIR, fn), "r", encoding="utf-8") as f:
            txt = f.read()
        bad_csv = re.findall(r"\bV\d{2}_[A-Za-z0-9_]+\.csv\b", txt)
        bad_py = re.findall(r"\bv\d{2}_[a-z0-9_]+\.py\b", txt)
        bad_tag = re.findall(r"`V\d{2}`", txt)
        if bad_csv or bad_py or bad_tag:
            leaked.append((fn, bad_csv, bad_py, bad_tag))
    assert not leaked, f"Internal versioned filenames leaked into published docs: {leaked}"

    canonical_csvs = {
        "V31_PARAMETRIC_REGIMES.csv", "V33_GENERALITY_STRESS_TESTS.csv",
        "V38_2X2_FACTORIAL_50REP_RAW.csv", "V42_EXP_A_RECOVERY.csv",
        "V48_CONSTANT_POWER_AUDIT.csv", "V48_MYROV09_MULTIRANGE.csv",
        "V63_WHOLE_SCALP_FREQ_SUMMARY.csv", "V71_IDIOSYNCRATIC_PAIRED_COMPARISONS.csv",
        "V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv", "V71_WHOLE_SCALP_BAND_BC_CI.csv",
        "V71_WHOLE_SCALP_FREQ_BC_CI.csv", "V78_COHORT_DEMOGRAPHICS.csv",
        "V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv", "V78_UNIFIED_S3G_AND_AN_AE.csv",
        "V78_WHOLE_SCALP_FWER_AND_AN_AE.csv", "V80_UNCALIBRATED_AUDIT.csv",
        "V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv", "V84_WHOLE_SCALP_JACKKNIFE.csv",
        "V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv", "V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv",
        "V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv", "V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv",
        "V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv", "V86_MAP_RECONSTRUCTION_JACKKNIFE.csv",
        "V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv",
    }
    with open(os.path.join(V13_ROOT, "README.md"), "r", encoding="utf-8") as f:
        readme_txt = f.read()
    # Check aggregate CSVs explicitly listed in README (excluding Mode-2 raw/excluded intermediates)
    readme_csvs = {c for c in re.findall(r"\b[A-Za-z0-9_]+\.csv\b", readme_txt) if c not in INDIVIDUAL_CSVS_EXCLUDED}
    required = canonical_csvs | readme_csvs
    with zipfile.ZipFile(zip_path, "r") as zf:
        archived_basenames = {os.path.basename(n) for n in zf.namelist()}
    missing = sorted(c for c in required if c not in archived_basenames)
    print(f"[AUDIT 6] Internal filename scrub CLEAN (0 leaked in MS/SI); ZIP CSV integrity: {len(required)} canonical/README CSVs checked, {len(missing)} missing", flush=True)
    assert not missing, f"Canonical/README CSVs missing from ZIP: {missing}"


def format_unnumbered_refs_html_and_pdf(html_path, pdf_path, browser):
    """Wrap unnumbered reference paragraphs under References / Supplementary Reference in .ref-item hanging indents."""
    with open(html_path, "r", encoding="utf-8") as f:
        h = f.read()
    m = re.search(r"(<h2[^>]*>(?:References|Supplementary Reference)</h2>\s*)(.*?)(</body>)", h, flags=re.S)
    if not m:
        return
    sec_html = m.group(2)
    sec_html_new = re.sub(r"<p[^>]*>(.*?)</p>", r'<div class="ref-item">\1</div>', sec_html, flags=re.S)
    if sec_html_new == sec_html:
        return
    h_new = h[:m.start(2)] + sec_html_new + h[m.end(2):]
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(h_new)
    import subprocess
    subprocess.run([
        browser, "--headless=new", "--disable-gpu", "--no-sandbox",
        f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer",
        "file:///" + html_path.replace("\\", "/")
    ], check=True)
    print(f"Applied hanging indents to References & re-rendered PDF: {pdf_path} ({os.path.getsize(pdf_path)//1024} KB)", flush=True)


def format_unnumbered_refs_docx(docx_path):
    """Apply 0.32-in hanging indent, left alignment, and 9.1 pt font to unnumbered reference paragraphs in DOCX."""
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    doc = Document(docx_path)
    in_refs = False
    changed = 0
    for p in doc.paragraphs:
        t = p.text.strip()
        if t in ("References", "Supplementary Reference"):
            in_refs = True
            continue
        if in_refs and t:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.32)
            p.paragraph_format.space_after = Pt(3.5)
            for r in p.runs:
                r.font.size = Pt(9.1)
            changed += 1
    if changed:
        doc.save(docx_path)
        print(f"Applied DOCX hanging indent to {changed} reference entries in {os.path.basename(docx_path)}", flush=True)


def fix_docx_eq_tables(docx_path):
    """Explicitly set tblW, tblLayout=fixed, tblGrid=[8424,936], tcW=[8424,936], and zero side margins on OMML equation tables."""
    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    w = f"{{{W_NS}}}"
    doc = Document(docx_path)
    fixed = 0
    for tbl in doc.tables:
        if "oMathPara" not in etree.tostring(tbl._tbl, encoding="unicode"):
            continue
        tblPr = tbl._tbl.find(w + "tblPr")
        if tblPr is None:
            tblPr = etree.Element(w + "tblPr")
            tbl._tbl.insert(0, tblPr)
        for tag in ("tblW", "tblLayout", "tblCellMar"):
            old = tblPr.find(w + tag)
            if old is not None:
                tblPr.remove(old)
        tblW = etree.SubElement(tblPr, w + "tblW")
        tblW.set(w + "w", "9360")
        tblW.set(w + "type", "dxa")
        tblLayout = etree.SubElement(tblPr, w + "tblLayout")
        tblLayout.set(w + "type", "fixed")
        tblCellMar = etree.SubElement(tblPr, w + "tblCellMar")
        for side in ("left", "right"):
            el = etree.SubElement(tblCellMar, w + side)
            el.set(w + "w", "0")
            el.set(w + "type", "dxa")
        tblGrid = tbl._tbl.find(w + "tblGrid")
        if tblGrid is not None:
            gcols = tblGrid.findall(w + "gridCol")
            if len(gcols) == 2:
                gcols[0].set(w + "w", "8424")
                gcols[1].set(w + "w", "936")
        tr = tbl._tbl.find(w + "tr")
        if tr is not None:
            tcs = tr.findall(w + "tc")
            if len(tcs) == 2:
                for tc, width in zip(tcs, ("8424", "936")):
                    tcPr = tc.find(w + "tcPr")
                    if tcPr is None:
                        tcPr = etree.Element(w + "tcPr")
                        tc.insert(0, tcPr)
                    old_tcW = tcPr.find(w + "tcW")
                    if old_tcW is not None:
                        tcPr.remove(old_tcW)
                    tcW = etree.SubElement(tcPr, w + "tcW")
                    tcW.set(w + "w", width)
                    tcW.set(w + "type", "dxa")
        fixed += 1
    if fixed:
        doc.save(docx_path)
        print(f"Fixed {fixed} OMML equation table grid/column widths (8424/936 dxa) in {os.path.basename(docx_path)}", flush=True)


def audit_zip_no_individual_data(zip_path):
    """AUDIT 12: Guarantee zero participant-level CSVs, zero sub- IDs across ALL text files, and zero ID columns inside the public ZIP."""
    id_col_pat = re.compile(r"^(subject|participant|recipient|donor|phase_donor|sub_id|subj|id)$", re.I)
    sub_csv_pat = re.compile(r"\bsub-[A-Za-z0-9_]+\b")
    sub_num_pat = re.compile(r"\bsub-\d{4,}\b")
    violations = []
    n_csv = 0
    n_text = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith((".csv", ".py", ".md", ".txt")):
                continue
            txt = zf.read(name).decode("utf-8", errors="ignore")
            if name.endswith(".csv"):
                n_csv += 1
                bn = os.path.basename(name)
                if bn in INDIVIDUAL_CSVS_EXCLUDED:
                    violations.append((name, "excluded_filename"))
                    continue
                header = txt.splitlines()[0] if txt else ""
                cols = [c.strip().strip('"') for c in header.split(",")]
                bad_cols = [c for c in cols if id_col_pat.match(c)]
                if bad_cols:
                    violations.append((name, f"id_cols={bad_cols}"))
                if sub_csv_pat.search(txt):
                    violations.append((name, "contains_sub_id"))
            else:
                n_text += 1
                if sub_num_pat.search(txt):
                    violations.append((name, "contains_numeric_sub_id"))
    print(f"[AUDIT 12] Public ZIP de-identification scrub: {n_csv} CSVs + {n_text} code/doc files checked, {len(violations)} violations", flush=True)
    assert not violations, f"Participant-level data leaked into public ZIP: {violations}"


def build_submission_ready_folder(browser):
    """Assemble clean unversioned Editorial Manager upload bundle under 08_manuscript/NEUROIMAGE_SUBMISSION_READY/."""
    import shutil
    ready_dir = os.path.join(b.MAN_DIR, "NEUROIMAGE_SUBMISSION_READY")
    fig_out = os.path.join(ready_dir, "Figures")
    os.makedirs(fig_out, exist_ok=True)
    res_dir = os.path.join(V13_ROOT, "04_results")

    # Build fresh Declaration of Competing Interests docx/pdf
    coi_md = os.path.join(b.MAN_DIR, "DECLARATION_OF_COMPETING_INTERESTS_v32.md")
    coi_html = os.path.join(b.MAN_DIR, "DECLARATION_OF_COMPETING_INTERESTS_v32.html")
    coi_pdf = os.path.join(b.MAN_DIR, "DECLARATION_OF_COMPETING_INTERESTS_v32.pdf")
    coi_docx = os.path.join(b.MAN_DIR, "DECLARATION_OF_COMPETING_INTERESTS_v32.docx")
    b.build_html_and_pdf(coi_md, coi_html, coi_pdf, "Declaration of Competing Interest", browser)
    v66.build_docx_omml(coi_md, coi_docx)

    copies = [
        ("MANUSCRIPT_v32.docx", "Manuscript.docx"),
        ("MANUSCRIPT_v32.pdf", "Manuscript.pdf"),
        ("SUPPLEMENTARY_v32.docx", "Supplementary_Information.docx"),
        ("SUPPLEMENTARY_v32.pdf", "Supplementary_Information.pdf"),
        ("COVER_LETTER_NEUROIMAGE_v32.docx", "Cover_Letter.docx"),
        ("COVER_LETTER_NEUROIMAGE_v32.pdf", "Cover_Letter.pdf"),
        ("HIGHLIGHTS_NEUROIMAGE_v32.docx", "Highlights.docx"),
        ("HIGHLIGHTS_NEUROIMAGE_v32.txt", "Highlights.txt"),
        ("DECLARATION_OF_COMPETING_INTERESTS_v32.docx", "Declaration_of_Competing_Interests.docx"),
        ("DECLARATION_OF_COMPETING_INTERESTS_v32.pdf", "Declaration_of_Competing_Interests.pdf"),
    ]
    for src_fn, dst_fn in copies:
        shutil.copy2(os.path.join(b.MAN_DIR, src_fn), os.path.join(ready_dir, dst_fn))

    # Clean any stale files in Figures/ before copying the exact 10-figure (20-file) set
    for old_f in os.listdir(fig_out):
        old_p = os.path.join(fig_out, old_f)
        if os.path.isfile(old_p):
            os.remove(old_p)

    fig_map = [
        ("FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION", "Figure_1"),
        ("FIG1_V21_NONIDENTIFIABILITY", "Figure_2"),
        ("FIG2_V22_UNIFIED_INTERVENTION", "Figure_3"),
        ("FIG5_V22_WHOLE_SCALP_GENERALIZATION", "Figure_4"),
        ("FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION", "Figure_5"),
        ("FIG_S1_V32_GAUSSIAN_APPROXIMATION", "Figure_S1"),
        ("FIG_S1_V18_TRANSPLANTATION", "Figure_S2"),
        ("FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK", "Figure_S3"),
        ("FIG4_V24_DUAL_MECHANISM", "Figure_S4"),
        ("FIG_S4_V22_LIFETIME_VS_AUC", "Figure_S5"),
    ]
    for stem, dst_stem in fig_map:
        for ext in (".pdf", ".png"):
            shutil.copy2(os.path.join(res_dir, stem + ext), os.path.join(fig_out, dst_stem + ext))
    print(f"Built clean Editorial Manager upload bundle: {ready_dir} ({len(copies)} docs + {len(fig_map)*2} figure files)", flush=True)


def audit_prose_readability():
    """AUDIT 13: Enforce breathable paragraph length, minimal em-dashes, and zero banned AI clichés."""
    man_txt = open(os.path.join(b.MAN_DIR, "MANUSCRIPT_v32.md"), "r", encoding="utf-8").read()
    cov_txt = open(os.path.join(b.MAN_DIR, "COVER_LETTER_NEUROIMAGE_v32.md"), "r", encoding="utf-8").read()

    banned = ["crucially", "notably", "importantly", "remarkably", "strikingly", "mysterious", "unannounced", "foundational"]
    hits = []
    for label, txt in [("MANUSCRIPT", man_txt), ("COVER_LETTER", cov_txt)]:
        body = txt.split("## References")[0] if "## References" in txt else txt
        for w in banned:
            if re.search(rf"\b{w}\b", body, flags=re.I):
                hits.append((label, w))
    assert not hits, f"[AUDIT 13] Banned AI clichés found: {hits}"

    blocks, cur = [], []
    for ln in man_txt.splitlines():
        if not ln.strip():
            if cur:
                blocks.append(" ".join(cur))
                cur = []
        else:
            cur.append(ln.strip())
    if cur:
        blocks.append(" ".join(cur))

    long_paras = []
    prose_em = 0
    max_w = 0
    n_prose = 0
    for blk in blocks:
        if blk.startswith("## References"):
            break
        if blk.startswith(("#", "|", "$$", "![", "---", "**Figure", "**Table", "†*Note", "**Running", "**Authors", "**Affil", r"\*Corresp", "**Keywords")):
            continue
        n_prose += 1
        wc = len(blk.split())
        if wc > max_w:
            max_w = wc
        if wc > 190:
            long_paras.append((wc, blk[:60]))
        prose_em += blk.count("—")

    print(f"[AUDIT 13] Prose readability gate: {n_prose} paragraphs, max={max_w} words (limit <=190), prose em-dashes={prose_em} (limit <=1), banned clichés=0", flush=True)
    assert not long_paras, f"[AUDIT 13] Prose paragraphs > 190 words: {long_paras}"
    assert prose_em <= 1, f"[AUDIT 13] Too many prose em-dashes: {prose_em}"


def add_docx_line_and_page_numbers(docx_path, enable_line_numbers=False):
    """Add centered PAGE field in footer (and schema-valid continuous line numbering for Manuscript)."""
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    w = f"{{{W_NS}}}"
    doc = Document(docx_path)
    for sec in doc.sections:
        sec.different_first_page_header_footer = False
        fp = sec.footer.paragraphs[0]
        fp.text = ""
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
        r._r.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
        r._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
        r._r.append(parse_xml(f'<w:t {nsdecls("w")}>1</w:t>'))
        r._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

        if enable_line_numbers:
            sectPr = sec._sectPr
            old_ln = sectPr.find(w + "lnNumType")
            if old_ln is not None:
                sectPr.remove(old_ln)
            ln_el = parse_xml(f'<w:lnNumType {nsdecls("w")} w:countBy="1" w:restart="continuous" w:distance="240"/>')
            pgMar = sectPr.find(w + "pgMar")
            if pgMar is not None:
                pgMar.addnext(ln_el)
            else:
                sectPr.append(ln_el)

    if enable_line_numbers:
        ppr_after = {w + t for t in ("pBdr", "shd", "tabs", "spacing", "ind", "contextualSpacing", "jc", "rPr")}
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        pPr = p._p.get_or_add_pPr()
                        if pPr.find(w + "suppressLineNumbers") is not None:
                            continue
                        sup_el = parse_xml(f'<w:suppressLineNumbers {nsdecls("w")}/>')
                        inserted = False
                        for idx, child in enumerate(pPr):
                            if child.tag in ppr_after:
                                pPr.insert(idx, sup_el)
                                inserted = True
                                break
                        if not inserted:
                            pPr.append(sup_el)
    doc.save(docx_path)
    tag = "PAGE + continuous line numbers" if enable_line_numbers else "PAGE"
    print(f"Added DOCX footer {tag} to {os.path.basename(docx_path)}", flush=True)


def audit_zip_no_hardcoded_paths(zip_path):
    """AUDIT 14: Guarantee zero hardcoded developer machine paths inside any .py, .md, or .txt in the public ZIP."""
    pat = re.compile(r"[dD]:[/\\](?:project|tdbrain)", re.I)
    violations = []
    n_scanned = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith((".py", ".md", ".txt")):
                continue
            n_scanned += 1
            txt = zf.read(name).decode("utf-8", errors="ignore")
            hits = pat.findall(txt)
            if hits:
                violations.append((name, hits))
    print(f"[AUDIT 14] Hardcoded developer-path scrub: {n_scanned} code/doc files checked, {len(violations)} violations", flush=True)
    assert not violations, f"Hardcoded developer paths found in public ZIP: {violations}"


def main():
    build_supplementary_v32()
    audit_abstract_highlights_and_refs()
    audit_prose_readability()
    audit_supplementary_citations_and_order()
    audit_numerical_crosscheck()

    browser = b.find_browser()
    print(f"Using browser for PDF: {browser}", flush=True)
    jobs = [
        ("MANUSCRIPT_v32.md", "MANUSCRIPT_v32", "Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG"),
        ("SUPPLEMENTARY_v32.md", "SUPPLEMENTARY_v32", "Supplementary Information — Epoch-Resolved Fourier Magnitudes Predict Phase Persistence in Human Resting-State EEG"),
        ("COVER_LETTER_NEUROIMAGE_v32.md", "COVER_LETTER_NEUROIMAGE_v32", "Cover Letter — NeuroImage (v32)"),
        ("HIGHLIGHTS_NEUROIMAGE_v32.md", "HIGHLIGHTS_NEUROIMAGE_v32", "Highlights — NeuroImage (v32)"),
    ]
    for md_name, stem, title in jobs:
        md_path = os.path.join(b.MAN_DIR, md_name)
        html_path = os.path.join(b.MAN_DIR, f"{stem}.html")
        pdf_path = os.path.join(b.MAN_DIR, f"{stem}.pdf")
        docx_path = os.path.join(b.MAN_DIR, f"{stem}.docx")
        b.build_html_and_pdf(md_path, html_path, pdf_path, title, browser)
        format_unnumbered_refs_html_and_pdf(html_path, pdf_path, browser)
        v66.build_docx_omml(md_path, docx_path)
        fix_docx_eq_tables(docx_path)
        format_unnumbered_refs_docx(docx_path)
        if stem == "MANUSCRIPT_v32":
            add_docx_line_and_page_numbers(docx_path, enable_line_numbers=True)
        elif stem == "SUPPLEMENTARY_v32":
            add_docx_line_and_page_numbers(docx_path, enable_line_numbers=False)
        audit_html_and_docx(html_path, docx_path)
    zip_path = build_code_package_zip()
    audit_csv_filenames_in_zip(zip_path)
    audit_zip_local_imports(zip_path)
    audit_zip_no_individual_data(zip_path)
    audit_zip_no_hardcoded_paths(zip_path)
    build_submission_ready_folder(browser)
    print("ALL 14 v32 AUDITS PASSED & FINAL FROZEN DOCX/PDF/HTML/HIGHLIGHTS/CODE ARCHIVE/SUBMISSION-READY PACKAGES BUILT SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
