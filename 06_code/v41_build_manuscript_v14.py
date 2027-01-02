# -*- coding: utf-8 -*-
"""v41 Camera-ready DOCX & PDF builder for SPECTRAL_ORIGIN_v13 / v14 submission package.

Builds:
  - 08_manuscript/MANUSCRIPT_v14.docx & .pdf (& .html)
  - 08_manuscript/SUPPLEMENTARY_v14.docx & .pdf (& .html)
  - 08_manuscript/COVER_LETTER_NEUROIMAGE.docx & .pdf (& .html)

Features:
  - Display equations ($$...$$) rendered at 300 DPI via Matplotlib STIX mathtext and embedded in BOTH DOCX and PDF.
  - Inline LaTeX ($...$) converted cleanly to proper HTML <sub>/<sup> and DOCX superscript/subscript runs.
  - Zero raw '$', '**', or LaTeX command leaks verified by automated audit.
  - NeuroImage-style clean academic typography, horizontal-rule tables, and embedded 300-DPI figures.
"""
import os
import re
import html
import hashlib
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN_DIR = os.path.join(V13_ROOT, "08_manuscript")
EQ_DIR = os.path.join(MAN_DIR, "_eq_renders_v14")
os.makedirs(EQ_DIR, exist_ok=True)

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def find_browser():
    for p in CHROME_CANDIDATES:
        if os.path.exists(p):
            return p
    raise RuntimeError("Neither Chrome nor Edge found for headless PDF printing.")


# ---------------------------------------------------------------------------
# 1. Display equation PNG renderer (STIX / Computer Modern via Matplotlib)
# ---------------------------------------------------------------------------
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"


def render_display_eq_png(latex_body, tag=""):
    """Render a display equation (without $$) to a tight 300-DPI PNG and return (path, width_inches)."""
    s = latex_body.strip()
    s = s.replace(r"\tfrac", r"\frac")
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = s.replace(r"\text{", r"\mathrm{")
    s = s.replace(r"\bigl", "").replace(r"\bigr", "")
    s = s.replace(r"\Bigl", "").replace(r"\Bigr", "")
    s = s.replace(r"\,", " ")
    s = s.replace(r"\!", "")
    s = s.replace(r"\qquad", r"\;\;\;\;\;\;")
    s = s.replace(r"\quad", r"\;\;\;")
    s = re.sub(r"\\tag\{([^}]*)\}", "", s).strip()

    key = hashlib.md5((s + "|" + tag).encode("utf-8")).hexdigest()[:12]
    out_png = os.path.join(EQ_DIR, f"eq_{key}.png")

    fig = plt.figure(figsize=(8.0, 1.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    txt = ax.text(0.5, 0.5, f"${s}$", ha="center", va="center", fontsize=13.2, color="#111111")
    fig.canvas.draw()
    bbox = txt.get_window_extent(renderer=fig.canvas.get_renderer())
    w_in = max(bbox.width / 300.0 + 0.25, 1.2)
    h_in = max(bbox.height / 300.0 + 0.18, 0.35)
    plt.close(fig)

    fig2 = plt.figure(figsize=(w_in, h_in), dpi=300)
    fig2.patch.set_facecolor("white")
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.axis("off")
    ax2.text(0.5, 0.5, f"${s}$", ha="center", va="center", fontsize=13.2, color="#111111")
    fig2.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig2)
    return out_png, min(w_in * 0.85, 5.8)


# ---------------------------------------------------------------------------
# 2. Inline LaTeX -> structured rich-text tokens -> HTML / DOCX
# ---------------------------------------------------------------------------
LATEX_SYMBOLS = [
    (r"\\mathbb\{E\}", "E"),
    (r"\\mathbb\{R\}", "R"),
    (r"\\mathbb\{C\}", "C"),
    (r"\\mathcal\{CN\}", "CN"),
    (r"\\mathcal\{GP\}", "GP"),
    (r"\\mathcal\{N\}", "N"),
    (r"\\operatorname\{([A-Za-z0-9_.\-]+)\}", r"\1"),
    (r"\\mathrm\{([A-Za-z0-9_.\-]+)\}", r"\1"),
    (r"\\mathbf\{([^}]*)\}", r"\1"),
    (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\bar\{E\}", "Ē"),
    (r"\\bar\{S\}", "S̄"),
    (r"\\bar\{W\}", "W̄"),
    (r"\\bar\{C\}", "C̄"),
    (r"\\bar\{\\Delta\}", "Δ̄"),
    (r"\\hat\{Y\}", "Ŷ"),
    (r"\\hat\{P\}", "P̂"),
    (r"\\hat\{C\}", "Ĉ"),
    (r"\\hat\{\\rho\}", "ρ̂"),
    (r"\\tilde\{W\}", "W̃"),
    (r"\\tilde\{S\}", "S̃"),
    (r"\\Delta", "Δ"),
    (r"\\Sigma", "Σ"),
    (r"\\Psi", "Ψ"),
    (r"\\Phi", "Φ"),
    (r"\\Gamma", "Γ"),
    (r"\\Theta", "Θ"),
    (r"\\rho", "ρ"),
    (r"\\tau", "τ"),
    (r"\\omega", "ω"),
    (r"\\sigma", "σ"),
    (r"\\lambda", "λ"),
    (r"\\gamma", "γ"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\theta", "θ"),
    (r"\\phi", "φ"),
    (r"\\pi", "π"),
    (r"\\mu", "μ"),
    (r"\\delta", "δ"),
    (r"\\partial", "∂"),
    (r"\\int", "∫"),
    (r"\\infty", "∞"),
    (r"\\rightarrow|\\to\b", "→"),
    (r"\\leftarrow", "←"),
    (r"\\Rightarrow", "⇒"),
    (r"\\ge\b|\\geq\b", "≥"),
    (r"\\le\b|\\leq\b", "≤"),
    (r"\\neq\b|\\ne\b", "≠"),
    (r"\\approx", "≈"),
    (r"\\equiv", "≡"),
    (r"\\propto", "∝"),
    (r"\\times", "×"),
    (r"\\pm", "±"),
    (r"\\cdot", "·"),
    (r"\\in\b", "∈"),
    (r"\\sim", "~"),
    (r"\\angle", "∠"),
    (r"\\langle", "⟨"),
    (r"\\rangle", "⟩"),
    (r"\\dots|\\ldots|\\cdots", "…"),
    (r"\\sum", "Σ"),
    (r"\\ell(?![A-Za-z])", "ℓ"),
    (r"\\cos(?![a-z])", "cos"),
    (r"\\sin(?![a-z])", "sin"),
    (r"\\exp(?![a-z])", "exp"),
    (r"\\log(?![a-z])", "log "),
    (r"\\ln(?![a-z])", "ln "),
    (r"\\arg(?![a-z])", "arg "),
    (r"\\max(?![a-z])", "max"),
    (r"\\min(?![a-z])", "min"),
    (r"\\mid|\\lvert|\\rvert", "|"),
    (r"\\%", "%"),
    (r"\\bigl|\\bigr|\\Bigl|\\Bigr|\\left|\\right|\\!|\\,|\\;|\\:", ""),
    (r"\\\{", "\uE001"),
    (r"\\\}", "\uE002"),
]


def convert_fracs(expr):
    pat = re.compile(r"\\t?frac\{([^{}]+)\}\{([^{}]+)\}")
    while True:
        m = pat.search(expr)
        if not m:
            break
        num, den = m.group(1).strip(), m.group(2).strip()
        rep = f"{num}/{den}" if (len(num) <= 3 and len(den) <= 3 and " " not in num + den) else f"({num})/({den})"
        expr = expr[:m.start()] + rep + expr[m.end():]
    return expr


def convert_sqrts(expr):
    pat = re.compile(r"\\sqrt\{([^{}]+)\}")
    while True:
        m = pat.search(expr)
        if not m:
            break
        inner = m.group(1).strip()
        rep = f"√{inner}" if len(inner) <= 2 else f"√({inner})"
        expr = expr[:m.start()] + rep + expr[m.end():]
    return expr


def latex_inline_to_tokens(expr):
    s = expr.strip()
    s = re.sub(r"\{\}_2F_1|_2F_1", "₂F₁", s)
    for pat, rep in LATEX_SYMBOLS:
        s = re.sub(pat, rep, s)
    s = convert_sqrts(s)
    s = convert_fracs(s)
    s = s.replace(r"\!", "").replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")

    SUB_MAP = str.maketrans("0123456789aeijnkm", "₀₁₂₃₄₅₆₇₈₉ₐₑᵢⱼₙₖₘ")

    def clean_inner_sub(txt):
        def _rep(m):
            ch = m.group(1)
            return ch.translate(SUB_MAP) if len(ch) == 1 and ch in "0123456789aeijnkm" else ch
        return re.sub(r"_\{?([^\s},]+)\}?", _rep, txt)

    tokens = []
    i = 0
    n = len(s)
    buf = []

    def flush():
        if buf:
            tokens.append(("".join(buf), "norm"))
            buf.clear()

    while i < n:
        ch = s[i]
        if ch in ("_", "^") and i + 1 < n:
            flush()
            kind = "sub" if ch == "_" else "sup"
            if s[i + 1] == "{":
                depth = 1
                j = i + 2
                while j < n and depth > 0:
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                    j += 1
                inner = s[i + 2:j - 1]
                inner = clean_inner_sub(inner).replace("{", "").replace("}", "")
                tokens.append((inner, kind))
                i = j
            else:
                tokens.append((s[i + 1], kind))
                i += 2
        elif ch in ("{", "}"):
            i += 1
        else:
            buf.append(ch)
            i += 1
    flush()
    return [(t.replace("\uE001", "{").replace("\uE002", "}"), st) for t, st in tokens]


def inline_md_to_html(text):
    math_store = []

    def _stash_math(m):
        toks = latex_inline_to_tokens(m.group(1))
        h = []
        for t, st in toks:
            esc = html.escape(t)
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
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    s = s.replace(r"\*", "*")
    s = re.sub(r"(https?://[^\s<]+)", r'<a href="\1">\1</a>', s)
    for idx, m_html in enumerate(math_store):
        s = s.replace(f"@@MATH{idx}@@", m_html)
    return s


def add_inline_md_to_docx_para(para, text, base_bold=False, base_italic=False, base_size=10.5, base_color=None):
    token_pat = re.compile(
        r"\*\*([^\n]+?)\*\*"
        r"|(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)"
        r"|(?<!\*)\*([^*]+)\*(?!\*)"
        r"|`([^`]+)`"
    )

    def add_run(txt, bold=base_bold, italic=base_italic, sub=False, sup=False, code=False):
        if not txt:
            return
        txt = txt.replace(r"\*", "*")
        r = para.add_run(txt)
        r.bold = bold
        r.italic = italic
        r.font.name = "Consolas" if code else "Calibri"
        r.font.size = Pt(base_size - 0.8 if code else base_size)
        if base_color is not None:
            r.font.color.rgb = base_color
        if sub:
            r.font.subscript = True
        if sup:
            r.font.superscript = True

    pos = 0
    for m in token_pat.finditer(text):
        if m.start() > pos:
            add_run(text[pos:m.start()])
        if m.group(1) is not None:
            inner = m.group(1)
            if "$" in inner or "`" in inner or "*" in inner:
                add_inline_md_to_docx_para(para, inner, base_bold=True, base_italic=base_italic, base_size=base_size, base_color=base_color)
            else:
                add_run(inner, bold=True)
        elif m.group(2) is not None:
            for t, st in latex_inline_to_tokens(m.group(2)):
                add_run(t, bold=base_bold, italic=base_italic, sub=(st == "sub"), sup=(st == "sup"))
        elif m.group(3) is not None:
            inner = m.group(3)
            if "$" in inner:
                add_inline_md_to_docx_para(para, inner, base_bold=base_bold, base_italic=True, base_size=base_size, base_color=base_color)
            else:
                add_run(inner, italic=True)
        elif m.group(4) is not None:
            add_run(m.group(4), code=True)
        pos = m.end()
    if pos < len(text):
        add_run(text[pos:])


# ---------------------------------------------------------------------------
# 3. Markdown Block Parser
# ---------------------------------------------------------------------------
def split_md_table_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells = []
    buf = []
    in_math = False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def parse_markdown_blocks(md_text):
    lines = md_text.replace("\r\n", "\n").split("\n")
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s == "---":
            blocks.append(("hr", ""))
            i += 1
            continue
        if s.startswith("# "):
            blocks.append(("h1", s[2:].strip()))
            i += 1
            continue
        if s.startswith("## "):
            blocks.append(("h2", s[3:].strip()))
            i += 1
            continue
        if s.startswith("### "):
            blocks.append(("h3", s[4:].strip()))
            i += 1
            continue
        if s.startswith("$$"):
            eq_lines = [s]
            if not (s.endswith("$$") and len(s) > 4):
                i += 1
                while i < n:
                    eq_lines.append(lines[i].strip())
                    if lines[i].strip().endswith("$$"):
                        break
                    i += 1
            raw_eq = " ".join(eq_lines).strip()[2:-2].strip()
            tag_m = re.search(r"\\tag\{([^}]*)\}", raw_eq)
            tag = tag_m.group(1) if tag_m else ""
            blocks.append(("eq", (raw_eq, tag)))
            i += 1
            continue
        if s.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                img_rel = m.group(2).strip()
                cap = ""
                if i + 1 < n and lines[i + 1].strip().startswith("**Figure"):
                    cap = lines[i + 1].strip()
                    i += 1
                blocks.append(("fig", (img_rel, cap)))
                i += 1
                continue
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header = split_md_table_row(s)
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_md_table_row(lines[i]))
                i += 1
            blocks.append(("table", (header, rows)))
            continue
        if re.match(r"^[-*]\s+", s):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            blocks.append(("ul", items))
            continue
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                m_ol = re.match(r"^(\d+)\.\s+(.*)$", lines[i].strip())
                items.append((m_ol.group(1), m_ol.group(2)))
                i += 1
            blocks.append(("ol", items))
            continue
        p_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt == "---" or nxt.startswith("#") or nxt.startswith("$$")
                    or nxt.startswith("![") or nxt.startswith("|")
                    or re.match(r"^[-*]\s+", nxt) or re.match(r"^\d+\.\s+", nxt)):
                break
            p_lines.append(lines[i])
            i += 1
        if any(pl.endswith("  ") for pl in p_lines[:-1]):
            blocks.append(("p_br", [pl.rstrip() for pl in p_lines]))
        else:
            blocks.append(("p", " ".join(pl.strip() for pl in p_lines)))
    return blocks


# ---------------------------------------------------------------------------
# 4. Build HTML -> PDF (Headless Chrome/Edge)
# ---------------------------------------------------------------------------
CSS_TEMPLATE = """
@page {
  size: A4;
  margin: 20mm 19mm 21mm 19mm;
  @bottom-center {
    content: counter(page);
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 8.5pt;
    color: #555;
  }
}
body {
  font-family: Georgia, 'Times New Roman', serif;
  font-size: 10.1pt;
  line-height: 1.50;
  color: #1a1a1a;
  max-width: 100%;
  margin: 0;
  padding: 0;
}
h1 {
  font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 15.2pt;
  line-height: 1.28;
  color: #0f2942;
  margin: 0 0 10pt 0;
  font-weight: 700;
}
h2 {
  font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 12.0pt;
  color: #0f2942;
  border-bottom: 1.2pt solid #cfd8e3;
  padding-bottom: 3pt;
  margin: 16pt 0 8pt 0;
  page-break-after: avoid;
}
h3 {
  font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 10.5pt;
  color: #1d3e5e;
  margin: 12pt 0 5pt 0;
  page-break-after: avoid;
}
p {
  margin: 0 0 7.5pt 0;
  text-align: justify;
  hyphens: auto;
}
p.left {
  text-align: left;
}
p.tbl-cap {
  text-align: left;
  font-size: 9.2pt;
  margin: 10pt 0 4pt 0;
  page-break-after: avoid;
  break-after: avoid;
}
hr {
  border: none;
  border-top: 0.8pt solid #d8dee6;
  margin: 11pt 0;
}
code {
  font-family: Consolas, 'Courier New', monospace;
  font-size: 8.7pt;
  background: #f4f6f8;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
}
.math {
  font-family: Georgia, 'Times New Roman', serif;
}
.eq-block {
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
  margin: 9pt 0 10pt 0;
  page-break-inside: avoid;
}
.eq-block img {
  max-width: 84%;
  max-height: 46pt;
  width: auto;
  height: auto;
}
.eq-tag {
  position: absolute;
  right: 2pt;
  font-family: Georgia, serif;
  font-size: 9.8pt;
  color: #222;
}
.fig-block {
  margin: 11pt 0 13pt 0;
  text-align: center;
  page-break-inside: avoid;
}
.fig-block img {
  max-width: 100%;
  height: auto;
  border: 0.4pt solid #e3e7ed;
}
.fig-cap {
  margin-top: 6pt;
  font-size: 8.7pt;
  line-height: 1.38;
  text-align: justify;
  color: #2c2c2c;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 7pt 0 12pt 0;
  font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 8.0pt;
  line-height: 1.30;
  page-break-inside: avoid;
}
thead th {
  background: #eef3f8;
  color: #0f2942;
  font-weight: 700;
  text-align: left;
  padding: 4.2pt 4.8pt;
  border-top: 1.3pt solid #0f2942;
  border-bottom: 1.0pt solid #0f2942;
}
tbody td {
  padding: 3.6pt 4.8pt;
  border-bottom: 0.5pt solid #dce2e9;
  vertical-align: top;
}
tbody tr:last-child td {
  border-bottom: 1.2pt solid #0f2942;
}
ul, ol {
  margin: 4pt 0 8.5pt 18pt;
  padding: 0;
}
li {
  margin-bottom: 3.5pt;
  text-align: justify;
}
.ref-item {
  padding-left: 20pt;
  text-indent: -20pt;
  margin-bottom: 4.5pt;
  font-size: 8.9pt;
  line-height: 1.40;
  text-align: left;
}
a {
  color: #1f5c99;
  text-decoration: none;
}
"""


def build_html_and_pdf(md_path, html_path, pdf_path, doc_title, browser_exe):
    md_text = open(md_path, "r", encoding="utf-8").read()
    blocks = parse_markdown_blocks(md_text)
    base_dir = os.path.dirname(md_path)

    body = []
    in_refs = False
    for kind, val in blocks:
        if kind == "h1":
            body.append(f"<h1>{inline_md_to_html(val)}</h1>")
        elif kind == "h2":
            in_refs = (val.strip().lower() == "references")
            body.append(f"<h2>{inline_md_to_html(val)}</h2>")
        elif kind == "h3":
            body.append(f"<h3>{inline_md_to_html(val)}</h3>")
        elif kind == "hr":
            body.append("<hr/>")
        elif kind == "eq":
            raw_eq, tag = val
            png_path, _ = render_display_eq_png(raw_eq, tag)
            rel_uri = "file:///" + png_path.replace("\\", "/")
            tag_html = f'<span class="eq-tag">({html.escape(tag)})</span>' if tag else ""
            body.append(f'<div class="eq-block"><img src="{rel_uri}" alt="equation"/>{tag_html}</div>')
        elif kind == "fig":
            img_rel, cap = val
            abs_img = os.path.normpath(os.path.join(base_dir, img_rel))
            img_uri = "file:///" + abs_img.replace("\\", "/")
            cap_html = f'<div class="fig-cap">{inline_md_to_html(cap)}</div>' if cap else ""
            body.append(f'<div class="fig-block"><img src="{img_uri}" alt="figure"/>{cap_html}</div>')
        elif kind == "table":
            header, rows = val
            ths = "".join(f"<th>{inline_md_to_html(c)}</th>" for c in header)
            trs = []
            for row in rows:
                tds = "".join(f"<td>{inline_md_to_html(c)}</td>" for c in row)
                trs.append(f"<tr>{tds}</tr>")
            body.append(f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>")
        elif kind == "ul":
            lis = "".join(f"<li>{inline_md_to_html(it)}</li>" for it in val)
            body.append(f"<ul>{lis}</ul>")
        elif kind == "ol":
            if in_refs:
                for num, it in val:
                    body.append(f'<div class="ref-item">{num}. {inline_md_to_html(it)}</div>')
            else:
                lis = "".join(f"<li>{inline_md_to_html(it)}</li>" for _, it in val)
                body.append(f"<ol>{lis}</ol>")
        elif kind == "p_br":
            joined = "<br/>".join(inline_md_to_html(line) for line in val)
            body.append(f'<p class="left">{joined}</p>')
        elif kind == "p":
            if val.startswith("**Table"):
                cls = ' class="tbl-cap"'
            elif (val.startswith("**Author") or val.startswith("**Affiliation") or val.startswith("**Running") or val.startswith("\\*Corresponding")):
                cls = ' class="left"'
            else:
                cls = ""
            body.append(f"<p{cls}>{inline_md_to_html(val)}</p>")

    full_html = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(doc_title)}</title>"
        f"<style>{CSS_TEMPLATE}</style></head><body>\n"
        + "\n".join(body)
        + "\n</body></html>"
    )

    body_text = "\n".join(body)
    plain_text = re.sub(r"<[^>]+>", "", body_text)
    bad_latex = re.findall(r"\\[A-Za-z]+", plain_text)
    assert not bad_latex, f"Raw LaTeX leaked into {html_path}: {bad_latex[:8]}"
    assert "$" not in plain_text, f"Raw '$' leaked into {html_path}!"
    assert "**" not in plain_text, f"Raw '**' leaked into {html_path}!"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    html_uri = "file:///" + html_path.replace("\\", "/")
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_uri,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError(f"PDF print failed for {pdf_path}: {res.stderr}")
    print(f"Built PDF: {pdf_path} ({os.path.getsize(pdf_path)//1024} KB)", flush=True)


# ---------------------------------------------------------------------------
# 5. Build DOCX
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="0F2942"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="0F2942"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D6DCE5"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def build_docx(md_path, docx_path):
    md_text = open(md_path, "r", encoding="utf-8").read()
    blocks = parse_markdown_blocks(md_text)
    base_dir = os.path.dirname(md_path)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    NAVY = RGBColor(0x0F, 0x29, 0x42)
    SLATE = RGBColor(0x1D, 0x3E, 0x5E)
    DARK = RGBColor(0x1A, 0x1A, 0x1A)

    in_refs = False
    for kind, val in blocks:
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            add_inline_md_to_docx_para(p, val, base_bold=True, base_size=15.0, base_color=NAVY)
        elif kind == "h2":
            in_refs = (val.strip().lower() == "references")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(13)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            add_inline_md_to_docx_para(p, val, base_bold=True, base_size=12.2, base_color=NAVY)
        elif kind == "h3":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_inline_md_to_docx_para(p, val, base_bold=True, base_size=10.8, base_color=SLATE)
        elif kind == "hr":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="D0D7DE"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
        elif kind == "eq":
            raw_eq, tag = val
            png_path, w_in = render_display_eq_png(raw_eq, tag)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(5)
            run = p.add_run()
            run.add_picture(png_path, width=Inches(min(w_in, 5.6)))
            if tag:
                rt = p.add_run(f"    ({tag})")
                rt.font.name = "Calibri"
                rt.font.size = Pt(9.8)
        elif kind == "fig":
            img_rel, cap = val
            abs_img = os.path.normpath(os.path.join(base_dir, img_rel))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(abs_img, width=Inches(6.4))
            if cap:
                pc = doc.add_paragraph()
                pc.paragraph_format.space_before = Pt(2)
                pc.paragraph_format.space_after = Pt(9)
                add_inline_md_to_docx_para(pc, cap, base_size=9.1, base_color=DARK)
        elif kind == "table":
            header, rows = val
            tbl = doc.add_table(rows=1 + len(rows), cols=len(header))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(tbl)
            for ci, text in enumerate(header):
                cell = tbl.rows[0].cells[ci]
                set_cell_shading(cell, "EEF3F8")
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                add_inline_md_to_docx_para(p, text, base_bold=True, base_size=8.2, base_color=NAVY)
            for ri, row in enumerate(rows):
                for ci, text in enumerate(row):
                    if ci >= len(header):
                        continue
                    cell = tbl.rows[ri + 1].cells[ci]
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(1.5)
                    p.paragraph_format.space_after = Pt(1.5)
                    add_inline_md_to_docx_para(p, text, base_size=8.1, base_color=DARK)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(6)
        elif kind == "ul":
            for it in val:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.15
                add_inline_md_to_docx_para(p, it, base_size=10.3, base_color=DARK)
        elif kind == "ol":
            for num, it in val:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.first_line_indent = Inches(-0.28)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(3.2)
                p.paragraph_format.line_spacing = 1.12
                add_inline_md_to_docx_para(p, f"{num}. {it}", base_size=9.2 if in_refs else 10.3, base_color=DARK)
        elif kind == "p_br":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            for idx_l, line in enumerate(val):
                add_inline_md_to_docx_para(p, line, base_size=10.4, base_color=DARK)
                if idx_l < len(val) - 1:
                    p.add_run().add_break()
        elif kind == "p":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            if val.startswith("**Table"):
                p.paragraph_format.keep_with_next = True
                add_inline_md_to_docx_para(p, val, base_size=9.2, base_color=DARK)
            else:
                add_inline_md_to_docx_para(p, val, base_size=10.4, base_color=DARK)

    cell_texts = [c.text for tbl in doc.tables for row in tbl.rows for c in row.cells]
    all_text = "\n".join([p.text for p in doc.paragraphs] + cell_texts)
    assert "$" not in all_text, f"Raw '$' leaked into {docx_path}!"
    assert "**" not in all_text, f"Raw '**' leaked into {docx_path}!"
    bad_ltx = re.findall(r"\\[A-Za-z]+", all_text)
    assert not bad_ltx, f"Raw LaTeX leaked into {docx_path}: {bad_ltx[:8]}"

    doc.save(docx_path)
    print(f"Built DOCX: {docx_path} ({os.path.getsize(docx_path)//1024} KB)", flush=True)


def main():
    browser = find_browser()
    print(f"Using browser for PDF: {browser}", flush=True)
    jobs = [
        ("MANUSCRIPT_v14.md", "MANUSCRIPT_v14", "Spectral Averaging Inflates the Apparent Predictive Value of Phase in Resting-State EEG"),
        ("SUPPLEMENTARY_v14.md", "SUPPLEMENTARY_v14", "Supplementary Information — Spectral Averaging and EEG Phase Persistence"),
        ("COVER_LETTER_NEUROIMAGE.md", "COVER_LETTER_NEUROIMAGE", "Cover Letter — NeuroImage"),
    ]
    for md_name, stem, title in jobs:
        md_path = os.path.join(MAN_DIR, md_name)
        html_path = os.path.join(MAN_DIR, f"{stem}.html")
        pdf_path = os.path.join(MAN_DIR, f"{stem}.pdf")
        docx_path = os.path.join(MAN_DIR, f"{stem}.docx")
        build_html_and_pdf(md_path, html_path, pdf_path, title, browser)
        build_docx(md_path, docx_path)
    print("ALL v14 DOCX AND PDF PACKAGES BUILT AND AUDITED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
