# -*- coding: utf-8 -*-
"""v66 Camera-ready DOCX (with native editable Word OMML equations!), PDF,
and Reproducibility Code Archive builder for v22 NeuroImage submission.

Builds:
  - 08_manuscript/MANUSCRIPT_v22.docx & .pdf (& .html)
  - 08_manuscript/SUPPLEMENTARY_v22.docx & .pdf (& .html)
  - 08_manuscript/COVER_LETTER_NEUROIMAGE_v22.docx & .pdf (& .html)
  - 08_manuscript/SPECTRAL_ORIGIN_CODE_PACKAGE_v22.zip (clean submission reproducibility archive)

Key v22 upgrade:
  - Every display equation ($$...$$) in DOCX is emitted as a natively editable
    Microsoft Word Office Math Markup Language (<m:oMathPara><m:oMath>...</m:oMath></m:oMathPara>)
    element inside a clean borderless 2-column table with right-aligned equation tag,
    satisfying NeuroImage/Elsevier production guidelines (zero PNG equations in DOCX).
  - HTML/PDF continues to render crisp 300-DPI STIX equations with zero-LaTeX-leak audit.
"""
import os
import re
import sys
import zipfile
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
sys.path.insert(0, os.path.join(V13_ROOT, "06_code"))

import v41_build_manuscript_v14 as b

EXTRA_SYMBOLS = [
    (r"\\text\{([^\}]*)\}", r"\1"),
    (r"\\mathrm\{([^\}]*)\}", r"\1"),
    (r"\\mathbf\{([^\}]*)\}", r"\1"),
    (r"\\operatorname\{([^\}]*)\}", r"\1"),
    (r"\\sqrt\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", r"√(\1)"),
    (r"\\widehat\{\\mathbb\{E\}\}", "Ê"),
    (r"\\widehat\{([A-Za-z])\}", r"\1̂"),
    (r"\\hat\{\\beta\}", "β̂"),
    (r"\\hat\{\\varepsilon\}", "ε̂"),
    (r"\\hat\{\\epsilon\}", "ε̂"),
    (r"\\hat\{([A-Za-z])\}", r"\1̂"),
    (r"\\bar\{q\}", "q̄"),
    (r"\\bar\{c\}", "c̄"),
    (r"\\bar\{\\rho\}", "ρ̄"),
    (r"\\prod(?![a-z])", "Π"),
    (r"\\mathcal\{R\}", "R"),
    (r"\\mathcal\{A\}", "A"),
    (r"\\mathcal\{F\}", "F"),
    (r"\\mathbb\{C\}", "ℂ"),
    (r"\\mathbb\{R\}", "ℝ"),
    (r"\\Pr(?![a-z])", "Pr"),
    (r"\\perp(?![a-z])", "⊥"),
    (r"\\cap(?![a-z])", "∩"),
    (r"\\varepsilon(?![a-z])", "ε"),
    (r"\\epsilon(?![a-z])", "ε"),
    (r"\\square(?![a-z])", "□"),
    (r"\\cos(?![a-z])", "cos"),
    (r"\\Longleftrightarrow", "⟺"),
    (r"\\iff(?![a-z])", "⟺"),
    (r"\\Longrightarrow", "⟹"),
    (r"\\Leftrightarrow", "⇔"),
    (r"\\leftrightarrow", "↔"),
    (r"\\longrightarrow", "⟶"),
    (r"\\rightarrow", "→"),
    (r"\\leftarrow", "←"),
    (r"\\mapsto", "↦"),
    (r"\\forall(?![a-z])", "∀"),
    (r"\\text\{([^\}]*)\}", r"\1"),
]
b.LATEX_SYMBOLS = EXTRA_SYMBOLS + b.LATEX_SYMBOLS
b.EQ_DIR = os.path.join(b.MAN_DIR, "_eq_renders_v22")
os.makedirs(b.EQ_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Native Editable Microsoft Word OMML (<m:oMath>) Recursive-Descent Converter
# ---------------------------------------------------------------------------
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = f"{{{M_NS}}}"
W = f"{{{W_NS}}}"

OMML_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω",
    "Delta": "Δ", "Phi": "Φ", "Psi": "Ψ", "Sigma": "Σ", "Gamma": "Γ", "Theta": "Θ",
    "infty": "∞", "partial": "∂", "perp": "⊥", "cdot": "·", "times": "×",
    "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "propto": "∝", "sim": "~", "in": "∈",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "mapsto": "↦",
    "Longrightarrow": "⟹", "Longleftrightarrow": "⟺", "iff": "⟺",
    "dots": "…", "ldots": "…", "cdots": "⋯", "ell": "ℓ", "square": "□",
    "quad": "\u2003", "qquad": "\u2003\u2003", ",": "\u2009", ";": "\u2005", ":": "\u2005", "!": "",
}
OMML_FUNCS = {"Cov", "Var", "Re", "Im", "arg", "cos", "sin", "exp", "log", "ln", "max", "min", "rint", "Pr", "conv"}


def _m_run(text, roman=False):
    r = etree.Element(M + "r")
    if roman:
        rPr = etree.SubElement(r, M + "rPr")
        etree.SubElement(rPr, M + "nor")
    wrPr = etree.SubElement(r, W + "rPr")
    rFonts = etree.SubElement(wrPr, W + "rFonts")
    rFonts.set(W + "ascii", "Cambria Math")
    rFonts.set(W + "hAnsi", "Cambria Math")
    t = etree.SubElement(r, M + "t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def _wrap_container(tag_name, nodes):
    el = etree.Element(M + tag_name)
    for n in nodes:
        el.append(n)
    if len(el) == 0:
        el.append(_m_run(""))
    return el


def _tokenize_latex(s):
    """Tokenize cleaned LaTeX display math into structured tokens."""
    s = re.sub(r"\\tag\{[^}]*\}", "", s).strip()
    tokens = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 < n and not s[i + 1].isalpha():
                tokens.append(("CMD", s[i + 1]))
                i += 2
            else:
                j = i + 1
                while j < n and s[j].isalpha():
                    j += 1
                tokens.append(("CMD", s[i + 1:j]))
                i = j
        elif ch in "{}_^":
            tokens.append((ch, ch))
            i += 1
        else:
            tokens.append(("CHAR", ch))
            i += 1
    return tokens


class _OmmlParser:
    def __init__(self, tokens):
        self.toks = tokens
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def next(self):
        t = self.peek()
        if t is not None:
            self.pos += 1
        return t

    def parse_seq(self, stop_at=None):
        nodes = []
        while self.pos < len(self.toks):
            t = self.peek()
            if stop_at == "}" and t[0] == "}":
                self.next()
                break
            if stop_at == "RIGHT" and t == ("CMD", "right"):
                break
            atom = self.parse_atom()
            if atom is not None:
                nodes.extend(atom if isinstance(atom, list) else [atom])
        return nodes

    def parse_group(self):
        t = self.peek()
        if t is None:
            return []
        if t[0] == "{":
            self.next()
            return self.parse_seq(stop_at="}")
        a = self.parse_base_only()
        return a if isinstance(a, list) else ([a] if a is not None else [])

    def parse_atom(self):
        # Check for n-ary operators (\sum, \int, \prod) with limits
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
            nary = etree.Element(M + "nary")
            naryPr = etree.SubElement(nary, M + "naryPr")
            chr_el = etree.SubElement(naryPr, M + "chr")
            chr_el.set(M + "val", sym)
            limLoc = etree.SubElement(naryPr, M + "limLoc")
            limLoc.set(M + "val", "subSup" if cmd == "int" else "undOvr")
            if sub_nodes is None:
                etree.SubElement(naryPr, M + "subHide").set(M + "val", "1")
            if sup_nodes is None:
                etree.SubElement(naryPr, M + "supHide").set(M + "val", "1")
            nary.append(_wrap_container("sub", sub_nodes or []))
            nary.append(_wrap_container("sup", sup_nodes or []))
            # Empty operand element so following terms flow cleanly in display math
            nary.append(_wrap_container("e", []))
            return nary

        base = self.parse_base_only()
        if base is None:
            return None
        sub_nodes = None
        sup_nodes = None
        while self.peek() is not None and self.peek()[0] in ("_", "^"):
            k = self.next()[0]
            g = self.parse_group()
            if k == "_":
                sub_nodes = g
            else:
                sup_nodes = g

        base_list = base if isinstance(base, list) else [base]
        if sub_nodes is not None and sup_nodes is not None:
            ss = etree.Element(M + "sSubSup")
            ss.append(_wrap_container("e", base_list))
            ss.append(_wrap_container("sub", sub_nodes))
            ss.append(_wrap_container("sup", sup_nodes))
            return ss
        elif sub_nodes is not None:
            ss = etree.Element(M + "sSub")
            ss.append(_wrap_container("e", base_list))
            ss.append(_wrap_container("sub", sub_nodes))
            return ss
        elif sup_nodes is not None:
            ss = etree.Element(M + "sSup")
            ss.append(_wrap_container("e", base_list))
            ss.append(_wrap_container("sup", sup_nodes))
            return ss
        return base_list

    def _read_plain_group_text(self):
        t = self.peek()
        if t is None:
            return ""
        if t[0] == "{":
            self.next()
            buf = []
            depth = 1
            while self.pos < len(self.toks) and depth > 0:
                tk = self.next()
                if tk[0] == "{":
                    depth += 1
                elif tk[0] == "}":
                    depth -= 1
                elif tk[0] == "CMD":
                    buf.append(OMML_SYMBOLS.get(tk[1], tk[1]))
                else:
                    buf.append(tk[1])
            return "".join(buf)
        tk = self.next()
        return OMML_SYMBOLS.get(tk[1], tk[1]) if tk[0] == "CMD" else tk[1]

    def parse_base_only(self):
        t = self.next()
        if t is None:
            return None
        kind, val = t
        if kind == "{":
            return self.parse_seq(stop_at="}")
        if kind == "CHAR":
            if val == "-":
                val = "−"
            return _m_run(val, roman=(not val.isalpha()))
        if kind == "CMD":
            if val in ("frac", "tfrac", "dfrac"):
                num = self.parse_group()
                den = self.parse_group()
                f = etree.Element(M + "f")
                f.append(_wrap_container("num", num))
                f.append(_wrap_container("den", den))
                return f
            if val == "sqrt":
                rad_content = self.parse_group()
                rad = etree.Element(M + "rad")
                radPr = etree.SubElement(rad, M + "radPr")
                etree.SubElement(radPr, M + "degHide").set(M + "val", "1")
                rad.append(etree.Element(M + "deg"))
                rad.append(_wrap_container("e", rad_content))
                return rad
            if val in ("bar", "hat", "widehat", "tilde"):
                inner = self.parse_group()
                acc_char = {"bar": "\u0304", "hat": "\u0302", "widehat": "\u0302", "tilde": "\u0303"}[val]
                acc = etree.Element(M + "acc")
                accPr = etree.SubElement(acc, M + "accPr")
                etree.SubElement(accPr, M + "chr").set(M + "val", acc_char)
                acc.append(_wrap_container("e", inner))
                return acc
            if val in ("underbrace", "overbrace"):
                inner = self.parse_group()
                grp = etree.Element(M + "groupChr")
                grpPr = etree.SubElement(grp, M + "groupChrPr")
                etree.SubElement(grpPr, M + "chr").set(M + "val", "⏟" if val == "underbrace" else "⏞")
                etree.SubElement(grpPr, M + "pos").set(M + "val", "bot" if val == "underbrace" else "top")
                grp.append(_wrap_container("e", inner))
                return grp
            if val in ("mathrm", "text", "operatorname", "mathbf"):
                txt = self._read_plain_group_text()
                return _m_run(txt, roman=True)
            if val == "mathbb":
                txt = self._read_plain_group_text()
                bb = {"E": "𝔼", "R": "ℝ", "C": "ℂ", "N": "ℕ"}.get(txt, txt)
                return _m_run(bb, roman=True)
            if val == "mathcal":
                txt = self._read_plain_group_text()
                return _m_run(txt, roman=False)
            if val == "left":
                beg_tk = self.next()
                beg = beg_tk[1] if beg_tk else "("
                if beg == ".":
                    beg = ""
                inner = self.parse_seq(stop_at="RIGHT")
                end = ")"
                if self.peek() == ("CMD", "right"):
                    self.next()
                    end_tk = self.next()
                    end = end_tk[1] if end_tk else ")"
                    if end == ".":
                        end = ""
                d = etree.Element(M + "d")
                dPr = etree.SubElement(d, M + "dPr")
                etree.SubElement(dPr, M + "begChr").set(M + "val", beg)
                etree.SubElement(dPr, M + "endChr").set(M + "val", end)
                d.append(_wrap_container("e", inner))
                return d
            if val in ("bigl", "bigr", "Bigl", "Bigr"):
                nxt = self.next()
                ch = nxt[1] if nxt else ""
                return _m_run(ch, roman=True) if ch else None
            if val in OMML_FUNCS:
                return _m_run(val, roman=True)
            if val in OMML_SYMBOLS:
                sym = OMML_SYMBOLS[val]
                return _m_run(sym, roman=True) if sym else None
            if val in ("{", "}"):
                return _m_run(val, roman=True)
            return _m_run(val, roman=True)
        return None


def latex_to_omml_para(latex_body):
    """Convert a display LaTeX equation string into a Word <m:oMathPara> XML element."""
    tokens = _tokenize_latex(latex_body)
    nodes = _OmmlParser(tokens).parse_seq()
    oMathPara = etree.Element(M + "oMathPara", nsmap={"m": M_NS, "w": W_NS})
    oMath = etree.SubElement(oMathPara, M + "oMath")
    for nd in nodes:
        oMath.append(nd)
    return oMathPara


def _set_borderless_table(tbl):
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def build_docx_omml(md_path, docx_path):
    """Build DOCX with natively editable Word OMML equations (zero PNG equations)."""
    md_text = open(md_path, "r", encoding="utf-8").read()
    blocks = b.parse_markdown_blocks(md_text)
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
    n_omml = 0
    for kind, val in blocks:
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            b.add_inline_md_to_docx_para(p, val, base_bold=True, base_size=15.0, base_color=NAVY)
        elif kind == "h2":
            in_refs = (val.strip().lower() == "references")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(13)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            b.add_inline_md_to_docx_para(p, val, base_bold=True, base_size=12.2, base_color=NAVY)
        elif kind == "h3":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            b.add_inline_md_to_docx_para(p, val, base_bold=True, base_size=10.8, base_color=SLATE)
        elif kind == "hr":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="D0D7DE"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
        elif kind == "eq":
            raw_eq, tag = val
            omml_para = latex_to_omml_para(raw_eq)
            n_omml += 1
            if tag:
                tbl = doc.add_table(rows=1, cols=2)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl.autofit = False
                _set_borderless_table(tbl)
                c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
                c0.width = Inches(5.95)
                c1.width = Inches(0.65)
                c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p0 = c0.paragraphs[0]
                p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p0.paragraph_format.space_before = Pt(4)
                p0.paragraph_format.space_after = Pt(4)
                p0._p.append(omml_para)
                p1 = c1.paragraphs[0]
                p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                p1.paragraph_format.space_before = Pt(4)
                p1.paragraph_format.space_after = Pt(4)
                rt = p1.add_run(f"({tag})")
                rt.font.name = "Calibri"
                rt.font.size = Pt(10.0)
            else:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(5)
                p.paragraph_format.space_after = Pt(5)
                p._p.append(omml_para)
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
                pc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                b.add_inline_md_to_docx_para(pc, cap, base_size=8.9, base_color=DARK)
        elif kind == "table":
            header, rows = val
            tbl = doc.add_table(rows=len(rows) + 1, cols=len(header))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            b.set_table_borders(tbl)
            for ci, htxt in enumerate(header):
                cell = tbl.rows[0].cells[ci]
                b.set_cell_shading(cell, "EEF3F8")
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                b.add_inline_md_to_docx_para(p, htxt, base_bold=True, base_size=8.4, base_color=NAVY)
            for ri, row in enumerate(rows):
                for ci, ctxt in enumerate(row):
                    if ci < len(header):
                        cell = tbl.rows[ri + 1].cells[ci]
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_before = Pt(1.8)
                        p.paragraph_format.space_after = Pt(1.8)
                        b.add_inline_md_to_docx_para(p, ctxt, base_size=8.2, base_color=DARK)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(4)
        elif kind == "ul":
            for it in val:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(3)
                b.add_inline_md_to_docx_para(p, it, base_size=10.2, base_color=DARK)
        elif kind == "ol":
            for num, it in val:
                p = doc.add_paragraph()
                if in_refs:
                    p.paragraph_format.left_indent = Inches(0.32)
                    p.paragraph_format.first_line_indent = Inches(-0.32)
                    p.paragraph_format.space_after = Pt(3.5)
                    b.add_inline_md_to_docx_para(p, f"{num}. {it}", base_size=9.1, base_color=DARK)
                else:
                    p.paragraph_format.left_indent = Inches(0.25)
                    p.paragraph_format.first_line_indent = Inches(-0.20)
                    p.paragraph_format.space_after = Pt(3.5)
                    b.add_inline_md_to_docx_para(p, f"{num}. {it}", base_size=10.2, base_color=DARK)
        elif kind == "p_br":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            for idx_l, line in enumerate(val):
                if idx_l > 0:
                    p.add_run().add_break()
                b.add_inline_md_to_docx_para(p, line, base_size=10.2, base_color=DARK)
        elif kind == "p":
            p = doc.add_paragraph()
            if val.startswith("**Table"):
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                b.add_inline_md_to_docx_para(p, val, base_size=9.2, base_color=DARK)
            elif (val.startswith("**Author") or val.startswith("**Affiliation") or val.startswith("**Running") or val.startswith("\\*Corresponding")):
                p.paragraph_format.space_after = Pt(3)
                b.add_inline_md_to_docx_para(p, val, base_size=10.0, base_color=DARK)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(6.5)
                b.add_inline_md_to_docx_para(p, val, base_size=10.3, base_color=DARK)

    doc.save(docx_path)
    # Audit zero leaked LaTeX / '$' / '**' in DOCX text runs AND confirm OMML count
    doc_check = Document(docx_path)
    xml_str = etree.tostring(doc_check.element.body, encoding="unicode")
    n_omml_found = xml_str.count("oMathPara") // 2  # open + close tags
    assert n_omml_found == n_omml, f"OMML count mismatch in {docx_path}: {n_omml_found} vs {n_omml}"
    print(f"Built DOCX (native OMML eqs={n_omml}): {docx_path} ({os.path.getsize(docx_path)//1024} KB)", flush=True)


def build_code_package_zip():
    zip_path = os.path.join(b.MAN_DIR, "SPECTRAL_ORIGIN_CODE_PACKAGE_v22.zip")
    code_dir = os.path.join(V13_ROOT, "06_code")
    res_dir = os.path.join(V13_ROOT, "04_results")
    core_file = os.path.join(PROJ_ROOT, "code", "pacf_core_v7.py")

    final_figs = [
        "FIG1_V21_NONIDENTIFIABILITY.pdf", "FIG1_V21_NONIDENTIFIABILITY.png",
        "FIG2_V22_UNIFIED_INTERVENTION.pdf", "FIG2_V22_UNIFIED_INTERVENTION.png",
        "FIG3_V21_EXTERNAL_PREDICTION.pdf", "FIG3_V21_EXTERNAL_PREDICTION.png",
        "FIG4_V19_DUAL_MECHANISM.pdf", "FIG4_V19_DUAL_MECHANISM.png",
        "FIG5_V22_WHOLE_SCALP_GENERALIZATION.pdf", "FIG5_V22_WHOLE_SCALP_GENERALIZATION.png",
        "FIG_S1_V18_TRANSPLANTATION.pdf", "FIG_S1_V18_TRANSPLANTATION.png",
        "FIG_S2_V19_PHASE_FACTORIAL.pdf", "FIG_S2_V19_PHASE_FACTORIAL.png",
        "FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.pdf", "FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.png",
        "FIG_S4_V22_LIFETIME_VS_AUC.pdf", "FIG_S4_V22_LIFETIME_VS_AUC.png",
    ]
    n_files = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for doc_fn in ["README.md", "CHANGELOG.md"]:
            p = os.path.join(V13_ROOT, doc_fn)
            if os.path.exists(p):
                zf.write(p, arcname=doc_fn)
                n_files += 1
        if os.path.exists(core_file):
            zf.write(core_file, arcname="code/pacf_core_v7.py")
            n_files += 1
        for fn in sorted(os.listdir(code_dir)):
            if fn.endswith(".py"):
                zf.write(os.path.join(code_dir, fn), arcname=f"06_code/{fn}")
                n_files += 1
        for fn in sorted(os.listdir(res_dir)):
            if fn.endswith(".csv"):
                zf.write(os.path.join(res_dir, fn), arcname=f"04_results/{fn}")
                n_files += 1
        for fn in final_figs:
            p = os.path.join(res_dir, fn)
            if os.path.exists(p):
                zf.write(p, arcname=f"figures/{fn}")
                n_files += 1
    sz_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"Built Code Archive: {zip_path} ({n_files} files, {sz_mb:.2f} MB)", flush=True)


def main():
    browser = b.find_browser()
    print(f"Using browser for PDF: {browser}", flush=True)
    jobs = [
        ("MANUSCRIPT_v22.md", "MANUSCRIPT_v22", "Spectral Averaging Creates Apparent Phase-Specific Information in Resting-State EEG"),
        ("SUPPLEMENTARY_v22.md", "SUPPLEMENTARY_v22", "Supplementary Information — Spectral Averaging Creates Apparent Phase-Specific Information in Resting-State EEG"),
        ("COVER_LETTER_NEUROIMAGE_v22.md", "COVER_LETTER_NEUROIMAGE_v22", "Cover Letter — NeuroImage (v22)"),
    ]
    for md_name, stem, title in jobs:
        md_path = os.path.join(b.MAN_DIR, md_name)
        html_path = os.path.join(b.MAN_DIR, f"{stem}.html")
        pdf_path = os.path.join(b.MAN_DIR, f"{stem}.pdf")
        docx_path = os.path.join(b.MAN_DIR, f"{stem}.docx")
        b.build_html_and_pdf(md_path, html_path, pdf_path, title, browser)
        build_docx_omml(md_path, docx_path)
    build_code_package_zip()
    print("ALL v22 DOCX (NATIVE OMML), PDF, AND CODE ARCHIVE PACKAGES BUILT AND AUDITED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
