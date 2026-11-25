#!/usr/bin/env python
"""Render docs/benchmarks_marcos/REPORT.md as a PDF (REPORT.pdf next to it).

Needs reportlab, which is NOT a project dependency: run it from a separate environment
(`python -m venv pdfenv; pdfenv\\Scripts\\pip install reportlab`). Fonts: Segoe UI and Consolas from
C:\\Windows\\Fonts (Windows only). Handles the Markdown subset used in REPORT.md: headings, paragraphs,
bullet and numbered lists, pipe tables, **bold**, *italic*, `code` and [links](url).

    pdfenv\\Scripts\\python.exe docs/benchmarks_marcos/make_report_pdf.py
"""

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = Path(__file__).resolve().parent
SRC = HERE / "REPORT.md"
OUT = HERE / "REPORT.pdf"
FONTS = Path(r"C:\Windows\Fonts")

pdfmetrics.registerFont(TTFont("Sans", str(FONTS / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Bold", str(FONTS / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Italic", str(FONTS / "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Sans-BoldItalic", str(FONTS / "segoeuiz.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic",
                              boldItalic="Sans-BoldItalic")

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
ACCENT = colors.HexColor("#1d4e89")
RULE = colors.HexColor("#cbd2d9")
HEAD_BG = colors.HexColor("#e8eef6")
ZEBRA = colors.HexColor("#f7f9fb")

body = ParagraphStyle("body", fontName="Sans", fontSize=9.6, leading=13.6, textColor=INK, alignment=TA_LEFT,
                      spaceAfter=5)
title = ParagraphStyle("title", parent=body, fontName="Sans-Bold", fontSize=19, leading=24, textColor=ACCENT,
                       spaceAfter=8)
h2 = ParagraphStyle("h2", parent=body, fontName="Sans-Bold", fontSize=13.5, leading=18, textColor=ACCENT,
                    spaceBefore=12, spaceAfter=5)
h3 = ParagraphStyle("h3", parent=body, fontName="Sans-Bold", fontSize=11, leading=15, textColor=INK,
                    spaceBefore=9, spaceAfter=3)
cell = ParagraphStyle("cell", parent=body, fontSize=8.4, leading=11, spaceAfter=0)
cell_head = ParagraphStyle("cell_head", parent=cell, fontName="Sans-Bold")
item = ParagraphStyle("item", parent=body, spaceAfter=2)
note = ParagraphStyle("note", parent=body, textColor=MUTED, fontSize=8.8, leading=12.4)


def inline(text: str) -> str:
    """Markdown inline markup -> reportlab mini-HTML."""
    text = text.replace("∈", "in")
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.6">\1</font>', text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def table(lines: list[str], width: float):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r if c)]
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    # column widths proportional to the longest text in each column (bounded)
    lens = [max(min(len(r[j]), 60) for r in rows) + 4 for j in range(ncol)]
    widths = [width * x / sum(lens) for x in lens]
    data = [[Paragraph(inline(c), cell_head if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
             ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i in range(2, len(rows), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    t.setStyle(TableStyle(style))
    return t


def build(md: str, width: float) -> list:
    story, para, lst, lst_kind = [], [], [], None
    lines = md.splitlines()

    def flush_para():
        if para:
            text = " ".join(s.strip() for s in para)
            story.append(Paragraph(inline(text), note if text.startswith("(") else body))
            para.clear()

    def flush_list():
        nonlocal lst_kind
        if lst:
            items = [ListItem(Paragraph(inline(" ".join(x)), item), leftIndent=14) for x in lst]
            kw = dict(bulletType="1", bulletFormat="%s.", bulletFontName="Sans-Bold") if lst_kind == "ol" else \
                dict(bulletType="bullet", start="•", bulletFontName="Sans")
            story.append(ListFlowable(items, leftIndent=14, bulletFontSize=9, bulletColor=ACCENT, **kw))
            story.append(Spacer(1, 4))
            lst.clear()
        lst_kind = None

    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            flush_para(); flush_list()
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i]); i += 1
            story.append(Spacer(1, 2))
            story.append(table(block, width))
            story.append(Spacer(1, 7))
            continue
        m_h = re.match(r"(#{1,3})\s+(.*)", ln)
        m_ul = re.match(r"\*\s+(.*)", ln)
        m_ol = re.match(r"\d+\.\s+(.*)", ln)
        if m_h:
            flush_para(); flush_list()
            level, text = len(m_h.group(1)), inline(m_h.group(2))
            style = {1: title, 2: h2, 3: h3}[level]
            # keep a heading with what follows it
            story.append(("HEADING", Paragraph(text, style)))
        elif m_ul or m_ol:
            flush_para()
            kind = "ul" if m_ul else "ol"
            if lst_kind and kind != lst_kind:
                flush_list()
            lst_kind = kind
            lst.append([(m_ul or m_ol).group(1)])
        elif ln.strip() == "":
            flush_para()
            if lst and not (i + 1 < len(lines) and re.match(r"(\*|\d+\.)\s+", lines[i + 1])):
                flush_list()
        elif lst and ln.startswith("  "):
            lst[-1].append(ln.strip())
        else:
            flush_list()
            para.append(ln)
        i += 1
    flush_para(); flush_list()

    # glue each heading to the next flowable so headings never end a page
    out, k = [], 0
    while k < len(story):
        s = story[k]
        if isinstance(s, tuple):
            group = [s[1]]
            k += 1
            while k < len(story) and isinstance(story[k], tuple):
                group.append(story[k][1]); k += 1
            if k < len(story):
                group.append(story[k]); k += 1
            out.append(KeepTogether(group))
        else:
            out.append(s); k += 1
    return out


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 1.2 * cm, "CEI project · iVAE → PC on benchmarks · benchmark batch (Marcos)")
    canvas.drawRightString(A4[0] - doc.rightMargin, 1.2 * cm, f"{doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.line(doc.leftMargin, 1.55 * cm, A4[0] - doc.rightMargin, 1.55 * cm)
    canvas.restoreState()


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=2 * cm,
                            bottomMargin=2.2 * cm, title="iVAE → PC on benchmarks with a known graph",
                            author="CEI project, benchmark batch", subject="Experiment report, 25 Nov 2026")
    story = build(SRC.read_text(encoding="utf-8"), doc.width)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
