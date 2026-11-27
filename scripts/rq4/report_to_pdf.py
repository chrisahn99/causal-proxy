"""Render a Markdown report to PDF: Markdown -> styled HTML (python-markdown) -> PDF (headless Chrome).

    python scripts/rq4/report_to_pdf.py docs/rq4/session_report_2026-11-27_iter_1.md
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10pt; line-height: 1.42;
       color: #1a1a19; max-width: 100%; }
h1 { font-size: 17pt; margin: 0 0 6pt; color: #0b0b0b; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #d6d5cf; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p, li { margin: 3pt 0; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #2a78d6; background: #f3f6fb; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.6pt; background: #f1f0ec; padding: 0 2px; border-radius: 2px; }
pre { background: #f1f0ec; padding: 6pt 8pt; border-radius: 3px; overflow-x: hidden; white-space: pre-wrap;
      font-size: 7.8pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 7.8pt; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #d6d5cf; padding: 2.5pt 5pt; vertical-align: top; }
th { background: #f1f0ec; text-align: left; }
img { max-width: 100%; max-height: 120mm; display: block; margin: 6pt auto; page-break-inside: avoid; }
"""


def main(md_path: str, pdf_path: str | None = None):
    md = Path(md_path).resolve()
    pdf = Path(pdf_path).resolve() if pdf_path else md.with_suffix(".pdf")
    import re
    text = md.read_text()
    # python-markdown needs 4-space indents for content nested in numbered items ("1. " is 3 wide)
    text = re.sub(r"(?m)^   (?=\S)", "    ", text)
    text = re.sub(r"(?m)^      (?=\S)", "        ", text)
    # python-markdown needs a blank line before a list that follows a paragraph or a table
    item = re.compile(r"^\s*([-*]|\d+\.)\s")
    lines, out, in_code = text.split("\n"), [], False
    for ln in lines:
        if ln.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and item.match(ln) and out and out[-1].strip() and not item.match(out[-1]):
            out.append("")
        out.append(ln)
    text = "\n".join(out)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    title = md.stem
    html = md.with_suffix(".print.html")
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>")
    try:
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                        html.as_uri()], check=True, capture_output=True)
    finally:
        html.unlink(missing_ok=True)
    print("wrote", pdf)


if __name__ == "__main__":
    main(*sys.argv[1:])
