#!/bin/sh
# Rebuild the report. "--figures" also redraws the charts (needs results/signed and results/backlog).
set -e
cd "$(dirname "$0")"
[ "$1" = "--figures" ] && (cd ../../.. && PYTHONPATH=src .venv/bin/python docs/backlog/E01_E17_report/make_figures.py)
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" E01_E17_report.tex >"$B/out.txt" || { tail -30 "$B/out.txt"; exit 1; }; done
grep -E "Overfull|undefined|multiply" "$B/E01_E17_report.log" || true
cp "$B/E01_E17_report.pdf" .
