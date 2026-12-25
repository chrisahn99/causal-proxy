#!/bin/sh
# Rebuild the report. "--figures" also redraws the charts from the committed tables (needs the project's Python on PATH as python).
set -e
cd "$(dirname "$0")"
[ "$1" = "--figures" ] && (cd ../../.. && PYTHONPATH=src python docs/backlog/E15/make_figures.py)
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" E15_report.tex >"$B/out.txt" || { tail -30 "$B/out.txt"; exit 1; }; done
grep -E "Overfull|undefined|multiply" "$B/E15_report.log" || true
cp "$B/E15_report.pdf" .
