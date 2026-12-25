#!/bin/sh
# Rebuild the report. "--figures" also redraws the charts (uses the tables of E10a, b, c).
set -e
cd "$(dirname "$0")"
[ "$1" = "--figures" ] && (cd ../../.. && PYTHONPATH=src "${PYTHON:-python}" docs/backlog/E10_report/make_figures.py)
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" E10_report.tex >"$B/out.txt" || { tail -30 "$B/out.txt"; exit 1; }; done
grep -E "Overfull|undefined|multiply" "$B/E10_report.log" || true
cp "$B/E10_report.pdf" .
