#!/bin/sh
# Rebuild the report. "--figures" also redraws the charts and the pooled tables (needs results/signed-derived tables in docs/backlog/E06 and results/backlog).
set -e
cd "$(dirname "$0")"
[ "$1" = "--figures" ] && (cd ../../.. && PYTHONPATH=src .venv/bin/python docs/backlog/E04_E06_report/make_figures.py)
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" E04_E06_report.tex >"$B/out.txt" || { tail -30 "$B/out.txt"; exit 1; }; done
grep -E "Overfull|undefined|multiply" "$B/E04_E06_report.log" || true
cp "$B/E04_E06_report.pdf" .
