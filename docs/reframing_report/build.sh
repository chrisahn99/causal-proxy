#!/bin/sh
# Rebuild the report. Charts need results/signed (see docs/SIGNED_COUPLING.md, Section 2); skip that line to keep the versioned ones.
set -e
cd "$(dirname "$0")"
[ "$1" = "--figures" ] && (cd ../.. && PYTHONPATH=src .venv/bin/python docs/reframing_report/make_figures.py)
B=$(mktemp -d)
for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$B" reframing_report.tex >"$B/out.txt" || { tail -30 "$B/out.txt"; exit 1; }; done
grep -E "Overfull|undefined|multiply" "$B/reframing_report.log" || true
cp "$B/reframing_report.pdf" .
