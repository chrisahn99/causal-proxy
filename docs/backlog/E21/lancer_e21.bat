@echo off
rem E21 : refaire l'etude du 22 decembre depuis un clone propre. A lancer depuis la racine du clone, env active.
rem Reprenable : si ca coupe, relancer la meme commande, les calculs finis sont gardes.
set PYTHONPATH=src
set W=6
if not "%1"=="" set W=%1
for %%s in (signed corrections null second_view swap) do (
  echo ==== %%s
  python scripts/signed_study.py --config configs/signed_coupling/%%s.yaml --out results/signed/%%s --workers %W% || exit /b 1
)
python scripts/signed_report.py --root results/signed --out results/e21_tables || exit /b 1
python scripts/signed_population_lpo.py --out results/e21_tables/population_lpo.csv || exit /b 1
python "%~dp0comparer_e21.py" docs/signed_coupling results/e21_tables
