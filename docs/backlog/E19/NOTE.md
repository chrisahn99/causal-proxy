# E19 — Physical light tunnel

- The primary prediction in PROTOCOL.md failed. Under GCM, full and exact leave-pair-out PCA both keep the same green–blue false edge (1/118 other nonedges, delta 0).
- Withholding the pair still raises skeleton F1 from 0.133 to 0.311. True positives increase from 3 to 7, while false edges among children of red fall from 9 to 5. Plain PC scores 0.178, oracle PC 0.333 and LRpS + GES 0.320. This single case cannot establish the signed mechanism.
- One physical graph, red hidden, 1,000 of 10,000 uniform_reference rows (seed 1901), 6/6 jobs, 13 verified scores, 0 errors or timeouts. Commit a012526b4f573179df68f91a8ff666b0bfa14470. Job list to scores.csv took 1 min 14 s on 4 processes.

## Additional check after the main run

The backlog says to copy E14. We also reran exactly that YAML with the E19 input and a different study name in an isolated output directory. This is a sensitivity check, not an independent experiment. The context is constant. All 13 common adjacency matrices were identical. The added variance correction provides four extra Fisher-z comparisons. Corrected PCA full and LPO tie at 0.213. The prespecified GCM result is unchanged.

The supplemental YAML and all 17 scores are in audit_E14/. To repeat after preparing E19, run from the project root with PYTHONPATH=src.

    python scripts/proxy_sweep.py --config docs/backlog/E19/audit_E14/E19_copy_E14.yaml --out results/backlog/E19_sensitivity --workers 4

The replay took 2 min 09 s from jobs.csv to runs.csv. Its scores are kept separate from scores.csv, contrasts.csv and the original manifest. The primary comparison is unchanged. See Rapport_E19.pdf and PROTOCOL.md.
