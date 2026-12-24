# E07 · Second measurement in nonlinear worlds

- Full input passes the scope check in all 12 cells. At c = 4, 10, 18, mean GCM gains net of the no-proxy change are +0.535, +0.374, +0.352 (PCA) and +0.387, +0.350, +0.335 (iVAE). Every paired gain is positive under both GCM and Fisher-z.
- Block LPO gains are smaller. The 95% interval includes zero at c = 4 for both tests and at c = 10 for Fisher-z. At c = 18, polynomial reflection still reduces second-view F1 for full-input iVAE under GCM by 0.075 (95% interval for the change −0.096 to −0.054).
- 36/36 MLP worlds, 12 per c (seeds 2320–2331 reused across c), 0 failures, 0 exclusions. Run commit 9ae4df0f6f0933a89c90c5c73afa6bcc6ef2f1ce. Intervals bootstrap the paired world differences 5,000 times within each c.

## Files

The official tables are in c4, c10 and c18. Run from the repository root with PYTHONPATH=src.

    python scripts/signed_report.py --root results/backlog/E07 --out docs/backlog/E07 --split c

paired_worlds.csv contains the 216 matched contrasts (36 × 3 proxies × 2 tests). paired_summary.csv reports raw F1, net gains, dispersion and diagnostics across 12 worlds per cell. controls.csv reports no-proxy and true-H results. Gain = (F1 view 2 − F1 view 1) with the native proxy minus the same change without a proxy. The nonlinear reflection uses degree-three polynomials in H. This is a simulation diagnostic, not a practical correction. See Rapport_E07.pdf for details.
