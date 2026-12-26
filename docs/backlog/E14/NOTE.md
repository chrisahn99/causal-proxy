# E14 — Root-masked transfer

- With GCM, withholding the pair improves mean skeleton F1 over full input in all eight comparisons (PCA and VAE, two benchmarks, one or two masked roots). Differences range from +0.080 to +0.286.
- Against plain PC, only B01 with one hidden root has pointwise 95% GCM intervals above zero for both PCA (+0.051, 0.017 to 0.086) and VAE (+0.041, 0.014 to 0.068). Each wins on 8/10 source graphs. All eight Fisher-z LPO vs PC intervals include zero.
- 1,128/1,128 jobs, 3,196 scores verified from adjacency matrices, 0 failures or timeouts. 188 masks on 56 source graphs. Commit 4246d486b92dfb00e6dca0e23575fbe95e82c9bb. From job list to final tables, 1 h 13 min 49 s on 8 processes.

## Reading the files

- par_graphe.csv averages the available masks per source graph, method and mask size. moyennes.csv averages these values across graphs. The original orientations were kept for all graphs.
- paired_f1.csv gives left minus right paired differences in skeleton F1. First average masks within source graph and q, then average the graph differences with equal weight. Percentile intervals resample graph differences with replacement 10,000 times (NumPy default_rng(26) reset per contrast, world_id sorted lexicographically). Win/tie/loss uses tolerance 1e-10. No multiplicity adjustment. clean_f1 excludes G01 g23, g37, g42, g50, flagged for possible transposition. Only g23 appears for q=2 among these four.
- PC = no proxy, H = oracle, P = PCA, V = VAE, L = withheld input (exact for PCA, five-block for VAE), + = added posterior variance. The pair column uses these codes. LRpS + GES appears separately in the original tables.
- There are 10/10 source graphs in B01 and 46/29 in G01 at q=1/2. For G01, 12 single-root masks and two double-root masks have no C pairs. Undefined C shares are ignored by the mean, never replaced with zero. F1 uses every graph. Some progress lines are incomplete. Job IDs, result parts, adjacency files and recomputed scores agree.
- See Rapport_E14.pdf for the full tables and limits.
