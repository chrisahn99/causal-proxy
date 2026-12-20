# RQ1 : résultats du protocole pré-enregistré (16 décembre 2026)

Protocole : `PROTOCOLE.md`. Données : `resultats/protocole/`. Analyse : `scripts/rq1/analyse_protocole.py`.

## Couverture

- `principal.csv` : 943 tâches sur 1 080 (87 %). Il manque des graines dans les cadres les plus lourds (k = 15, N = 5 000), dont mlp, A, k = 15, degré 0, N = 5 000 (1 graine sur 30). Relancer `rq1_protocole_principal.sbatch` pour compléter (les tâches faites sont sautées).
- `nonlineaire.csv` : complet (240 tâches, 30 graines par cadre).

## Hypothèses (grille principale)

| | Hypothèse | Résultat |
|---|---|---|
| H1 | sans liens X-X, la correction réduit les paires confondues reliées | confirmée : linéaire 71 % -> 0,9 % ; mlp 62 % -> 19 % (Wilcoxon, p < 1e-15) |
| H2 | avec liens X-X, le bruit structuré améliore la F1 de squelette | confirmée : linéaire 0,60 -> 0,90 ; mlp 0,55 -> 0,68 |
| H4 | calibration à 5 % sur les paires nulles | non confirmée : 15 % sur les paires confondues (oracle 5,4 %, LRpS 5,1 %) |
| H5 | au rôle B, l'avantage diminue et l'écart spectral baisse | en partie : écart de F1 avec LRpS -0,13 au lieu de -0,03 ; écart spectral 8,5 (A) contre 1,5 (B) |

Contre les baselines (F1, Wilcoxon apparié, Holm) : la méthode principale bat PC, PC avec u, FCI et l'iVAE non corrigé dans 21 à 24 cadres sur 24 ; elle perd contre LRpS + PC et LRpS + GES dans 18 à 19 cadres sur 24 (écart moyen -0,03 en linéaire, rôle A ; -0,13 en rôle B et en mlp).

## Test non linéaire (H6)

Part des paires confondues reliées, mécanisme mlp, N = 2 000 :

| | Fisher-z | GCM |
|---|---|---|
| vrai H | 16,8 % | 1,1 % |
| iVAE (non corrigé) | 35 % | 34 % |
| aucun proxy | 43 % | 41 % |

- Première partie confirmée : avec le vrai H, GCM fait passer les paires confondues reliées de 16,8 % à 1,1 % (120 cadres appariés, p < 1e-20). Les 20 à 33 % observés en mlp avec le vrai H venaient du test de Fisher.
- Seconde partie réfutée : l'écart entre l'iVAE et le vrai H ne disparaît pas avec GCM, il se creuse. En non linéaire, la confusion résiduelle vient du proxy (R² environ 0,5), pas du test.
- En linéaire, GCM et Fisher donnent les mêmes résultats (contrôle).

## Ce qu'on retient

1. La correction et le bruit structuré tiennent sur 30 graines, dans leurs conditions.
2. L'écart spectral détecte le cas où u agit aussi sur X.
3. Limites : calibration imparfaite (15 % au lieu de 5 %) et LRpS meilleur.
4. En non linéaire, il faut un test adapté (GCM) ; la correction n'existe pas encore pour GCM.

Suite : croisement RQ1 x RQ2 sur la branche `exp/rq1xrq2-lpo-correction` (correction recalée pour les proxys leave-pair-out, cadre commun de Chris du 18 décembre).
