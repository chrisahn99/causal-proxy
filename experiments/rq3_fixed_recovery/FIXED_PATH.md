# Vérification à observations fixes

Contrôle exploratoire proposé par l’assistant après la courbe de couplage des innovations. L’observation qui l’a motivé est le passage d’un bénéfice à une perte de F1, face à PC sur X, entre les corrélations 0,50 et 0,75. Cette analyse réutilise les mondes précédents.

La seconde vue change la réalisation de X. Pour exclure cet effet, garder tous les X et H et les moments de (1,H,Z) fixes. Faire varier la covariance entre les résidus de X et Z après régression sur H du niveau nul au niveau natif. Le test porte sur le signe du contraste en F1 face au même PC sans bloc. Le chemin n’est pas un estimateur à une vue. Sa définition exacte est donnée dans le README et dans fixed.py.

Sur les 48 nouveaux mondes à 300 lignes, les gains de F1 sont +0,122 [0,100, 0,144] à t = 0,50 et −0,035 [−0,063, −0,007] à t = 0,75. Le changement de signe apparaît aussi à 1 200 observations et sur les 80 mondes d’archive aux deux tailles. La grille ne situe pas un seuil universel. Elle montre également que le F1 à t = 0 n’est pas maximal parmi les cinq points observés.
