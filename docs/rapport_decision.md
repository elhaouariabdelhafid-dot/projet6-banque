# Rapport de décision — Projet 6 Banque

## Politique de gouvernance

Une promotion exige les quatre contrôles suivants : F1 ≥ 0,52 ; écart absolu de rappel ≤ 10 points ; chaque PSI ≤ 0,20 ; model card complète.

## Résultats observés

| Expérience | F1 | Rappel G1 | Rappel G2 | Écart | PSI maximal | Documentation | Décision | Motif de refus | Champion après |
|---|---:|---:|---:|---:|---|---|---|---|---|
| A historique | 0.5267 | 51.04% | 53.55% | 2.50 pts | 0.00607 (BILL_AMT1) | OK | ACCEPTE | — | v1 |
| B historique | 0.5228 | 51.04% | 47.34% | 3.70 pts | 0.00607 (BILL_AMT1) | OK | ACCEPTE | — | v2 |
| B démo équité | 0.8571 | 100.00% | 50.00% | 50.00 pts | 0.00607 (BILL_AMT1) | OK | REFUSE | equite | v1 |
| C démo drift | 0.5267 | 51.04% | 53.55% | 2.50 pts | 0.84948 (LIMIT_BAL) | OK | REFUSE | drift | v1 |

## Interprétation

- **A historique.** Le modèle passe les quatre contrôles. Son F1 de 0,5267 dépasse le minimum de 0,0067.
- **B historique.** Avec les marges figées sur validation, l’écart de rappel atteint 3,704 points sur le test. B est accepté et devient champion du registre historique.
- **B démo équité.** Sur 40 profils présentés dans chacun des deux groupes, les rappels sont de 100 % et 50 %. Le refus est dû uniquement à l’équité. Le F1 de cette démo décrit ce lot artificiel.
- **C démo drift.** Le modèle et le test sont identiques à ceux de A. Le F1 reste à 0,5267. Le changement de composition du lot de production fait dépasser le seuil de PSI à LIMIT_BAL.

## Comparaison des distributions de production

| Variable | PSI stable | PSI de C |
|---|---:|---:|
| LIMIT_BAL | 0.00331 | 0.84948 |
| PAY_0 | 0.00585 | 0.07886 |
| BILL_AMT1 | 0.00607 | 0.12948 |
| PAY_AMT1 | 0.00485 | 0.12589 |

**Décision finale.** B v2 est champion du registre historique. Dans le registre de démonstration, A v1 reste champion après les refus de B et C.

## Preuves

- [A historique](../reports/candidat_A/85185de71ac34da0afb1b6f4d9f422ab/rapport_A.json)
- [B historique](../reports/candidat_B/ceb4aee61f7c4a149923e9ba9257d42f/rapport_B.json)
- [B démo équité](../reports/demo_equite_B/a001be4160a64310bd6f33d0c5a5caf9/rapport_demo.json)
- [C démo drift](../reports/candidat_C/da240759f0444955b00c68f08c27c1df/rapport_C.json)

## Discussion des seuils

- **Performance — F1 minimal de 0,52.** Sur le test historique, A obtient 0,5267 et B obtient 0,5228. Avec un seuil de 0,525, A passerait encore et B serait refusé pour performance. Cet exemple montre que la décision est sensible au seuil choisi. Pour un usage bancaire, le choix devrait tenir compte du coût d’un défaut manqué et de celui d’une fausse alerte.
- **Équité — écart maximal de 10 points de rappel.** Avec les mêmes marges de décision, B présente un écart de 10,01 points sur la validation et de 3,70 points sur le test historique. La décision dépend donc aussi des clients présents dans chaque lot. Pour interpréter un résultat proche de la limite, il est utile de présenter les effectifs de défauts réels de chaque groupe avec les rappels.
- **Drift — PSI maximal de 0,20 par variable.** Dans le scénario C, le PSI de BILL_AMT1 atteint 0,12948 et celui de LIMIT_BAL atteint 0,84948. Avec un seuil de 0,10, les deux variables seraient signalées. Avec notre seuil de 0,20, seule LIMIT_BAL déclenche le refus. Avant un usage réel, on pourrait comparer plusieurs périodes stables pour estimer la fréquence des alertes.

Ces comparaisons illustrent la sensibilité des décisions. Toutes les décisions publiées dans ce rapport utilisent la politique figée avant le test final.
