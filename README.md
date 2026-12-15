# Projet 6 — Gouvernance CI/CD d’un modèle bancaire

**Abdelhafid El Haouari et Ismail Zahraoui — ENSA de Fès**

Ce projet automatise la décision de promouvoir un modèle de prédiction du défaut de paiement. Chaque candidat est évalué selon quatre critères. Dans MLflow, l’alias `champion` désigne la version retenue. Si un contrôle échoue, le candidat reste enregistré avec son motif de refus et la version précédente conserve l’alias.

**Résultat de la démonstration.** A reste champion. B est refusé pour un écart de rappel de 50 points entre les groupes. C est refusé pour un PSI de 0,84948 sur le plafond de crédit (`LIMIT_BAL`). Les deux scénarios illustrent pourquoi un F1 suffisant ne garantit pas la promotion.

[Lire le rapport de décision et la discussion des seuils](docs/rapport_decision.md)

## 1. Données et sélection du modèle

Le jeu de données *Default of Credit Card Clients* contient **30 000 clients distincts**, 25 colonnes et aucune valeur manquante. La cible comprend 23 364 clients sans défaut de paiement et 6 636 avec défaut. Les données proviennent du dépôt UCI et sont distribuées sous licence CC BY 4.0. [Source — I-Cheng Yeh, UCI](https://doi.org/10.24432/C55S3H)

| Lot | Clients | Utilisation |
|---|---:|---|
| Développement | 22 500 | Comparer les modèles et choisir leur configuration |
| Test final | 4 500 | Évaluer la performance et l’équité une fois les choix fixés |
| Production simulée | 3 000 | Comparer la distribution des variables à celle de l’entraînement |

Le benchmark compare **60 configurations** sur le lot de développement, en combinant quatre algorithmes, cinq préparations et trois divisions entraînement/validation. **SVM + PCA + SMOTE** obtient le meilleur F1 de validation dans chaque division.

| Division | Entraînement | Validation | F1 de validation du SVM + PCA + SMOTE |
|---|---:|---:|---:|
| 80/20 | 18 000 | 4 500 | 0,5457 |
| 75/25 | 16 875 | 5 625 | 0,5094 |
| 70/30 | 15 750 | 6 750 | 0,5187 |

La configuration 80/20 est retenue pour A. Les 4 500 clients de **validation** servent à la sélection. Les 4 500 clients du **test final** forment un lot distinct. [Résultats des 60 configurations](reports/benchmark/resultats_configurations.csv)

## 2. Règles de promotion

Les seuils sont fixés avant le test final. La promotion exige la réussite des quatre contrôles. [Politique de gouvernance](config/policy_A.json)

| Contrôle | Condition d’acceptation |
|---|---|
| Performance | F1 de la classe « défaut » ≥ 0,520 |
| Équité | Écart absolu de rappel entre les groupes `SEX=1` et `SEX=2` ≤ 10 points de pourcentage |
| Drift | PSI (*Population Stability Index*) ≤ 0,20 pour chaque variable surveillée. Une variable requise absente ou un PSI incalculable entraîne un refus. |
| Documentation | La model card contient les champs exigés, la version attendue, le F1 de test et les rappels des deux groupes. |

Le rappel d’un groupe est la proportion de défauts réels que le modèle détecte dans ce groupe. Ainsi, des rappels de 100 % et de 50 % donnent un écart de **50 points**.

## 3. Décisions observées dans MLflow

| Registre et candidat | F1 | Écart de rappel | PSI maximal | Décision | Champion après |
|---|---:|---:|---:|---|---|
| Historique — A | 0,5267 | 2,50 points | 0,00607 | Accepté | A · v1 |
| Historique — B | 0,5228 | 3,70 points | 0,00607 | Accepté | B · v2 |
| Démo — B | 0,8571 | 50,00 points | 0,00607 | Refusé pour équité | A · v1 |
| Démo — C | 0,5267 | 2,50 points | 0,84948 | Refusé pour drift | A · v1 |

**Pourquoi B apparaît deux fois.** Sur le test final historique, B respecte les quatre règles et devient champion. La démonstration utilise ensuite un lot contrôlé pour vérifier le comportement du pipeline en cas d’inéquité. Le F1 de 0,8571 décrit ce lot artificiel. Le rapport enregistre le motif `equite` et le passage de l’alias de `v1` à `v1`.

**Pourquoi C est refusé avec le même F1 que A.** Le modèle et le test de performance restent identiques. Le scénario C modifie la composition du lot de production simulée. Le PSI de `LIMIT_BAL` passe de 0,00331 à 0,84948, au-dessus du seuil de 0,20. La version de C est enregistrée et A conserve l’alias `champion`.

[Rapport A](reports/candidat_A/85185de71ac34da0afb1b6f4d9f422ab/rapport_A.json) · [Rapport B historique](reports/candidat_B/ceb4aee61f7c4a149923e9ba9257d42f/rapport_B.json) · [Rapport B démo](reports/demo_equite_B/a001be4160a64310bd6f33d0c5a5caf9/rapport_demo.json) · [Rapport C](reports/candidat_C/da240759f0444955b00c68f08c27c1df/rapport_C.json)

## 4. Installer et lancer les tests

Depuis la racine du dépôt, sous Ubuntu ou WSL avec Python 3.10 :

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-benchmark.txt pytest
PYTHONPATH=src python -m pytest -v tests/
```

La suite de référence compte **27 tests**. Elle vérifie notamment les seuils exacts, les dépassements, les PSI incalculables et les règles de documentation. GitHub Actions exécute la suite lors des push et des pull requests sur `main`. Les scripts d’évaluation appliquent ensuite les contrôles aux candidats et enregistrent les décisions dans MLflow. [Workflow GitHub Actions](.github/workflows/tests-gouvernance.yml)

## 5. Reproduire les expériences sous Ubuntu ou WSL

### Préparer les données

```bash
python src/download_data.py
python src/check_data.py
```

Le CSV préparé est `data/processed/credit.csv`. L’empreinte SHA-256 de référence du fichier Excel source est `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.

Pour utiliser la copie locale des données de ce projet avec le benchmark :

```bash
mkdir -p data/raw
test -f data/raw/uci_350.csv || cp data/processed/credit.csv data/raw/uci_350.csv
```

### Rejouer le benchmark et l’évaluation historique

Ces commandes entraînent et évaluent les modèles. Une nouvelle exécution d’évaluation peut créer un nouveau run et une nouvelle version dans le registre local. Les numéros de version du tableau correspondent aux exécutions documentées.

```bash
python -u src/benchmark_60_configurations.py
python -u src/evaluer_candidat_A.py
python -u src/preparer_candidat_B.py
python -u src/evaluer_candidat_B.py
```

### Rejouer les deux refus dans le même registre de démonstration

Lancer d’abord le scénario d’équité de B :

```bash
python -u src/demo_refus_equite_B.py
```

À la fin, le script affiche **Base MLflow de démo**. Copier le chemin absolu affiché, puis exécuter ces commandes dans le même terminal. La première demande de coller ce chemin et d’appuyer sur Entrée.

```bash
read -r -p "Chemin absolu de demo.db : " DEMO_DB
test -f "$DEMO_DB" && python -u src/evaluer_candidat_C.py --demo-db "$DEMO_DB"
```

Pour vérifier le blocage, lire le **motif de refus** et le **champion avant et après** dans chaque rapport. Le résultat attendu est `equite` pour B, `drift` pour C et `v1 -> v1` pour le champion de démo.

## 6. Consulter MLflow

Pour consulter le registre historique depuis la racine du projet :

```bash
test -f mlflow.db && mlflow server \
  --backend-store-uri "sqlite:///$PWD/mlflow.db" \
  --host 127.0.0.1 --port 5000
```

Pour consulter le registre de démo, utiliser le terminal dans lequel `DEMO_DB` a été défini :

```bash
test -f "$DEMO_DB" && mlflow server \
  --backend-store-uri "sqlite:///$DEMO_DB" \
  --host 127.0.0.1 --port 5001
```

Ouvrir **Experiments** pour consulter les runs, les métriques et les rapports. Ouvrir **Models** pour consulter les versions et vérifier quelle version porte l’alias `champion`.

[MLflow historique — port 5000](http://127.0.0.1:5000) · [MLflow démo — port 5001](http://127.0.0.1:5001)
