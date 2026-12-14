# Projet 6 — Gouvernance CI/CD d’un modèle bancaire

Binôme : Abdelhafid El Haouari et Ismail Zahraoui— ENSA de Fès.

## Objectif
Autoriser ou bloquer la promotion d’un modèle de prédiction de défaut
de paiement selon quatre contrôles : performance, équité, drift et documentation.

## Reproduire la préparation des données sous Ubuntu
Depuis la racine du dépôt :

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python src/download_data.py
    python src/check_data.py

## Résultats de référence
- 30 000 clients distincts, 25 colonnes, aucune valeur manquante.
- Cible : 23 364 clients sans défaut et 6 636 avec défaut.
- CSV généré : data/processed/credit.csv
- SHA-256 du fichier Excel source :
  30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933

Source : I-Cheng Yeh, Default of Credit Card Clients, UCI, CC BY 4.0.
https://doi.org/10.24432/C55S3H
