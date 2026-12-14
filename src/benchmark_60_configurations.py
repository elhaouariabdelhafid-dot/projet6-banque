import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from imblearn.over_sampling import KMeansSMOTE, SMOTE
from imblearn.under_sampling import ClusterCentroids
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DOSSIER = ROOT / "reports/benchmark"
SORTIE = DOSSIER / "resultats_configurations.csv"
ANCIEN = DOSSIER / "16_configurations.csv"
URL = "https://archive.ics.uci.edu/static/public/350/data.csv"



def charger_donnees():
    # Même source et même ordre de clients que dans le benchmark du notebook.
    local = ROOT / "data/raw/uci_350.csv"
    df = pd.read_csv(local if local.exists() else URL)
    colonnes = {"ID", "Y", *(f"X{i}" for i in range(1, 24))}
    if not colonnes.issubset(df.columns):
        raise ValueError("Le CSV UCI doit contenir ID, X1 à X23 et Y.")
    if len(df) != 30000 or df.ID.nunique() != 30000:
        raise ValueError("30 000 identifiants clients distincts sont attendus.")
    if set(df.Y) != {0, 1} or set(df.X2) != {1, 2}:
        raise ValueError("Valeurs inattendues dans la cible ou le groupe SEX.")
    return df.sort_values("ID").reset_index(drop=True)


def diviser(df, fraction_validation):
    strates = df.X2.astype(str) + "_" + df.Y.astype(str)
    return train_test_split(
        df, test_size=fraction_validation, stratify=strates, random_state=42
    )


def variables(df):
    # ID et Y sont exclus. X2 (SEX) sert uniquement à l'audit d'équité.
    x = df[[f"X{i}" for i in range(1, 24) if i not in (2, 3, 4)]].copy()
    for col in ["X3", "X4"]:
        for code in [1, 2, 3]:
            x[f"{col}_{code}"] = (df[col] == code).astype(int)
    for col in [f"X{i}" for i in range(6, 12)]:
        x[col] = np.where(x[col] < 0, -1, x[col] + 1)
    return x


def evaluer(modele, x_valid, valid):
    pred = modele.predict(x_valid)
    if hasattr(modele, "decision_function"):
        scores = modele.decision_function(x_valid)
    else:
        scores = modele.predict_proba(x_valid)[:, 1]

    tn, fp, fn, tp = confusion_matrix(valid.Y, pred, labels=[0, 1]).ravel()
    rappels = {}
    for g in [1, 2]:
        positifs = ((valid.X2 == g) & (valid.Y == 1)).to_numpy()
        if not positifs.any():
            raise ValueError(f"Aucun défaut observé en validation pour SEX={g}")
        rappels[g] = float(pred[positifs].mean())

    return {
        "accuracy": accuracy_score(valid.Y, pred),
        "precision": precision_score(valid.Y, pred, zero_division=0),
        "rappel": recall_score(valid.Y, pred),
        "f1": f1_score(valid.Y, pred),
        "roc_auc": roc_auc_score(valid.Y, scores),
        "average_precision": average_precision_score(valid.Y, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "rappel_sexe_1": rappels[1],
        "rappel_sexe_2": rappels[2],
        "ecart_rappel": abs(rappels[1] - rappels[2]),
    }


def main():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    df = charger_donnees()

    # Reproduire exactement les quatre lots du guide.
    train_guide, reste = diviser(df, 0.40)
    reste, production = diviser(reste, 0.25)
    valid_guide, test_final = diviser(reste, 0.50)
    assert [len(x) for x in (train_guide, valid_guide, test_final, production)] == [
        18000, 4500, 4500, 3000
    ]

    dev = pd.concat([train_guide, valid_guide])
    divisions = {
        "80/20": (train_guide, valid_guide),
        "75/25": diviser(dev, 0.25),
        "70/30": diviser(dev, 0.30),
    }

    modeles = {
        "Régression logistique": LogisticRegression(
            C=1, max_iter=1000, random_state=24
        ),
        "SVM": SVC(C=1, kernel="rbf", gamma="scale", cache_size=500),
        "Arbre de décision": DecisionTreeClassifier(
            max_depth=5, criterion="entropy", random_state=24
        ),
        "Forêt aléatoire": RandomForestClassifier(
            n_estimators=100, criterion="entropy", random_state=24, n_jobs=2
        ),
    }

    preparations = {
        "Sans PCA": None,
        "PCA": None,
        "PCA + SMOTE": SMOTE(random_state=24),
        "PCA + KMeansSMOTE": KMeansSMOTE(
            cluster_balance_threshold=0.00001, random_state=24
        ),
        "PCA + ClusterCentroids": ClusterCentroids(random_state=24),
    }

    lignes = []
    for division, (train, valid) in divisions.items():
        print(f"\nDivision {division} : {len(train)} train / {len(valid)} validation")

        # On ajuste le scaler et la PCA sur l'entraînement uniquement.
        scaler = MinMaxScaler()
        x_train = scaler.fit_transform(variables(train))
        x_valid = scaler.transform(variables(valid))

        pca = PCA(n_components=12, svd_solver="full")
        train_pca = pca.fit_transform(x_train)
        valid_pca = pca.transform(x_valid)

        for preparation, sampler in preparations.items():
            if preparation == "Sans PCA":
                xt, xv = x_train, x_valid
            else:
                xt, xv = train_pca, valid_pca

            yt = train.Y.to_numpy()
            if sampler is not None:
                print(f"  Préparation de {preparation}…", flush=True)
                xt, yt = clone(sampler).fit_resample(xt, yt)

            # Les quatre algorithmes voient les mêmes exemples préparés.
            for nom, prototype in modeles.items():
                modele = clone(prototype)
                modele.fit(xt, yt)
                mesures = evaluer(modele, xv, valid)
                lignes.append({
                    "division_dev": division,
                    "n_train": len(train),
                    "n_validation": len(valid),
                    "graine_division": 42,
                    "modele": nom,
                    "preparation": preparation,
                    "parametres": json.dumps(modele.get_params(), sort_keys=True),
                    **mesures,
                })
                print(
                    f"[{len(lignes):02d}/60] {nom} | {preparation} | "
                    f"F1={mesures['f1']:.4f} | écart={mesures['ecart_rappel']:.4f}",
                    flush=True,
                )

    resultats = pd.DataFrame(lignes)
    cles = ["division_dev", "modele", "preparation"]
    assert len(resultats) == 60 and not resultats.duplicated(cles).any()
    assert resultats.groupby("division_dev").size().eq(20).all()
    assert resultats[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(
        resultats["n_validation"]
    ).all()

    resultats = resultats.sort_values(
        ["division_dev", "f1", "ecart_rappel"], ascending=[False, False, True]
    )

    # Vérifier la nouvelle sortie avant de remplacer l'ancien benchmark.
    with TemporaryDirectory(dir=DOSSIER) as tmp:
        fichier_tmp = Path(tmp) / SORTIE.name
        resultats.to_csv(fichier_tmp, index=False)
        assert len(pd.read_csv(fichier_tmp)) == 60
        fichier_tmp.replace(SORTIE)

    ANCIEN.unlink(missing_ok=True)

    print(f"\n60 configurations enregistrées dans {SORTIE}")
    print("\nMeilleur F1 observé pour chaque division :")
    colonnes = ["division_dev", "modele", "preparation", "f1", "ecart_rappel"]
    print(resultats.groupby("division_dev").head(1)[colonnes].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
