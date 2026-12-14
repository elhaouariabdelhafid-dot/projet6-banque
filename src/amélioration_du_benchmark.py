"""Améliorations du benchmark : variables, paramètres, seuil de décision.

À placer dans le même dossier que benchmark_60_configurations.py.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from benchmark_60_configurations import (DOSSIER, charger_donnees, diviser,
                                         variables)

# Passez à True UNE SEULE FOIS, quand votre choix est définitif.
EVALUER_TEST = False


def nouvelles_variables(df):
    x = variables(df)
    retards = df[[f"X{i}" for i in range(6, 12)]]
    x["utilisation"] = df.X12 / df.X1                    # relevé sept. / plafond
    x["nb_mois_retard"] = (retards > 0).sum(axis=1)
    x["retard_max"] = retards.max(axis=1).clip(lower=0)
    # Part du relevé d'août payée en septembre (bornée entre 0 et 5).
    x["part_payee"] = (df.X18 / df.X13.clip(lower=1)).clip(0, 5)
    return x


def scores_de(modele, x):
    if hasattr(modele, "decision_function"):
        return modele.decision_function(x)
    return modele.predict_proba(x)[:, 1]


def meilleur_seuil(y, scores):
    precision, rappel, seuils = precision_recall_curve(y, scores)
    f1 = 2 * precision * rappel / np.maximum(precision + rappel, 1e-12)
    return seuils[np.argmax(f1[:-1])]


def candidats():
    scaler = ("scaler", MinMaxScaler())
    return {
        "SVM + SMOTE": (
            Pipeline([scaler, ("smote", SMOTE(random_state=24)),
                      ("modele", SVC(cache_size=1000))]),
            {"modele__C": [0.3, 1, 3]},
        ),
        "SVM balanced": (
            Pipeline([scaler, ("modele", SVC(class_weight="balanced", cache_size=1000))]),
            {"modele__C": [0.3, 1, 3]},
        ),
        "Forêt balanced": (
            Pipeline([("modele", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=24))]),
            {"modele__max_depth": [6, 10], "modele__min_samples_leaf": [5, 20]},
        ),
        "Gradient boosting": (
            Pipeline([("modele", HistGradientBoostingClassifier(random_state=24))]),
            {"modele__learning_rate": [0.03, 0.1], "modele__max_leaf_nodes": [15, 31],
             "modele__max_iter": [100, 200]},
        ),
    }


def main():
    df = charger_donnees()

    # Mêmes lots que le benchmark.
    train_guide, reste = diviser(df, 0.40)
    reste, _production = diviser(reste, 0.25)
    valid_guide, test_final = diviser(reste, 0.50)
    dev = pd.concat([train_guide, valid_guide])

    x_dev, y_dev = nouvelles_variables(dev), dev.Y
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    lignes, modeles = [], {}
    for nom, (pipeline, grille) in candidats().items():
        print(f"Recherche : {nom}…", flush=True)
        recherche = GridSearchCV(pipeline, grille, scoring="average_precision", cv=cv)
        recherche.fit(x_dev, y_dev)
        modele = recherche.best_estimator_

        # Seuil choisi sur des prédictions hors entraînement.
        methode = "decision_function" if hasattr(modele, "decision_function") else "predict_proba"
        scores = cross_val_predict(modele, x_dev, y_dev, cv=cv, method=methode)
        if scores.ndim == 2:
            scores = scores[:, 1]
        seuil = meilleur_seuil(y_dev, scores)
        pred = (scores >= seuil).astype(int)

        modeles[nom] = (modele, seuil)
        lignes.append({
            "modele": nom,
            "f1": f1_score(y_dev, pred),
            "precision": precision_score(y_dev, pred),
            "rappel": recall_score(y_dev, pred),
            "average_precision": average_precision_score(y_dev, scores),
            "seuil": seuil,
            "parametres": recherche.best_params_,
        })

    resultats = pd.DataFrame(lignes).sort_values("f1", ascending=False)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(DOSSIER / "ameliorations.csv", index=False)
    print(resultats.drop(columns="parametres").to_string(index=False))

    if EVALUER_TEST:
        nom = resultats.iloc[0].modele
        modele, seuil = modeles[nom]
        pred = (scores_de(modele, nouvelles_variables(test_final)) >= seuil).astype(int)
        print(f"\nTest final : {nom}")
        print(f"F1={f1_score(test_final.Y, pred):.4f} "
              f"précision={precision_score(test_final.Y, pred):.4f} "
              f"rappel={recall_score(test_final.Y, pred):.4f}")
        for sexe in [1, 2]:
            m = (test_final.X2 == sexe).to_numpy()
            print(f"Rappel SEX={sexe} : {recall_score(test_final.Y[m], pred[m]):.4f}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()