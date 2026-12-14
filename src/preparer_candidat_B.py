import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import f1_score

from benchmark_60_configurations import charger_donnees, diviser
from governance import controle_equite


ROOT = Path(__file__).resolve().parents[1]
NOM_MODELE = "banque-defaut-svm"
VERSION_A = "1"
RUN_A = "85185de71ac34da0afb1b6f4d9f422ab"
FEATURES = [f"X{i}" for i in range(1, 24) if i != 2]


def main():
    politique = json.loads(
        (ROOT / "config/policy_A.json").read_text(encoding="utf-8")
    )
    marge_a = float(politique["decision_margin"])
    seuil_equite = float(politique["max_recall_gap"])

    # Charger exactement la version de A vérifiée dans MLflow.
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    version = client.get_model_version(NOM_MODELE, VERSION_A)
    if version.run_id != RUN_A:
        raise RuntimeError("La version 1 de ce registre ne correspond pas au run de A.")

    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}/{VERSION_A}")

    # Reconstituer le lot de validation avec le découpage du benchmark.
    df = charger_donnees()
    _, reste = diviser(df, 0.40)
    reste, _ = diviser(reste, 0.25)
    valid, _ = diviser(reste, 0.50)
    assert len(valid) == 4500

    scores = modele.decision_function(valid[FEATURES])
    sexe = valid["X2"].to_numpy()
    y = valid["Y"].to_numpy()

    # La première ligne reproduit A. Les suivantes simulent B.
    marges_g2 = [marge_a, 0.10, 0.25, 0.50, 0.75, 1.00]
    lignes = []

    for marge_g2 in marges_g2:
        seuils = np.where(sexe == 2, marge_g2, marge_a)
        pred = (scores >= seuils).astype(int)

        groupes = {}
        for g in (1, 2):
            positifs = (sexe == g) & (y == 1)
            total = int(positifs.sum())
            if total == 0:
                raise ValueError(f"Aucun défaut réel en validation pour SEX={g}.")
            groupes[str(g)] = {
                "defauts_reels": total,
                "defauts_detectes": int(pred[positifs].sum()),
            }

        g1, g2 = groupes["1"], groupes["2"]
        r1 = g1["defauts_detectes"] / g1["defauts_reels"]
        r2 = g2["defauts_detectes"] / g2["defauts_reels"]

        lignes.append({
            "marge_g1": marge_a,
            "marge_g2": marge_g2,
            "f1_validation": f1_score(y, pred),
            "rappel_g1": r1,
            "rappel_g2": r2,
            "ecart_rappel": abs(r1 - r2),
            "equite_ok": controle_equite(groupes, politique),
        })

    tableau = pd.DataFrame(lignes)
    dossier = ROOT / "reports/candidat_B"
    dossier.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(dossier / "validation_marges.csv", index=False)
    print(tableau.to_string(index=False, float_format="{:.4f}".format))

    # Règle de sélection : première marge testée qui fait échouer l'équité
    # en réduisant le rappel du groupe 2 par rapport au groupe 1.
    candidats = tableau[
        (tableau["marge_g2"] > marge_a)
        & (~tableau["equite_ok"])
        & (tableau["rappel_g2"] < tableau["rappel_g1"])
    ]
    if candidats.empty:
        print("\nAucune marge testée ne produit le scénario recherché sur validation.")
        print("Le tableau est enregistré. Aucune nouvelle configuration B écrite.")
        return

    choix = candidats.iloc[0]
    scenario = {
        "candidat": "B",
        "modele_source": NOM_MODELE,
        "version_source": VERSION_A,
        "run_source": RUN_A,
        "marge_sex_1": marge_a,
        "marge_sex_2": float(choix["marge_g2"]),
        "selection_sur": "validation",
        "n_validation": len(valid),
        "limite_equite": seuil_equite,
        "ecart_rappel_validation": float(choix["ecart_rappel"]),
    }
    chemin = ROOT / "config/scenario_B.json"
    chemin.write_text(
        json.dumps(scenario, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nMarge retenue pour SEX=2 : {choix['marge_g2']:.2f}")
    print(f"Écart sur validation     : {100 * choix['ecart_rappel']:.2f} points")
    print(f"Configuration enregistrée : {chemin}")


if __name__ == "__main__":
    main()
