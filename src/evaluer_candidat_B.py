import json
import os
import subprocess
from pathlib import Path

import imblearn
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow import MlflowClient
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

from benchmark_60_configurations import charger_donnees, diviser
from candidat_b import predire_b
from evaluer_candidat_A import calculer_psi
from governance import (
    controle_drift, controle_equite, controle_performance,
    erreurs_documentation,
)


ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / "config/policy_A.json"
SCENARIO_FILE = ROOT / "config/scenario_B.json"
ENTREES_B = [f"X{i}" for i in range(1, 24)]
ENTREES_A = [col for col in ENTREES_B if col != "X2"]


def lire_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sauver_json(path, contenu):
    path.write_text(
        json.dumps(contenu, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


class ModeleB(mlflow.pyfunc.PythonModel):
    """Le SVM de A produit les scores ; B applique la marge du groupe."""

    def __init__(self, modele_a, scenario):
        self.modele_a = modele_a
        self.scenario = scenario

    def predict(self, context, model_input):
        scores = self.modele_a.decision_function(model_input[ENTREES_A])
        return predire_b(scores, model_input["X2"], self.scenario)


def main():
    politique = lire_json(POLICY_FILE)
    scenario = lire_json(SCENARIO_FILE)
    nom = scenario["modele_source"]
    version_a = str(scenario["version_source"])

    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("Banque - gouvernance")
    client = MlflowClient()

    source = client.get_model_version(nom, version_a)
    if source.run_id != scenario["run_source"]:
        raise RuntimeError("Le modèle source ne correspond pas au run A du scénario.")

    champion_avant = str(client.get_model_version_by_alias(nom, "champion").version)
    if champion_avant != version_a:
        raise RuntimeError(
            f"Le champion actuel est v{champion_avant}, le scénario attend A v{version_a}."
        )

    modele_a = mlflow.sklearn.load_model(f"models:/{nom}/{version_a}")
    modele_b = ModeleB(modele_a, scenario)

    # Reproduire les lots du candidat A.
    df = charger_donnees()
    train, reste = diviser(df, 0.40)
    reste, production = diviser(reste, 0.25)
    validation, test = diviser(reste, 0.50)
    assert [len(x) for x in (train, validation, test, production)] == [
        18000, 4500, 4500, 3000
    ]

    x_test = test[ENTREES_B]
    y = test["Y"].to_numpy()
    scores = modele_a.decision_function(test[ENTREES_A])

    # Vérifier la référence A avant d'interpréter les différences de B.
    rapport_a = lire_json(
        ROOT / "reports/candidat_A" / source.run_id / "rapport_A.json"
    )
    pred_a = modele_a.predict(test[ENTREES_A])
    matrice_a = confusion_matrix(y, pred_a, labels=[0, 1]).ravel().tolist()
    attendu_a = [rapport_a["metriques_test"][k] for k in ("tn", "fp", "fn", "tp")]
    if matrice_a != attendu_a:
        raise RuntimeError("La matrice de A diffère de son rapport de référence.")

    # Appliquer les marges figées sans faire de recherche sur le test.
    pred = predire_b(scores, test["X2"], scenario)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metriques = {
        "test_f1": float(f1_score(y, pred, zero_division=0)),
        "test_precision": float(precision_score(y, pred, zero_division=0)),
        "test_rappel": float(recall_score(y, pred, zero_division=0)),
        "test_accuracy": float(accuracy_score(y, pred)),
        "test_roc_auc": float(roc_auc_score(y, scores)),
        "test_average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    groupes = {}
    for g in (1, 2):
        positifs = (test["X2"].to_numpy() == g) & (y == 1)
        total = int(positifs.sum())
        detectes = int(pred[positifs].sum())
        groupes[str(g)] = {
            "defauts_reels": total,
            "defauts_detectes": detectes,
            "rappel": detectes / total if total else None,
        }

    r1, r2 = groupes["1"]["rappel"], groupes["2"]["rappel"]
    ecart = abs(r1 - r2) if r1 is not None and r2 is not None else None

    # B conserve le lot de production stable de A.
    psi = {
        etiquette: calculer_psi(train[col], production[col])
        for col, etiquette in politique["psi_variables"].items()
    }
    psi_valides = bool(psi) and all(
        valeur is not None and np.isfinite(valeur) for valeur in psi.values()
    )
    pire = max(psi, key=psi.get) if psi_valides else None
    psi_max = psi[pire] if pire is not None else None

    with mlflow.start_run(run_name="B_simulation_equite") as run:
        run_id = run.info.run_id
        dossier = ROOT / "reports/candidat_B" / run_id
        dossier.mkdir(parents=True, exist_ok=True)

        mlflow.log_params({
            "candidat": "B",
            "version_source": version_a,
            "run_source": source.run_id,
            "marge_sex_1": scenario["marge_sex_1"],
            "marge_sex_2": scenario["marge_sex_2"],
            "min_f1": politique["min_f1"],
            "max_recall_gap": politique["max_recall_gap"],
            "max_psi": politique["max_psi"],
            "n_test": len(test),
            "n_production": len(production),
            "commit_git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        })
        for path in (POLICY_FILE, SCENARIO_FILE):
            mlflow.log_artifact(str(path), artifact_path="configuration")
        for fichier in (
            "evaluer_candidat_B.py", "candidat_b.py", "governance.py",
            "benchmark_60_configurations.py", "evaluer_candidat_A.py",
        ):
            mlflow.log_artifact(str(ROOT / "src" / fichier), artifact_path="code")

        info = mlflow.pyfunc.log_model(
            name="regle_candidat_B",
            python_model=modele_b,
            code_paths=[
                str(ROOT / "src/candidat_b.py"),
                str(ROOT / "src/benchmark_60_configurations.py"),
            ],
            input_example=train[ENTREES_B].head(2),
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"imbalanced-learn=={imblearn.__version__}",
                f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}",
            ],
        )

        # Vérifier la version sauvegardée avant toute décision de promotion.
        recharge = mlflow.pyfunc.load_model(info.model_uri)
        np.testing.assert_array_equal(recharge.predict(x_test), pred)
        version_b = str(mlflow.register_model(info.model_uri, nom).version)

        carte = {
            "version": f"{nom} v{version_b}",
            "usage": "Simulation pédagogique d'un défaut d'équité.",
            "donnees": "UCI 350, mêmes 4 500 clients de test et lot stable que A.",
            "performance": metriques,
            "equite": groupes,
            "limites": "La règle de simulation applique des marges différentes selon SEX.",
            "surveillance": "Contrôler le F1, les rappels par groupe et les PSI.",
        }
        sauver_json(dossier / "model_card.json", carte)
        erreurs_doc = erreurs_documentation(
            lire_json(dossier / "model_card.json"), politique, f"{nom} v{version_b}"
        )
        controles = {
            "performance": controle_performance(metriques["test_f1"], politique),
            "equite": controle_equite(groupes, politique),
            "drift": controle_drift(psi, politique),
            "documentation": not erreurs_doc,
        }
        echecs = [cle for cle, ok in controles.items() if not ok]
        decision = "REFUSE" if echecs else "ACCEPTE"

        mesures = dict(metriques)
        for cle, valeur in {
            "rappel_groupe_1": r1, "rappel_groupe_2": r2,
            "ecart_rappel": ecart, "psi_max": psi_max,
            **{f"psi_{k}": v for k, v in psi.items()},
        }.items():
            if valeur is not None and np.isfinite(valeur):
                mesures[cle] = float(valeur)
        mesures.update({f"controle_{k}": int(v) for k, v in controles.items()})

        rapport = {
            "candidat": "B", "version_mlflow": version_b, "run_id": run_id,
            "scenario": scenario, "politique": politique,
            "metriques_test": metriques, "groupes": groupes, "ecart_rappel": ecart,
            "psi_par_variable": psi, "psi_max": psi_max, "variable_psi_max": pire,
            "erreurs_documentation": erreurs_doc, "controles": controles,
            "decision": decision, "controles_en_echec": echecs,
            "champion_avant": champion_avant,
        }
        chemin = dossier / "rapport_B.json"
        sauver_json(chemin, rapport)
        pd.DataFrame([mesures]).to_csv(dossier / "metriques_B.csv", index=False)
        mlflow.log_metrics(mesures)
        mlflow.log_artifacts(str(dossier), artifact_path="evaluation")
        mlflow.set_tag("decision", decision)
        client.set_model_version_tag(nom, version_b, "decision", decision)

        # Même politique que pour A : attribuer l'alias si tout passe.
        if not echecs:
            client.set_registered_model_alias(nom, "champion", version_b)
        champion_apres = str(client.get_model_version_by_alias(nom, "champion").version)
        rapport["champion_apres"] = champion_apres
        sauver_json(chemin, rapport)
        mlflow.log_artifact(str(chemin), artifact_path="evaluation")
        attendu = champion_avant if echecs else version_b
        if champion_apres != attendu:
            raise RuntimeError(f"Alias inattendu : v{champion_apres}, attendu v{attendu}.")

        print(f"\nCANDIDAT B — version {version_b} — {decision}")
        for cle, ok in controles.items():
            print(f"  {cle:15} {'OK' if ok else 'ÉCHEC'}")
        for g, details in groupes.items():
            print(f"SEX={g} : {details['defauts_detectes']}/{details['defauts_reels']}"
                  f" défauts détectés ; rappel={details['rappel']}")
        print(f"F1 test : {metriques['test_f1']:.4f}")
        if ecart is not None:
            print(f"Écart de rappel : {100 * ecart:.3f} points (limite : 10)")
        print(f"PSI maximal : {psi_max} ({pire})")
        print(f"Motifs de refus : {echecs}")
        print(f"Champion avant : v{champion_avant} | après : v{champion_apres}")
        print(f"Rapport : {chemin}")
        print(f"Run MLflow : {run_id}")


if __name__ == "__main__":
    main()
