import hashlib
import json
import os
import subprocess
from pathlib import Path

import imblearn
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from mlflow import MlflowClient
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from benchmark_60_configurations import charger_donnees, diviser, variables
from governance import controle_drift, controle_performance

ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / "config/policy_A.json"
BENCHMARK = ROOT / "src/benchmark_60_configurations.py"
MODEL_NAME = "banque-defaut-svm"
FEATURES = [f"X{i}" for i in range(1, 24) if i != 2]


def sauvegarder_json(path, objet):
    path.write_text(
        json.dumps(objet, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def calculer_psi(reference, production):
    """Comparer deux distributions avec des bornes calculées sur le train."""
    ref = np.asarray(reference, dtype=float)
    prod = np.asarray(production, dtype=float)

    if not ref.size or not prod.size:
        return None
    if not np.isfinite(ref).all() or not np.isfinite(prod).all():
        return None

    valeurs = np.unique(ref)
    if len(valeurs) <= 20:
        # Classes adaptées aux variables discrètes comme PAY_0.
        milieux = (valeurs[:-1] + valeurs[1:]) / 2
        coupures = np.r_[valeurs[0], milieux, np.nextafter(valeurs[-1], np.inf)]
    else:
        coupures = np.unique(np.quantile(ref, np.arange(1, 10) / 10))

    bornes = np.r_[-np.inf, coupures, np.inf]
    n_ref = np.histogram(ref, bins=bornes)[0]
    n_prod = np.histogram(prod, bins=bornes)[0]

    # Lissage des classes vides avant le logarithme.
    p = (n_ref + 0.5) / (len(ref) + 0.5 * len(n_ref))
    q = (n_prod + 0.5) / (len(prod) + 0.5 * len(n_prod))
    return float(np.sum((q - p) * np.log(q / p)))


def main():
    politique = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    df = charger_donnees()

    # Reprendre les découpages du guide et du benchmark.
    train, reste = diviser(df, 0.40)
    reste, production = diviser(reste, 0.25)
    validation, test = diviser(reste, 0.50)

    lots = [train, validation, test, production]
    assert [len(lot) for lot in lots] == [18000, 4500, 4500, 3000]
    assert len(set.union(*(set(lot.ID) for lot in lots))) == 30000

    # La version enregistrée applique elle-même le seuil de la politique.
    pipeline = Pipeline([
        ("variables", FunctionTransformer(variables, validate=False)),
        ("minmax", MinMaxScaler()),
        ("pca", PCA(n_components=12, svd_solver="full")),
        ("smote", SMOTE(random_state=24)),
        ("svm", SVC(C=1, kernel="rbf", gamma="scale", cache_size=500)),
    ])
    modele = FixedThresholdClassifier(
        estimator=pipeline,
        threshold=politique["decision_margin"],
        response_method="decision_function",
        pos_label=1,
    )

    print("Entraînement du candidat A sur 18 000 clients…", flush=True)
    with threadpool_limits(limits=2):
        modele.fit(train[FEATURES], train.Y)
        pred = modele.predict(test[FEATURES])
        scores = modele.decision_function(test[FEATURES])

    # Contrôle 1 : performance sur les 4 500 clients du test final.
    tn, fp, fn, tp = confusion_matrix(test.Y, pred, labels=[0, 1]).ravel()
    metriques = {
        "test_f1": float(f1_score(test.Y, pred, zero_division=0)),
        "test_precision": float(precision_score(test.Y, pred, zero_division=0)),
        "test_rappel": float(recall_score(test.Y, pred, zero_division=0)),
        "test_accuracy": float(accuracy_score(test.Y, pred)),
        "test_roc_auc": float(roc_auc_score(test.Y, scores)),
        "test_average_precision": float(average_precision_score(test.Y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    # Contrôle 2 : rappel des défauts dans chaque groupe SEX.
    groupes = {}
    for g in [1, 2]:
        positifs = ((test.X2 == g) & (test.Y == 1)).to_numpy()
        n = int(positifs.sum())
        detectes = int(pred[positifs].sum())
        groupes[str(g)] = {
            "defauts_reels": n,
            "defauts_detectes": detectes,
            "rappel": detectes / n if n else None,
        }

    r1, r2 = [groupes[str(g)]["rappel"] for g in [1, 2]]
    ecart = abs(r1 - r2) if r1 is not None and r2 is not None else None

    # Contrôle 3 : drift sur les 3 000 clients de production simulée.
    psi = {
        nom: calculer_psi(train[col], production[col])
        for col, nom in politique["psi_variables"].items()
    }
    complet = bool(psi) and all(v is not None for v in psi.values())
    pire = max(psi, key=psi.get) if complet else None
    psi_max = psi[pire] if complet else None

    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("Banque - gouvernance")
    client = MlflowClient()

    with mlflow.start_run(run_name="A_SVM_PCA_SMOTE") as run:
        run_id = run.info.run_id
        dossier = ROOT / "reports/candidat_A" / run_id
        dossier.mkdir(parents=True, exist_ok=True)

        commit_politique = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "config/policy_A.json"],
            cwd=ROOT, text=True,
        ).strip()
        mlflow.log_params({
            "candidat": "A", "policy_version": politique["policy_version"],
            "commit_politique": commit_politique,
            "donnees_sha256": hashlib.sha256(
                df.to_csv(index=False).encode("utf-8")
            ).hexdigest(),
            "n_train": len(train), "n_validation": len(validation),
            "n_test": len(test), "n_production": len(production),
            "split_seed": 42, "smote_seed": 24, "pca_composantes": 12,
            "svm_C": 1, "svm_kernel": "rbf", "svm_gamma": "scale",
            "marge_decision": politique["decision_margin"],
            "min_f1": politique["min_f1"],
            "max_recall_gap": politique["max_recall_gap"],
            "max_psi": politique["max_psi"],
        })
        mlflow.log_artifact(str(POLICY_FILE), artifact_path="configuration")
        mlflow.log_artifact(str(Path(__file__)), artifact_path="code")
        mlflow.log_artifact(str(BENCHMARK), artifact_path="code")
        mlflow.log_artifact(str(ROOT / "src/governance.py"), artifact_path="code")
        info = mlflow.sklearn.log_model(
            sk_model=modele,
            name="pipeline_svm",
            code_paths=[str(BENCHMARK)],
            serialization_format="cloudpickle",
            input_example=train[FEATURES].head(2),
            pip_requirements=[
                f"scikit-learn=={sklearn.__version__}",
                f"imbalanced-learn=={imblearn.__version__}",
                f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}",
                f"mlflow=={mlflow.__version__}",
            ],
        )
        version = mlflow.register_model(info.model_uri, MODEL_NAME).version

        # Contrôle 4 : vérifier la fiche de la version réellement enregistrée.
        carte = {
            "version": f"{MODEL_NAME} v{version}",
            "usage": "Projet pédagogique de détection du défaut à un mois.",
            "donnees": "UCI 350 ; 18 000 train, 4 500 validation, "
                       "4 500 test et 3 000 production simulée.",
            "performance": metriques,
            "equite": groupes,
            "limites": "Données historiques de Taïwan. La performance sur "
                       "une autre population reste à évaluer.",
            "surveillance": "Calculer le PSI à chaque nouveau lot, puis le F1 "
                            "et les rappels par groupe dès réception des étiquettes.",
        }
        chemin_carte = dossier / "model_card.json"
        sauvegarder_json(chemin_carte, carte)
        fiche = json.loads(chemin_carte.read_text(encoding="utf-8"))

        champs_vides = [
            cle for cle in politique["required_model_card_fields"]
            if not fiche.get(cle)
            or (isinstance(fiche[cle], str) and not fiche[cle].strip())
        ]
        doc_ok = (
            not champs_vides
            and fiche["version"] == f"{MODEL_NAME} v{version}"
            and fiche["performance"].get("test_f1") is not None
            and all(fiche["equite"][g]["rappel"] is not None for g in ["1", "2"])
        )

        controles = {
            "performance": controle_performance(metriques.get("test_f1"), politique),
            "equite": ecart is not None and ecart <= politique["max_recall_gap"],
            "drift": controle_drift(psi, politique),
            "documentation": doc_ok,
        }
        echecs = [nom for nom, ok in controles.items() if not ok]
        decision = "REFUSE" if echecs else "ACCEPTE"

        rapport = {
            "candidat": "A", "run_id": run_id, "version_mlflow": str(version),
            "politique": politique, "metriques_test": metriques,
            "groupes": groupes, "ecart_rappel": ecart,
            "psi_par_variable": psi, "psi_max": psi_max, "variable_psi_max": pire,
            "champs_model_card_vides": champs_vides,
            "controles": controles, "decision": decision, "controles_en_echec": echecs,
        }
        sauvegarder_json(dossier / "rapport_A.json", rapport)

        mesures = dict(metriques)
        for nom, valeur in {
            "rappel_groupe_1": r1, "rappel_groupe_2": r2,
            "ecart_rappel": ecart, "psi_max": psi_max,
            **{f"psi_{nom}": v for nom, v in psi.items()},
        }.items():
            if valeur is not None:
                mesures[nom] = valeur
        mesures.update({f"controle_{k}": int(v) for k, v in controles.items()})
        pd.DataFrame([mesures]).to_csv(dossier / "metriques_A.csv", index=False)

        mlflow.log_metrics(mesures)
        mlflow.log_artifacts(str(dossier), artifact_path="evaluation")
        mlflow.set_tag("decision", decision)
        client.set_model_version_tag(MODEL_NAME, version, "decision", decision)

        # La décision et ses preuves sont enregistrées avant la promotion.
        if not echecs:
            client.set_registered_model_alias(MODEL_NAME, "champion", version)
            champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
            assert str(champion.version) == str(version)

        print(f"\nCANDIDAT A — version {version} — {decision}")
        for nom, ok in controles.items():
            print(f"  {nom:15} {'OK' if ok else 'ÉCHEC'}")
        print(f"F1 test        : {metriques['test_f1']:.4f}")
        print(f"Écart rappel   : {ecart}")
        print(f"PSI maximal    : {psi_max} ({pire})")
        print(f"Rapport        : {dossier / 'rapport_A.json'}")
        print(f"Run MLflow     : {run_id}")


if __name__ == "__main__":
    main()
