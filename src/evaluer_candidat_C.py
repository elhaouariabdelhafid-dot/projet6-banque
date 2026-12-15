import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import confusion_matrix, f1_score

from benchmark_60_configurations import charger_donnees, diviser
from evaluer_candidat_A import calculer_psi
from governance import (
    controle_drift, controle_equite, controle_performance,
    erreurs_documentation,
)


ROOT = Path(__file__).resolve().parents[1]
NOM = "banque-defaut-svm"
RUN_A = "85185de71ac34da0afb1b6f4d9f422ab"
FEATURES = [f"X{i}" for i in range(1, 24) if i != 2]


def lire(path):
    return json.loads(path.read_text(encoding="utf-8"))


def enregistrer(path, objet):
    path.write_text(
        json.dumps(objet, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def simuler_drift(train, production, graine=42):
    """Construire 3 000 profils, dont 2 100 au-dessus du Q3 du train."""
    q3 = float(train["X1"].quantile(0.75))
    hauts = production.loc[production["X1"] > q3]
    autres = production.loc[production["X1"] <= q3]
    if hauts.empty or autres.empty:
        raise ValueError("Les deux segments de LIMIT_BAL doivent être présents.")

    lot = pd.concat([
        hauts.sample(n=2100, replace=True, random_state=graine),
        autres.sample(n=900, replace=True, random_state=graine),
    ])
    lot = lot.sample(frac=1, random_state=graine).reset_index(drop=True)
    return lot, q3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-db", type=Path, required=True)
    args = parser.parse_args()
    base = args.demo_db.expanduser().resolve()

    # Empêcher une création accidentelle ou une écriture dans le registre historique.
    if not base.is_file() or base == (ROOT / "mlflow.db").resolve():
        raise SystemExit("Indique le fichier demo.db existant de la démo B.")

    uri = f"sqlite:///{base}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experience = client.get_experiment_by_name("Gouvernance - refus controle")
    if experience is None:
        raise SystemExit("La démonstration de B est absente de cette base.")

    champion = client.get_model_version_by_alias(NOM, "champion")
    version_a = str(champion.version)
    run_reference = client.get_run(champion.run_id)
    if run_reference.data.tags.get("run_source") != RUN_A:
        raise SystemExit("Le champion de ce registre ne correspond pas au candidat A.")

    politique = lire(ROOT / "config/policy_A.json")
    reference = lire(ROOT / "reports/candidat_A" / RUN_A / "rapport_A.json")
    modele = mlflow.sklearn.load_model(f"models:/{NOM}/{version_a}")

    # Même découpage, même test et même modèle que A.
    df = charger_donnees()
    train, reste = diviser(df, 0.40)
    reste, production = diviser(reste, 0.25)
    _, test = diviser(reste, 0.50)
    assert len(test) == 4500 and len(production) == 3000

    pred = np.asarray(modele.predict(test[FEATURES]))
    y = test["Y"].to_numpy()
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    f1 = float(f1_score(y, pred))
    matrice_a = reference["metriques_test"]
    assert [tn, fp, fn, tp] == [matrice_a[k] for k in ("tn", "fp", "fn", "tp")]
    assert np.isclose(f1, matrice_a["test_f1"], rtol=0, atol=1e-12)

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

    lot_c, q3 = simuler_drift(train, production)
    psi_stable, psi_c = {}, {}
    for col, nom in politique["psi_variables"].items():
        psi_stable[nom] = calculer_psi(train[col], production[col])
        psi_c[nom] = calculer_psi(train[col], lot_c[col])

    print("\nPSI par variable")
    print(pd.DataFrame({"A_stable": psi_stable, "C_drift": psi_c}).round(5))
    depassements = [
        nom for nom, valeur in psi_c.items()
        if valeur is not None and valeur > politique["max_psi"]
    ]

    with mlflow.start_run(experiment_id=experience.experiment_id,
                          run_name="C_drift_LIMIT_BAL") as run:
        # C utilise exactement l'artefact de A. Seul le lot de production change.
        c = client.create_model_version(NOM, source=champion.source, run_id=run.info.run_id)
        version_c = str(c.version)
        identite = f"{NOM} v{version_c}"
        carte = {
            "version": identite,
            "usage": "Démonstration du refus d'une promotion en présence de drift.",
            "donnees": "Test historique de 4500 clients ; production simulée de 3000 profils.",
            "performance": {"test_f1": f1, "tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "equite": groupes,
            "limites": "Drift construit par suréchantillonnage du plafond de crédit élevé.",
            "surveillance": "Comparer chaque PSI au seuil, puis vérifier le champion.",
        }
        erreurs = erreurs_documentation(carte, politique, identite)
        controles = {
            "performance": controle_performance(f1, politique),
            "equite": controle_equite(groupes, politique),
            "drift": controle_drift(psi_c, politique),
            "documentation": not erreurs,
        }
        motifs = [nom for nom, ok in controles.items() if not ok]
        decision = "REFUSE" if motifs else "ACCEPTE"
        rapport = {
            "candidat": "C", "run_id": run.info.run_id,
            "version_mlflow": version_c, "version_source_demo": version_a,
            "run_source_historique": RUN_A, "decision": decision,
            "controles": controles, "motifs": motifs,
            "test_f1": f1, "f1_reference_A": matrice_a["test_f1"],
            "matrice_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "groupes": groupes, "psi_stable": psi_stable, "psi_C": psi_c,
            "variables_en_depassement": depassements,
            "seuil_psi": politique["max_psi"], "q3_LIMIT_BAL": q3,
            "n_production": len(lot_c), "n_haut": int((lot_c.X1 > q3).sum()),
            "graine": 42, "champion_avant": version_a,
        }

        mlflow.log_params({
            "source_A": version_a, "graine": 42, "q3_LIMIT_BAL": q3,
            "n_haut": 2100, "n_autres": 900, "n_test": len(test),
            "max_psi_autorise": politique["max_psi"],
            "commit_git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        })
        mlflow.log_metrics({
            "test_f1": f1,
            **{f"psi_stable_{k}": v for k, v in psi_stable.items() if v is not None},
            **{f"psi_C_{k}": v for k, v in psi_c.items() if v is not None},
            **{f"controle_{k}": int(v) for k, v in controles.items()},
        })
        mlflow.log_dict(carte, "evaluation/model_card.json")
        mlflow.log_dict(politique, "configuration/policy.json")
        mlflow.log_artifact(str(Path(__file__)), artifact_path="code")
        mlflow.log_dict(rapport, "evaluation/decision_avant_alias.json")
        mlflow.set_tag("decision", decision)
        client.set_model_version_tag(NOM, version_c, "decision", decision)

        if not motifs:
            client.set_registered_model_alias(NOM, "champion", version_c)
        apres = str(client.get_model_version_by_alias(NOM, "champion").version)
        rapport["champion_apres"] = apres

        dossier = ROOT / "reports/candidat_C" / run.info.run_id
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / "rapport_C.json"
        enregistrer(chemin, rapport)
        mlflow.log_artifact(str(chemin), artifact_path="evaluation")

        print(f"\nCANDIDAT C — version {version_c} — {decision}")
        print(f"F1 de A : {matrice_a['test_f1']:.4f} | F1 de C : {f1:.4f}")
        print(f"Variables au-dessus du seuil : {depassements}")
        print(f"Motifs : {motifs}")
        print(f"Champion démo : v{version_a} -> v{apres}")
        print(f"Rapport : {chemin}")

        # Les preuves restent disponibles si le résultat diffère des attentes.
        assert motifs == ["drift"], f"Refus attendu pour drift uniquement, obtenu : {motifs}"
        assert apres == version_a, "L'alias champion a changé après un refus."


if __name__ == "__main__":
    main()
