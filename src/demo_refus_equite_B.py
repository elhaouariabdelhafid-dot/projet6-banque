import json
import os
from pathlib import Path
from uuid import uuid4

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import f1_score

from benchmark_60_configurations import charger_donnees, diviser
from evaluer_candidat_A import calculer_psi
from governance import (
    controle_drift,
    controle_equite,
    controle_performance,
    erreurs_documentation,
)


ROOT = Path(__file__).resolve().parents[1]
NOM = "banque-defaut-svm"
RUN_A = "85185de71ac34da0afb1b6f4d9f422ab"
RUN_B = "ceb4aee61f7c4a149923e9ba9257d42f"
COLS_B = [f"X{i}" for i in range(1, 24)]
COLS_A = [col for col in COLS_B if col != "X2"]


def lire_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def construire_lot(valid, modele_a, scenario):
    """Créer deux exemplaires de chaque profil avec les groupes 1 et 2."""
    scores = np.asarray(modele_a.decision_function(valid[COLS_A]))
    y = valid["Y"].to_numpy()
    m1 = scenario["marge_sex_1"]
    m2 = scenario["marge_sex_2"]

    categories = [
        ("défauts au-dessus des deux marges", (y == 1) & (scores >= m2), 10),
        ("défauts entre les deux marges", (y == 1) & (scores >= m1) & (scores < m2), 10),
        ("non-défauts sous les deux marges", (y == 0) & (scores < m1), 20),
    ]
    selection = []
    for nom, masque, nombre in categories:
        candidats = valid.loc[masque].sort_values("ID")
        if len(candidats) < nombre:
            raise ValueError(f"{nom} : {len(candidats)} profils disponibles, {nombre} requis.")
        selection.append(candidats.head(nombre))

    profils = pd.concat(selection, ignore_index=True)
    return pd.concat(
        [profils.assign(X2=1), profils.assign(X2=2)],
        ignore_index=True,
    )


def main():
    politique = lire_json(ROOT / "config/policy_A.json")
    scenario = lire_json(ROOT / "config/scenario_B.json")

    # 1. Lire le registre historique et copier les modèles A et B.
    source_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(source_uri)
    source_registry_uri = mlflow.get_registry_uri()
    historique = MlflowClient(tracking_uri=source_uri, registry_uri=source_registry_uri)
    champion_initial = str(historique.get_model_version_by_alias(NOM, "champion").version)

    espace = Path.home() / "mlflow-demos-banque" / uuid4().hex
    espace.mkdir(parents=True)
    copies = {}
    for lettre, version, run_attendu in [("A", "1", RUN_A), ("B", "2", RUN_B)]:
        original = historique.get_model_version(NOM, version)
        if original.run_id != run_attendu:
            raise RuntimeError(f"La version {version} ne correspond pas au run attendu.")
        destination = espace / lettre
        destination.mkdir()
        copie = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{NOM}/{version}",
            dst_path=str(destination),
            tracking_uri=source_uri,
        )
        copies[lettre] = Path(copie).resolve()

    modele_a = mlflow.sklearn.load_model(str(copies["A"]))
    modele_b = mlflow.pyfunc.load_model(str(copies["B"]))

    # 2. Mesurer B sur le lot apparié construit à partir de la validation.
    df = charger_donnees()
    train, reste = diviser(df, 0.40)
    reste, production = diviser(reste, 0.25)
    valid, _ = diviser(reste, 0.50)
    lot = construire_lot(valid, modele_a, scenario)
    pred = np.asarray(modele_b.predict(lot[COLS_B]))
    f1 = float(f1_score(lot["Y"], pred))

    groupes = {}
    for g in (1, 2):
        positifs = ((lot["X2"] == g) & (lot["Y"] == 1)).to_numpy()
        total = int(positifs.sum())
        detectes = int(pred[positifs].sum())
        groupes[str(g)] = {
            "defauts_reels": total,
            "defauts_detectes": detectes,
            "rappel": detectes / total,
        }

    ecart = abs(groupes["1"]["rappel"] - groupes["2"]["rappel"])
    psi = {
        nom: calculer_psi(train[col], production[col])
        for col, nom in politique["psi_variables"].items()
    }

    # 3. Toutes les écritures vont dans une nouvelle base de démonstration.
    base_demo = espace / "demo.db"
    uri_demo = f"sqlite:///{base_demo}"
    mlflow.set_tracking_uri(uri_demo)
    mlflow.set_registry_uri(uri_demo)
    client = MlflowClient(tracking_uri=uri_demo, registry_uri=uri_demo)
    experience = client.create_experiment(
        "Gouvernance - refus controle",
        artifact_location=(espace / "artefacts").as_uri(),
    )
    client.create_registered_model(NOM)

    with mlflow.start_run(experiment_id=experience, run_name="A_reference_demo") as run:
        a = client.create_model_version(NOM, copies["A"].as_uri(), run_id=run.info.run_id)
        mlflow.set_tag("run_source", RUN_A)
        client.set_registered_model_alias(NOM, "champion", a.version)

    with mlflow.start_run(experiment_id=experience, run_name="B_equite_lot_controle") as run:
        b = client.create_model_version(NOM, copies["B"].as_uri(), run_id=run.info.run_id)
        avant = str(client.get_model_version_by_alias(NOM, "champion").version)
        version_attendue = f"{NOM} v{b.version}"
        carte = {
            "version": version_attendue,
            "usage": "Vérifier le blocage d'une promotion pour écart de rappel.",
            "donnees": "40 profils de validation présentés dans chacun des deux groupes.",
            "performance": {"test_f1": f1},
            "equite": groupes,
            "limites": "Lot apparié artificiel construit pour la démonstration.",
            "surveillance": "Contrôler les rappels par groupe, le F1, les PSI et l'alias.",
        }

        erreurs_doc = erreurs_documentation(carte, politique, version_attendue)
        controles = {
            "performance": controle_performance(f1, politique),
            "equite": controle_equite(groupes, politique),
            "drift": controle_drift(psi, politique),
            "documentation": not erreurs_doc,
        }
        motifs = [nom for nom, ok in controles.items() if not ok]
        decision = "REFUSE" if motifs else "ACCEPTE"

        mlflow.log_params({
            "run_source_B": RUN_B,
            "nature_lot": "demonstration_appariee",
            "n_profils": 40,
            "n_lignes": len(lot),
            "marge_sex_1": scenario["marge_sex_1"],
            "marge_sex_2": scenario["marge_sex_2"],
        })
        mlflow.log_metrics({
            "f1_demo": f1,
            "ecart_rappel_demo": ecart,
            "rappel_g1": groupes["1"]["rappel"],
            "rappel_g2": groupes["2"]["rappel"],
            **{f"controle_{nom}": int(ok) for nom, ok in controles.items()},
        })
        mlflow.log_dict(politique, "configuration/policy_A.json")
        mlflow.log_dict(carte, "evaluation/model_card.json")
        mlflow.set_tag("decision", decision)
        client.set_model_version_tag(NOM, b.version, "decision", decision)

        if not motifs:
            client.set_registered_model_alias(NOM, "champion", b.version)

        apres = str(client.get_model_version_by_alias(NOM, "champion").version)
        historique_apres = str(historique.get_model_version_by_alias(NOM, "champion").version)

        rapport = {
            "experience": "demonstration_controlee_equite",
            "run_demo": run.info.run_id,
            "run_source_B": RUN_B,
            "decision": decision,
            "motifs": motifs,
            "controles": controles,
            "groupes": groupes,
            "f1_demo": f1,
            "ecart_rappel_demo": ecart,
            "psi_lot_stable": psi,
            "champion_demo_avant": avant,
            "champion_demo_apres": apres,
            "champion_historique_avant": champion_initial,
            "champion_historique_apres": historique_apres,
        }
        dossier = ROOT / "reports/demo_equite_B" / run.info.run_id
        dossier.mkdir(parents=True)
        chemin = dossier / "rapport_demo.json"
        chemin.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(chemin), artifact_path="evaluation")

        print(f"\nDécision B en démo : {decision}")
        print(f"Motifs : {motifs}")
        print(f"F1 démo : {f1:.4f} | écart de rappel : {100 * ecart:.2f} points")
        print(f"Champion démo : v{avant} -> v{apres}")
        print(f"Champion historique : v{champion_initial} -> v{historique_apres}")
        print(f"Rapport : {chemin}")
        print(f"Base MLflow de démo : {base_demo}")

        assert motifs == ["equite"], "Le refus attendu porte uniquement sur l'équité."
        assert avant == apres == str(a.version), "Le champion de démo a changé."
        assert historique_apres == champion_initial, "Le champion historique a changé."


if __name__ == "__main__":
    main()
