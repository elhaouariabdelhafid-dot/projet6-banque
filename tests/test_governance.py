import json
from pathlib import Path

import pytest

from governance import controle_drift, controle_equite, controle_performance,erreurs_documentation


ROOT = Path(__file__).resolve().parents[1]
POLITIQUE = json.loads(
    (ROOT / "config/policy_A.json").read_text(encoding="utf-8")
)


def psi_stables():
    return {nom: 0.01 for nom in POLITIQUE["psi_variables"].values()}


def test_drift_accepte_la_limite_exacte():
    psi = psi_stables()
    psi["BILL_AMT1"] = POLITIQUE["max_psi"]  # 0,20
    assert controle_drift(psi, POLITIQUE) is True


def test_drift_refuse_si_une_seule_variable_depasse():
    psi = psi_stables()
    psi["BILL_AMT1"] = POLITIQUE["max_psi"] + 0.01  # 0,21
    assert controle_drift(psi, POLITIQUE) is False


@pytest.mark.parametrize("valeur", [None, float("nan")], ids=["none", "nan"])
def test_drift_refuse_un_psi_incalculable(valeur):
    psi = psi_stables()
    psi["LIMIT_BAL"] = valeur
    assert controle_drift(psi, POLITIQUE) is False


def test_drift_refuse_une_variable_absente():
    psi = psi_stables()
    del psi["PAY_0"]
    assert controle_drift(psi, POLITIQUE) is False
@pytest.mark.parametrize(
    "f1, attendu",
    [(0.520, True), (0.519, False)],
    ids=["seuil-exact-accepte", "sous-le-seuil-refuse"],
)
def test_controle_performance(f1, attendu):
    assert controle_performance(f1, POLITIQUE) is attendu

@pytest.mark.parametrize(
    "detectes_1, total_1, detectes_2, total_2, attendu",
    [
        (55, 100, 45, 100, True),
        (61, 100, 50, 100, False),
        (50, 100, 61, 100, False),
        (0,    0, 50, 100, False),
        (50, 100,  0,   0, False),
        (30,  50, 60, 100, True),
    ],
    ids=[
        "dix-points-acceptes",
        "onze-points-refuses",
        "onze-points-refuses-groupes-inverses",
        "aucun-defaut-reel-groupe-1",
        "aucun-defaut-reel-groupe-2",
        "meme-rappel-effectifs-differents",
    ],
)
def test_controle_equite(detectes_1, total_1, detectes_2, total_2, attendu):
    groupes = {
        "1": {"defauts_reels": total_1, "defauts_detectes": detectes_1},
        "2": {"defauts_reels": total_2, "defauts_detectes": detectes_2},
    }
    assert controle_equite(groupes, POLITIQUE) is attendu

@pytest.fixture
def fiche_complete():
    return {
        "version": "banque-defaut-svm v1",
        "usage": "Détecter le défaut de paiement à un mois.",
        "donnees": "Jeu bancaire UCI 350.",
        "performance": {"test_f1": 0.5267},
        "equite": {"1": {"rappel": 0.55}, "2": {"rappel": 0.53}},
        "limites": "Données historiques de Taïwan.",
        "surveillance": "Suivre le PSI et le rappel par groupe.",
    }


def test_documentation_accepte_fiche_complete(fiche_complete):
    erreurs = erreurs_documentation(fiche_complete, POLITIQUE, "banque-defaut-svm v1")
    assert erreurs == []


@pytest.mark.parametrize("valeur", [None, "   "], ids=["absente", "blanche"])
def test_documentation_refuse_limites_vides(fiche_complete, valeur):
    if valeur is None:
        del fiche_complete["limites"]
    else:
        fiche_complete["limites"] = valeur

    erreurs = erreurs_documentation(fiche_complete, POLITIQUE, "banque-defaut-svm v1")
    assert any("limites" in erreur for erreur in erreurs)


def test_documentation_refuse_mauvaise_version(fiche_complete):
    erreurs = erreurs_documentation(fiche_complete, POLITIQUE, "banque-defaut-svm v2")
    assert any("version" in erreur for erreur in erreurs)


def test_documentation_refuse_f1_manquant(fiche_complete):
    del fiche_complete["performance"]["test_f1"]
    erreurs = erreurs_documentation(fiche_complete, POLITIQUE, "banque-defaut-svm v1")
    assert any("F1 de test" in erreur for erreur in erreurs)


def test_documentation_refuse_rappel_manquant(fiche_complete):
    del fiche_complete["equite"]["2"]["rappel"]
    erreurs = erreurs_documentation(fiche_complete, POLITIQUE, "banque-defaut-svm v1")
    assert any("Rappel du groupe 2" in erreur for erreur in erreurs)
