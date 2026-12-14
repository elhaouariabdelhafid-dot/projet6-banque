import json
from pathlib import Path

import pytest

from governance import controle_drift, controle_performance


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
