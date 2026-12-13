import json
from pathlib import Path

import numpy as np
import pytest

from evaluer_candidat_A import calculer_psi


ROOT = Path(__file__).resolve().parents[1]


def test_psi_nul_si_distribution_identique():
    reference = np.array([0, 0, 1, 1, 2, 2])
    production = np.array([2, 1, 0, 2, 1, 0])

    assert calculer_psi(reference, production) == pytest.approx(0.0)


def test_psi_depasse_le_seuil_si_la_distribution_change():
    politique = json.loads(
        (ROOT / "config/policy_A.json").read_text(encoding="utf-8")
    )
    reference = np.repeat([0, 1], [50, 50])
    production = np.repeat([0, 1], [5, 95])

    psi = calculer_psi(reference, production)

    assert psi is not None
    assert psi > politique["max_psi"]


@pytest.mark.parametrize(
    "production",
    [[], [0.0, np.nan]],
    ids=["lot-vide", "valeur-manquante"],
)
def test_psi_indisponible_si_lot_inexploitable(production):
    assert calculer_psi([0.0, 1.0], production) is None
