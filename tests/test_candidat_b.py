import json
from pathlib import Path

import pytest

from candidat_b import predire_b


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = json.loads((ROOT / "config/scenario_B.json").read_text(encoding="utf-8"))


def test_meme_score_decisions_differentes():
    predictions = predire_b([0.25, 0.25], [1, 2], SCENARIO)
    assert predictions.tolist() == [1, 0]


def test_marges_exactes_incluses():
    predictions = predire_b([0.0, 0.50], [1, 2], SCENARIO)
    assert predictions.tolist() == [1, 1]


def test_groupe_inconnu_signale():
    with pytest.raises(ValueError, match="SEX"):
        predire_b([0.25], [3], SCENARIO)
