import pandas as pd

from evaluer_candidat_C import simuler_drift


def test_lot_c_reproductible_et_profils_entiers():
    train = pd.DataFrame({"X1": range(100)})
    production = pd.DataFrame({
        "ID": [1, 2, 3, 4],
        "X1": [10, 20, 90, 95],
        "autre_variable": [100, 200, 300, 400],
    })
    original = production.copy()
    lot, q3 = simuler_drift(train, production)
    repetition, _ = simuler_drift(train, production)

    assert q3 == train["X1"].quantile(0.75)
    assert len(lot) == 3000
    assert (lot["X1"] > q3).sum() == 2100
    assert (lot["X1"] <= q3).sum() == 900
    assert set(lot.itertuples(index=False, name=None)) <= set(
        production.itertuples(index=False, name=None)
    )
    pd.testing.assert_frame_equal(lot, repetition)
    pd.testing.assert_frame_equal(production, original)
