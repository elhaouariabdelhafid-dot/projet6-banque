import numpy as np


def predire_b(scores, sexes, scenario):
    """Appliquer aux scores de A les deux marges figées du scénario B."""
    scores = np.asarray(scores, dtype=float)
    sexes = np.asarray(sexes)

    if scores.ndim != 1 or sexes.shape != scores.shape:
        raise ValueError("Il faut un score et un groupe par client.")
    if not np.isfinite(scores).all():
        raise ValueError("Un score est manquant ou invalide.")
    if not np.isin(sexes, [1, 2]).all():
        raise ValueError("Chaque groupe SEX doit valoir 1 ou 2.")

    marges = np.where(sexes == 1, scenario["marge_sex_1"], scenario["marge_sex_2"])
    return (scores >= marges).astype(int)
