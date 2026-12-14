from math import isfinite
from fractions import Fraction

def controle_drift(psi_par_variable, politique):
    """Valider le drift si chaque variable surveillée a un PSI valide et admissible."""
    variables = politique["psi_variables"].values()
    seuil = politique["max_psi"]

    if not variables:
        return False

    for nom in variables:
        psi = psi_par_variable.get(nom)
        if psi is None or not isfinite(psi) or not 0 <= psi <= seuil:
            return False

    return True


def controle_performance(f1, politique):
    """Accepter un F1 valide qui atteint le seuil de la politique."""
    if f1 is None or not isfinite(f1):
        return False
    return politique["min_f1"] <= f1 <= 1.0
def controle_equite(groupes, politique):
    """Comparer les rappels des deux groupes à partir des effectifs observés."""
    rappels = []
    for groupe in ("1", "2"):
        effectifs = groupes.get(groupe, {})
        total = effectifs.get("defauts_reels")
        detectes = effectifs.get("defauts_detectes")

        if total is None or detectes is None or total <= 0:
            return False
        if not 0 <= detectes <= total:
            return False

        rappels.append(Fraction(detectes, total))

    seuil = Fraction(str(politique["max_recall_gap"]))
    return abs(rappels[0] - rappels[1]) <= seuil
