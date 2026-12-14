from math import isfinite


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
