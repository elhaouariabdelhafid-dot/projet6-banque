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
def erreurs_documentation(fiche, politique, version_attendue):
    """Lister les informations manquantes ou invalides de la model card."""
    erreurs = []

    for champ in politique["required_model_card_fields"]:
        valeur = fiche.get(champ)
        if champ in ("performance", "equite"):
            rempli = isinstance(valeur, dict) and bool(valeur)
        else:
            rempli = isinstance(valeur, str) and bool(valeur.strip())

        if not rempli:
            erreurs.append(f"Rubrique absente ou vide : {champ}")

    if fiche.get("version") != version_attendue:
        erreurs.append("La version de la fiche ne correspond pas au candidat")

    performance = fiche.get("performance")
    equite = fiche.get("equite")
    scores = {}

    scores["F1 de test"] = (
        performance.get("test_f1") if isinstance(performance, dict) else None
    )
    for groupe in ("1", "2"):
        details = equite.get(groupe) if isinstance(equite, dict) else None
        scores[f"Rappel du groupe {groupe}"] = (
            details.get("rappel") if isinstance(details, dict) else None
        )

    for nom, score in scores.items():
        if type(score) not in (int, float) or not 0 <= score <= 1:
            erreurs.append(f"{nom} absent ou invalide")

    return erreurs
