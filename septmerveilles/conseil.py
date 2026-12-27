"""Conseiller : une situation décrite en JSON -> chance de gagner de chaque coup."""
import numpy as np

from . import moteur as m
from .donnees import (
    AGE_DE, JUMELLE, M_PROD, MIN_JOUEURS, NC, NOMS, NOMS_MERVEILLES, carte, merveille,
)
from .partie import IA, NB_BIAIS, NIVEAUX, STYLES, simuler_coups
from .reseau import MAX_ACTIFS, apres_coup, evaluer

LIMITES = {"pieces": (0, 200), "etages": (0, 4), "points_guerre": (0, 18), "defaites": (0, 6)}
PLACES = {3: ("moi", "voisin_gauche", "voisin_droite"),
          4: ("moi", "voisin_gauche", "en_face", "voisin_droite")}


def lire_situation(d):
    """Construit l'état du jeu vu par « moi » (joueur 0). Lève ValueError si incohérent.

    Le champ en_face est présent à 4 joueurs, absent à 3."""
    N = 4 if "en_face" in d else 3
    places = PLACES[N]
    vues = {"vues_" + ("en_face" if q == "en_face" else "chez_" + q.split("_")[1]): i
            for i, q in enumerate(places) if i}
    inconnues = set(d) - {"age", "tour", "main", "defausse", "sous_ma_merveille", *places, *vues}
    if inconnues:
        raise ValueError(f"Champs inconnus : {sorted(inconnues)}")
    for champ in ("age", "tour", "main", *places):
        if champ not in d:
            raise ValueError(f"Il manque le champ {champ!r}")
    age, tour = d["age"] - 1, d["tour"] - 1
    if age not in range(3) or tour not in range(6):
        raise ValueError("age doit être entre 1 et 3, tour entre 1 et 6")
    if len(d["main"]) != 7 - tour:
        raise ValueError(f"Au tour {tour + 1}, la main doit avoir {7 - tour} cartes, "
                         f"pas {len(d['main'])}")
    loc = np.full(NC, m.PIOCHE, np.int8)
    loc[AGE_DE <= age] = m.SOUS_MERVEILLE  # inconnues tant qu'on ne les cite pas
    loc[MIN_JOUEURS > N] = m.ABSENTE
    J = np.zeros((N, m.NJ), np.int64)
    G = np.array([age, tour])
    K = np.full((N, NC), -1, np.int8)
    prises = set()

    def placer(nom, ou):
        c = carte(nom)
        if c in prises and JUMELLE[c] >= 0 and NOMS[JUMELLE[c]] == NOMS[c]:
            c = JUMELLE[c]  # second exemplaire
        if AGE_DE[c] > age:
            raise ValueError(f"{NOMS[c]} n'existe pas encore à l'âge {age + 1}")
        if c in prises or MIN_JOUEURS[c] > N:
            raise ValueError(f"{NOMS[c]} est citée trop de fois pour {N} joueurs")
        prises.add(c)
        if ou is not None:
            loc[c] = ou
        return c

    for p, qui in enumerate(places):
        j = d[qui]
        inconnus = set(j) - {"merveille", "cartes", "style", "niveau"} - set(LIMITES)
        if inconnus:
            raise ValueError(f"Champs inconnus dans {qui} : {sorted(inconnus)}")
        for champ, (bas, haut) in LIMITES.items():
            if not bas <= j.get(champ, bas) <= haut:
                raise ValueError(f"{qui}.{champ} doit être entre {bas} et {haut}")
        w = J[p, m.MERV] = merveille(j["merveille"])
        J[p, m.PIECES] = j.get("pieces", 3)
        e = J[p, m.ETAGES] = j.get("etages", 0)
        J[p, m.VICT] = j.get("points_guerre", 0)
        J[p, m.DEFAITES] = j.get("defaites", 0)
        J[p, m.RES:m.RES + 7] = M_PROD[w]
        if e > m.M_ETAGES[w]:
            raise ValueError(f"{NOMS_MERVEILLES[w]} n'a que {m.M_ETAGES[w]} étages")
        J[p, m.BOUCL] += m.M_BOUCLIERS[w, :e].sum()
        J[p, m.JOKER] += m.M_SCIENCE[w, :e].sum()
        for nom in j.get("cartes", []):
            c = placer(nom, None)
            if m.deja_construite(loc, p, c):
                raise ValueError(f"{qui} ne peut pas avoir deux fois {NOMS[c]}")
            m.poser_carte(loc, J, p, c)
    if len(set(J[:, m.MERV] // 2)) < N:
        raise ValueError(f"Les {N} cités doivent être différentes")
    for nom in d.get("defausse", []):
        K[0, placer(nom, m.DEFAUSSE)] = -2
    enterrees = d.get("sous_ma_merveille", [])
    if len(enterrees) > J[0, m.ETAGES]:
        raise ValueError("sous_ma_merveille : plus de cartes que d'étages bâtis")
    for nom in enterrees:
        K[0, placer(nom, m.SOUS_MERVEILLE)] = -2
    for c in range(NC):
        if m.batie(loc[c]):
            K[:, c] = -2
    for champ, q in (("main", 0), *vues.items()):
        s = m.main_de(q, age, tour, N)
        for nom in d.get(champ, []):
            c = placer(nom, s)
            if AGE_DE[c] != age:
                raise ValueError(f"{NOMS[c]} n'est pas une carte de l'âge {age + 1}")
            K[0, c] = s
    if sum(c >= m.PREMIERE_GUILDE for c in prises) > N + 2:
        raise ValueError(f"Pas plus de {N + 2} guildes en jeu à {N} joueurs")
    return loc, J, G, K


def lire_adversaires(d):
    """(part de hasard, style) de chaque joueur, d'après les champs style et niveau."""
    places = PLACES[4 if "en_face" in d else 3]
    temp, biais = np.zeros(len(places)), np.zeros((len(places), NB_BIAIS))
    for p, qui in enumerate(places):
        style = d[qui].get("style", "equilibre")
        niveau = d[qui].get("niveau", "moyen" if p else "fort")
        if style not in STYLES or niveau not in NIVEAUX:
            raise ValueError(f"{qui} : style parmi {list(STYLES)}, niveau parmi {list(NIVEAUX)}")
        temp[p] = NIVEAUX[niveau]
        if p:
            biais[p] = STYLES[style]
    return temp, biais


def nom_action(a, etages=0):
    c = NOMS[a // 8]
    partage = " (en payant plutôt à droite)" if a & 4 else ""
    return {
        m.CONSTRUIRE: f"construire {c}",
        m.MERVEILLE: f"étage {etages + 1} de la merveille avec {c}",
        m.JETER: f"défausser {c} (+3 pièces)",
        m.GRATUIT: f"construire {c} gratuitement (Olympie)",
    }[a % 4] + partage


def noter(etat, p, net):
    """Avis immédiat du réseau : (coups, paiements, P(victoire)) du meilleur au pire."""
    loc, J, G, K = etat
    act, g, d = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    n = m.actions_legales(loc, J, G, p, act, g, d)
    pr = np.empty(n)
    for i in range(n):
        k = apres_coup(loc, J, G, K, p, act[i], g[i], d[i], idx, val)
        pr[i] = 1 / (1 + np.exp(-evaluer(net, idx, val, k)))
    o = np.argsort(-pr)
    return act[o], np.stack([g[o], d[o]], 1), pr[o]


def conseiller(etat, p, net, essais=1000, candidats=8, graine=1, adversaires=None):
    """Fige la partie et joue la suite `essais` fois pour chacun des meilleurs coups.

    adversaires : (temp[N], biais[N, 9]) de lire_adversaires ; par défaut, des IA de niveau moyen."""
    N = len(etat[1])
    if adversaires is None:
        temp = np.full(N, NIVEAUX["moyen"])
        temp[p] = NIVEAUX["fort"]
        adversaires = temp, np.zeros((N, NB_BIAIS))
    act, paye, pr = noter(etat, p, net)
    coups = act[:candidats]
    gain, marge = simuler_coups(*etat, p, coups, net, essais, graine, np.full(N, IA),
                                *adversaires)
    moy = gain.mean(1)
    # Départage par la victoire d'abord ; l'écart de points ne sert qu'à titre indicatif.
    ordre = np.argsort(-moy, kind="stable")
    premier = ordre[0]
    lignes = []
    for i in ordre:
        ecart = gain[premier] - gain[i]
        lignes.append({
            "coup": nom_action(coups[i], etat[1][p, m.ETAGES]),
            "action": int(coups[i]),
            "victoire": round(float(moy[i]), 3),
            "retard_sur_le_meilleur": round(float(ecart.mean()), 3),
            "incertitude": round(float(1.96 * ecart.std() / np.sqrt(essais)), 3),
            "ecart_de_points_moyen": round(float(marge[i].mean()), 1),
            "paye_gauche": int(paye[i][0]), "paye_droite": int(paye[i][1]),
        })
    return lignes
