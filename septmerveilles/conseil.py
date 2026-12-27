"""Conseiller : une situation décrite en JSON -> chance de gagner de chaque coup."""
import numpy as np

from . import moteur as m
from .donnees import AGE_DE, M_PROD, NC, NOMS, NOMS_MERVEILLES, carte, merveille
from .partie import simuler_coups
from .reseau import MAX_ACTIFS, apres_coup, evaluer

LIMITES = {"pieces": (0, 200), "etages": (0, 4), "points_guerre": (0, 18), "defaites": (0, 6)}


def lire_situation(d):
    """Construit l'état du jeu vu par « moi » (joueur 0). Lève ValueError si incohérent."""
    inconnues = set(d) - {"age", "tour", "moi", "voisin_gauche", "voisin_droite", "main",
                          "vues_chez_gauche", "vues_chez_droite", "defausse",
                          "sous_ma_merveille"}
    if inconnues:
        raise ValueError(f"Champs inconnus : {sorted(inconnues)}")
    for champ in ("age", "tour", "moi", "voisin_gauche", "voisin_droite", "main"):
        if champ not in d:
            raise ValueError(f"Il manque le champ {champ!r}")
    age, tour = d["age"] - 1, d["tour"] - 1
    if age not in range(3) or tour not in range(6):
        raise ValueError("age doit être entre 1 et 3, tour entre 1 et 6")
    if len(d["main"]) != 7 - tour:
        raise ValueError(f"Au tour {tour + 1}, la main doit avoir {7 - tour} cartes, "
                         f"pas {len(d['main'])}")
    loc = np.full(NC, m.PIOCHE, np.int8)
    J = np.zeros((3, m.NJ), np.int64)
    G = np.array([age, tour])
    K = np.full((3, NC), -1, np.int8)
    for c in range(NC):  # âges passés et présent : inconnues tant qu'on ne les cite pas
        if AGE_DE[c] <= age:
            loc[c] = m.SOUS_MERVEILLE

    def placer(nom, ou):
        c = carte(nom)
        if AGE_DE[c] > age:
            raise ValueError(f"{NOMS[c]} n'existe pas encore à l'âge {age + 1}")
        if c in places:
            raise ValueError(f"{NOMS[c]} est citée deux fois (une seule existe à 3 joueurs)")
        places.add(c)
        if ou is not None:
            loc[c] = ou
        return c

    places = set()
    for p, qui in enumerate(("moi", "voisin_gauche", "voisin_droite")):
        j = d[qui]
        inconnus = set(j) - {"merveille", "cartes"} - set(LIMITES)
        if inconnus:
            raise ValueError(f"Champs inconnus dans {qui} : {sorted(inconnus)}")
        for champ, (bas, haut) in LIMITES.items():
            if not bas <= j.get(champ, bas) <= haut:
                raise ValueError(f"{qui}.{champ} doit être entre {bas} et {haut}")
        J[p, m.MERV] = merveille(j["merveille"])
        J[p, m.PIECES] = j.get("pieces", 3)
        J[p, m.ETAGES] = j.get("etages", 0)
        J[p, m.VICT] = j.get("points_guerre", 0)
        J[p, m.DEFAITES] = j.get("defaites", 0)
        J[p, m.RES:m.RES + 7] = M_PROD[J[p, m.MERV]]
        w, e = J[p, m.MERV], J[p, m.ETAGES]
        if e > m.M_ETAGES[w]:
            raise ValueError(f"{NOMS_MERVEILLES[w]} n'a que {m.M_ETAGES[w]} étages")
        J[p, m.BOUCL] += m.M_BOUCLIERS[w, :e].sum()
        J[p, m.JOKER] += m.M_SCIENCE[w, :e].sum()
        for nom in j.get("cartes", []):
            m.poser_carte(loc, J, p, placer(nom, None))
    if len(set(J[:, m.MERV] // 2)) < 3:
        raise ValueError("Les trois cités doivent être différentes")
    for nom in d.get("defausse", []):
        K[0, placer(nom, m.DEFAUSSE)] = -2
    enterrees = d.get("sous_ma_merveille", [])
    if len(enterrees) > J[0, m.ETAGES]:
        raise ValueError("sous_ma_merveille : plus de cartes que d'étages bâtis")
    for nom in enterrees:
        K[0, placer(nom, m.SOUS_MERVEILLE)] = -2
    for c in range(NC):
        if 3 <= loc[c] <= 5:
            K[:, c] = -2
    for champ, q in (("main", 0), ("vues_chez_gauche", 1), ("vues_chez_droite", 2)):
        s = m.main_de(q, age, tour)
        for nom in d.get(champ, []):
            c = placer(nom, s)
            if AGE_DE[c] != age:
                raise ValueError(f"{NOMS[c]} n'est pas une carte de l'âge {age + 1}")
            K[0, c] = s
    guildes = sum(c >= m.PREMIERE_GUILDE for c in places)
    if guildes > 5:
        raise ValueError("Pas plus de 5 guildes en jeu à 3 joueurs")
    return loc, J, G, K


def nom_action(a, etages=0):
    c = NOMS[a // 4]
    return {
        m.CONSTRUIRE: f"construire {c}",
        m.MERVEILLE: f"étage {etages + 1} de la merveille avec {c}",
        m.JETER: f"défausser {c} (+3 pièces)",
        m.GRATUIT: f"construire {c} gratuitement (Olympie)",
    }[a % 4]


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


def conseiller(etat, p, net, essais=1000, candidats=8, graine=1):
    """Fige la partie et joue la suite `essais` fois pour chacun des meilleurs coups."""
    act, paye, pr = noter(etat, p, net)
    coups = act[:candidats]
    gain, marge = simuler_coups(*etat, p, coups, net, essais, 0.05, graine)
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
