"""Quelles cartes font gagner, et quand ? Mesure causale, pas une simple corrélation.

Pour chaque position tirée d'une vraie partie, on fige tout et on joue la suite avec le choix A
puis avec le choix B, dans les mêmes tirages. Le « gain » d'un choix est l'écart de
P(victoire) avec le meilleur AUTRE choix. Une première série de simulations désigne cet autre
choix, une seconde, indépendante, mesure l'écart : tout faire avec la même série fausserait la
mesure. Les adversaires ont des styles variés et font des erreurs, comme à une vraie table.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from numba import set_num_threads

from . import moteur as m
from .conseil import noter
from .donnees import BRUN, COULEUR, COULEURS, GRIS, NC, NM, NOM_ID, NOMS, NOMS_MERVEILLES, ROUGE, VERT
from .partie import IA, NB_BIAIS, NIVEAUX, STYLES, choisir, simuler_coups, tour_complet, tournoi
from .reseau import MAX_ACTIFS

ETAGE, DEFAUSSER = 7, 8  # suite des 7 couleurs, comme les colonnes de STYLES
SORTES = COULEURS + ["étage de merveille", "défausser"]


def table(styles):
    """(temp, biais) : moi fort et sans style, les autres de niveau moyen."""
    temp = np.full(len(styles) + 1, NIVEAUX["moyen"])
    temp[0] = NIVEAUX["fort"]
    return temp, np.array([np.zeros(NB_BIAIS)] + [STYLES[s] for s in styles], np.float64)


def position_au_hasard(net, graine, N, temp, biais):
    """Une position d'une partie entre ces joueurs, à un tour tiré au hasard."""
    m.graine(graine)
    arret = np.random.default_rng(graine).integers(18)
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes = np.empty(m.MAX_ACTIONS)
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    loc, J, G, K = m.nouvelle_partie(np.full(N, -1))
    for _ in range(arret):
        A, X, Y = (np.empty(N, np.int64) for _ in range(3))
        for p in range(N):
            t = max(temp[p], 0.15)  # un peu de variété chez moi aussi
            i, _n = choisir(loc, J, G, K, p, IA, net, t, biais[p], act, pg, pd, notes, idx, val)
            A[p], X[p], Y[p] = act[i], pg[i], pd[i]
        tour_complet(loc, J, G, K, A, X, Y, [IA] * N, net, temp, biais)
        m.fin_de_tour(loc, J, G, K)
    return loc, J, G, K


def _sorte(a):
    return {m.MERVEILLE: ETAGE, m.JETER: DEFAUSSER}.get(int(a) % 4, int(COULEUR[a // 8]))


def _construit(a):
    return a % 4 in (m.CONSTRUIRE, m.GRATUIT)


def mesurer(net, N, positions, essais):
    """Une ligne par (position, choix) : carte ou sorte de coup, contexte, gain.

    Un processus par cœur ; le résultat ne dépend pas de leur nombre."""
    n = os.cpu_count() or 1
    with ProcessPoolExecutor(n, get_context("spawn")) as ex:
        lots = list(ex.map(_mesurer_lot, [net] * n, [N] * n,
                           [range(k, positions, n) for k in range(n)], [essais] * n))
    return [x for l in lots for x in l[0]], [x for l in lots for x in l[1]]


def _mesurer_lot(net, N, numeros, essais, graine=5 * 10**8):
    set_num_threads(1)
    cartes, sortes = [], []
    noms_styles = list(STYLES)
    for i in numeros:
        rng = np.random.default_rng(graine + i)
        temp, biais = table(rng.choice(noms_styles, N - 1))
        etat = position_au_hasard(net, graine + i, N, temp, biais)
        loc, J, G, K = etat
        act = noter(etat, 0, net)[0]
        # Meilleure façon (selon le réseau) de construire chaque carte, l'étage, la défausse
        coups = {}
        for a in act:
            coups.setdefault(int(a) // 8 if _construit(a) else -_sorte(a), int(a))
        coups = np.array(sorted(coups.values()))
        if len(coups) < 2:
            continue

        def jouer(nb, decalage, te, bi):
            return simuler_coups(loc, J, G, K, 0, coups, net, nb, graine + i * 1000 + decalage,
                                 np.full(N, IA), te, bi)[0].mean(1)
        tri = jouer(essais, 0, temp, biais)  # 1re série : désigne l'autre choix
        vrai = jouer(essais, 500, temp, biais)  # 2e série : mesure
        # Même position, seuls mes deux voisins changent de style
        s = noms_styles[1 + i // 4 % (len(noms_styles) - 1)]
        neutre = jouer(essais, 250, *table(["equilibre"] * (N - 1)))
        voisins = [s] * 2 if N == 3 else [s, "equilibre", s]
        style = jouer(essais, 250, *table(voisins))

        sorte = np.array([_sorte(a) for a in coups])
        verts = J[:, m.COUL + VERT]
        cotes = [1, N - 1]
        ctx = {
            "age": int(G[0]) + 1, "tour": int(G[1]) + 1, "merveille": int(J[0, m.MERV]),
            "mes_verts": int(verts[0]), "verts_max_voisin": int(max(verts[q] for q in cotes)),
            "mes_symboles_differents": int((J[0, m.SCI:m.SCI + 3] > 0).sum()),
            "mes_boucliers": int(J[0, m.BOUCL]),
            "boucliers_voisins": sorted(int(J[q, m.BOUCL]) for q in cotes),
            "mes_brunes": int(J[0, m.COUL + BRUN]), "mes_grises": int(J[0, m.COUL + GRIS]),
            "style": s,
        }

        def ecart(dedans):
            a = np.flatnonzero(dedans)[np.argmax(tri[dedans])]
            b = np.flatnonzero(~dedans)[np.argmax(tri[~dedans])]
            return a, b
        for x, c in enumerate(coups):
            if _construit(c):
                a, b = ecart(np.arange(len(coups)) == x)
                cartes.append({**ctx, "id": int(NOM_ID[c // 8]), "gain": float(vrai[a] - vrai[b])})
        for k in set(sorte.tolist()):
            if (sorte == k).all():
                continue
            a, b = ecart(sorte == k)
            sortes.append({
                **ctx, "id": k, "gain": float(vrai[a] - vrai[b]),
                "boucliers_carte": int(m.BOUCLIERS[coups[a] // 8]) if k == ROUGE else 0,
                "effet_style": float((style[a] - style[b]) - (neutre[a] - neutre[b]))})
    return cartes, sortes


def resume(lignes, minimum=25):
    if len(lignes) < minimum:
        return None
    g = 100 * np.array([x["gain"] for x in lignes])
    return {"gain": round(float(g.mean()), 1),
            "marge": round(float(1.96 * g.std() / np.sqrt(len(g))), 1), "n": len(g)}


def situations(couleurs):
    """Les hypothèses du projet, posées comme des questions précises."""
    V = [x for x in couleurs if x["id"] == VERT]
    R = [x for x in couleurs if x["id"] == ROUGE]
    questions = []

    def q(texte, lignes):
        r = resume(lignes)
        if r:
            questions.append({"situation": texte, **r})
    for age in (1, 2, 3):
        for n in range(4):
            q(f"Âge {age}, j'ai {n}{' ou plus' if n == 3 else ''} symbole(s) différent(s) "
              ": prendre une verte",
              [x for x in V if x["age"] == age and x["mes_symboles_differents"] == n])
    for age in (2, 3):
        q(f"Âge {age}, aucun voisin n'a plus d'une verte : prendre une verte",
          [x for x in V if x["age"] == age and x["verts_max_voisin"] <= 1])
        q(f"Âge {age}, un voisin a 3 vertes ou plus : prendre une verte",
          [x for x in V if x["age"] == age and x["verts_max_voisin"] >= 3])
    for age in (1, 2, 3):
        def bascule(x, age=age):
            a, b = x["mes_boucliers"], x["mes_boucliers"] + x["boucliers_carte"]
            return sum(a <= v <= b for v in x["boucliers_voisins"])
        for n, t in ((0, "ne change aucune guerre"), (1, "change une guerre"),
                     (2, "change les deux guerres")):
            q(f"Âge {age}, la carte rouge {t} : la prendre",
              [x for x in R if x["age"] == age and bascule(x) == n])
    for k, champ, nom in ((BRUN, "mes_brunes", "brune"), (GRIS, "mes_grises", "grise")):
        for age in (1, 2):
            for n in range(4):
                q(f"Âge {age}, j'ai {n}{' ou plus' if n == 3 else ''} {nom}(s) : en prendre une",
                  [x for x in couleurs if x["id"] == k and x["age"] == age
                   and min(x[champ], 3) == n])
    for k, nom in ((ETAGE, "bâtir un étage de merveille"), (DEFAUSSER, "défausser pour 3 pièces")):
        for age in (1, 2, 3):
            for t, nt in (((1, 2, 3), "début"), ((4, 5, 6), "fin")):
                q(f"Âge {age} ({nt}) : {nom}",
                  [x for x in couleurs if x["id"] == k and x["age"] == age and x["tour"] in t])
    return questions


def par_style(sortes):
    """De combien le gain d'une couleur bouge quand mes deux voisins adoptent un style."""
    res = []
    for s in list(STYLES)[1:]:
        for k in range(8):
            r = resume([{"gain": x["effet_style"]} for x in sortes
                        if x["style"] == s and x["id"] == k])
            if r:
                res.append({"voisins": s, "sorte": SORTES[k], **r})
    return res


def analyser(net, joueurs=4, positions=5000, essais=24, dossier="resultats"):
    dossier = Path(dossier)
    dossier.mkdir(exist_ok=True)
    N = joueurs
    cartes, sortes = mesurer(net, N, positions, essais)
    par_carte, par_couleur = [], []
    for c in range(NC):
        if m.JUMELLE[c] >= 0 and NOMS[m.JUMELLE[c]] == NOMS[c] and m.JUMELLE[c] < c:
            continue  # second exemplaire
        r = resume([x for x in cartes if x["id"] == NOM_ID[c] and x["age"] == m.AGE_DE[c] + 1])
        if r:
            par_carte.append({"carte": NOMS[c], "couleur": COULEURS[COULEUR[c]],
                              "age": int(m.AGE_DE[c]) + 1, **r})
    par_carte.sort(key=lambda x: (x["age"], -x["gain"]))
    for age in (1, 2, 3):
        for k in range(9):
            r = resume([x for x in sortes if x["id"] == k and x["age"] == age])
            if r:
                par_couleur.append({"age": age, "sorte": SORTES[k], **r})
    parts, total, merv, detail = tournoi(60000, np.full(N, IA), net, net, np.full(N, -1), 77,
                                         np.zeros(N), np.zeros((N, NB_BIAIS)))
    noms = ["guerre", "trésor", "merveille", "civil", "science", "commerce", "guildes"]
    merveilles = []
    for w in range(NM):
        ici = merv == w
        merveilles.append({
            "merveille": NOMS_MERVEILLES[w], "victoires": round(100 * float(parts[ici].mean()), 1),
            "points": round(float(total[ici].mean()), 1),
            **{n: round(float(detail[ici][:, i].mean()), 1) for i, n in enumerate(noms)}})
    merveilles.sort(key=lambda x: -x["victoires"])
    gagne = parts == 1
    points = [{"source": n, "gagnant": round(float(detail[gagne][:, i].mean()), 1),
               "perdant": round(float(detail[parts == 0][:, i].mean()), 1)}
              for i, n in enumerate(noms)]
    res = {"joueurs": N, "positions": positions, "essais_par_coup": essais,
           "couleurs": par_couleur, "situations": situations(sortes),
           "styles": par_style(sortes), "cartes": par_carte, "merveilles": merveilles,
           "points": points}
    (dossier / f"analyse_{N}_joueurs.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    (dossier / f"analyse_{N}_joueurs.md").write_text(en_markdown(res))
    return res


def en_markdown(r):
    N = r["joueurs"]
    s = [
        f"# Ce que l'IA a appris à {N} joueurs", "",
        f"Mesuré sur {r['positions']} positions, {r['essais_par_coup']} fins de partie jouées "
        "par coup comparé et par série. Deuxième édition. Les adversaires sont des IA de niveau "
        "moyen aux styles variés.", "",
        "**Gain** = points de % de victoire gagnés (ou perdus) en faisant ce coup plutôt que le "
        "meilleur autre coup de la main. **±** = marge d'erreur à 95 %. Si la marge dépasse le "
        "gain, on ne peut pas conclure. Un gain moyen négatif est normal : la plupart du temps "
        "une autre carte est meilleure. Compare les cartes entre elles.", ""]

    def tableau(titre, colonnes, lignes):
        s.extend(["## " + titre, "", "| " + " | ".join(colonnes) + " |",
                  "|" + "---|" * len(colonnes)])
        s.extend("| " + " | ".join(str(x) for x in l) + " |" for l in lignes)
        s.append("")
    fin = lambda x: (f"{x['gain']:+}", x["marge"], x["n"])
    for age in (1, 2, 3):
        tableau(f"Couleurs à l'âge {age}", ["Coup", "Gain", "±", "Cas"],
                [(x["sorte"], *fin(x)) for x in sorted(r["couleurs"], key=lambda x: -x["gain"])
                 if x["age"] == age])
    tableau("Selon la situation", ["Situation", "Gain", "±", "Cas"],
            [(x["situation"], *fin(x)) for x in r["situations"]])
    s += ["Le tableau suivant garde la même position et change seulement le style des deux "
          "voisins : « + » = ce coup devient plus intéressant.", ""]
    tableau("Si mes voisins jouent un style marqué", ["Voisins", "Mon coup", "Effet", "±", "Cas"],
            [(x["voisins"], x["sorte"], *fin(x)) for x in r["styles"]])
    for age in (1, 2, 3):
        tableau(f"Cartes de l'âge {age}", ["Carte", "Couleur", "Gain", "±", "Cas"],
                [(x["carte"], x["couleur"], *fin(x)) for x in r["cartes"] if x["age"] == age])
    s += [f"{100 / N:.0f} % = merveille neutre. Les autres colonnes disent d'où l'IA tire ses "
          "points avec cette merveille.", ""]
    cles = list(r["merveilles"][0])
    tableau("Merveilles", ["Merveille", "Victoires (%)", *cles[2:]],
            [tuple(x.values()) for x in r["merveilles"]])
    s += ["Simple constat (corrélation) : ne dit pas ce qui CAUSE la victoire.", ""]
    tableau("D'où viennent les points", ["Source", "Gagnant", "Perdants"],
            [tuple(x.values()) for x in r["points"]])
    return "\n".join(s).rstrip() + "\n"
