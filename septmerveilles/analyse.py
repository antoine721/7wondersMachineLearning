"""Quelles cartes font gagner, et quand ? Mesure causale, pas une simple corrélation.

Pour chaque position tirée d'une vraie partie, on fige tout et on joue la suite avec le choix A
puis avec le choix B, dans les mêmes tirages. Le « gain » d'un choix est l'écart de
P(victoire) avec le meilleur AUTRE choix. L'adversaire de comparaison est désigné par le
réseau avant les simulations : prendre le maximum après coup fausserait la mesure.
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
from .donnees import BRUN, COULEUR, COULEURS, GRIS, NC, NOMS, NOMS_MERVEILLES, ROUGE, VERT
from .partie import IA, choisir, recuperer, simuler_coups, tournoi
from .reseau import MAX_ACTIFS


def position_au_hasard(net, graine):
    """Une position d'une partie IA contre IA, à un tour tiré au hasard."""
    m.graine(graine)
    arret = np.random.default_rng(graine).integers(18)
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes = np.empty(m.MAX_ACTIONS)
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    loc, J, G, K = m.nouvelle_partie(-1, -1, -1)
    for _ in range(arret):
        A, X, Y = (np.empty(3, np.int64) for _ in range(3))
        for p in range(3):
            i, _n = choisir(loc, J, G, K, p, IA, net, 0.15, act, pg, pd, notes, idx, val)
            A[p], X[p], Y[p] = act[i], pg[i], pd[i]
        r = m.jouer_tour(loc, J, G, K, A, X, Y)
        if r >= 0:
            recuperer(loc, J, G, K, r, IA, net, idx, val)
        m.fin_de_tour(loc, J, G, K)
    return loc, J, G, K


def _construit(a):
    return a % 4 in (m.CONSTRUIRE, m.GRATUIT)


def mesurer(net, positions, essais):
    """Une ligne par (position, choix) : carte ou couleur, contexte, gain.

    Un processus par cœur ; le résultat ne dépend pas de leur nombre."""
    n = os.cpu_count() or 1
    with ProcessPoolExecutor(n, get_context("spawn")) as ex:
        lots = list(ex.map(_mesurer_lot, [net] * n, [range(k, positions, n) for k in range(n)],
                           [essais] * n))
    return [x for l in lots for x in l[0]], [x for l in lots for x in l[1]]


def _mesurer_lot(net, numeros, essais, graine=5 * 10**8):
    set_num_threads(1)
    cartes, couleurs = [], []
    for i in numeros:
        etat = position_au_hasard(net, graine + i)
        loc, J, G, K = etat
        p = 0
        act = noter(etat, p, net)[0]
        # Meilleure façon de jouer chaque carte et chaque couleur, et meilleur coup sans elle
        paires = []
        for c in sorted({a // 4 for a in act if _construit(a)}):
            a = next(x for x in act if _construit(x) and x // 4 == c)
            b = next(x for x in act if not (_construit(x) and x // 4 == c))
            paires.append(("carte", int(c), a, b))
        for k in range(7):
            a = [x for x in act if _construit(x) and COULEUR[x // 4] == k]
            b = [x for x in act if not (_construit(x) and COULEUR[x // 4] == k)]
            if a and b:
                paires.append(("couleur", k, a[0], b[0]))
        coups = np.array(sorted({int(x) for q in paires for x in q[2:]}))
        if len(coups) < 2:
            continue
        gain = simuler_coups(loc, J, G, K, p, coups, net, essais, 0.05, graine + i * essais)[0]
        moy = dict(zip(coups.tolist(), gain.mean(1).tolist()))
        verts = J[:, m.COUL + VERT]
        ctx = {
            "age": int(G[0]) + 1, "tour": int(G[1]) + 1,
            "mes_verts": int(verts[0]), "verts_max_voisin": int(max(verts[1], verts[2])),
            "mes_symboles_differents": int((J[0, m.SCI:m.SCI + 3] > 0).sum()),
            "mes_boucliers": int(J[0, m.BOUCL]),
            "boucliers_voisins": sorted(int(x) for x in J[1:, m.BOUCL]),
            "mes_brunes": int(J[0, m.COUL + BRUN]), "mes_grises": int(J[0, m.COUL + GRIS]),
        }
        for quoi, k, a, b in paires:
            ligne = {**ctx, "id": k, "gain": moy[int(a)] - moy[int(b)]}
            if quoi == "couleur":
                ligne["boucliers_carte"] = int(m.BOUCLIERS[a // 4])
            (cartes if quoi == "carte" else couleurs).append(ligne)
    return cartes, couleurs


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
    return questions


def analyser(net, positions=3000, essais=60, dossier="resultats"):
    dossier = Path(dossier)
    dossier.mkdir(exist_ok=True)
    cartes, couleurs = mesurer(net, positions, essais)
    par_carte = []
    for c in range(NC):
        r = resume([x for x in cartes if x["id"] == c])
        if r:
            par_carte.append({"carte": NOMS[c], "couleur": COULEURS[COULEUR[c]],
                              "age": int(m.AGE_DE[c]) + 1, **r})
    par_carte.sort(key=lambda x: (x["age"], -x["gain"]))
    parts, total, merv, detail = tournoi(60000, np.full(3, IA), net, net, np.full(3, -1), 77)
    merveilles = sorted(({"merveille": NOMS_MERVEILLES[w],
                          "victoires": round(100 * float(parts[merv == w].mean()), 1),
                          "points": round(float(total[merv == w].mean()), 1)}
                         for w in range(7)), key=lambda x: -x["victoires"])
    noms = ["guerre", "trésor", "merveille", "civil", "science", "commerce", "guildes"]
    gagne = parts == 1
    points = [{"source": n, "gagnant": round(float(detail[gagne][:, i].mean()), 1),
               "perdant": round(float(detail[parts == 0][:, i].mean()), 1)}
              for i, n in enumerate(noms)]
    res = {"positions": positions, "essais_par_coup": essais, "merveilles": merveilles,
           "points": points, "cartes": par_carte, "situations": situations(couleurs)}
    (dossier / "analyse.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    (dossier / "analyse.md").write_text(en_markdown(res))
    return res


def en_markdown(r):
    s = [
        "# Ce que l'IA a appris", "",
        f"Mesuré sur {r['positions']} positions, {r['essais_par_coup']} fins de partie jouées "
        "par coup comparé. Jeu de base, 3 joueurs, faces A, trois IA de même niveau.", "",
        "**Gain** = points de % de victoire gagnés (ou perdus) en construisant cette carte plutôt "
        "que le meilleur autre coup de la main. **±** = marge d'erreur à 95 %. Si la marge dépasse "
        "le gain, on ne peut pas conclure.", "",
        "## Selon la situation", "", "| Situation | Gain | ± | Cas |", "|---|---:|---:|---:|"]
    s += [f"| {x['situation']} | {x['gain']:+} | {x['marge']} | {x['n']} |"
          for x in r["situations"]]
    for age in (1, 2, 3):
        s += ["", f"## Cartes de l'âge {age}", "", "| Carte | Couleur | Gain | ± | Cas |",
              "|---|---|---:|---:|---:|"]
        s += [f"| {x['carte']} | {x['couleur']} | {x['gain']:+} | {x['marge']} | {x['n']} |"
              for x in r["cartes"] if x["age"] == age]
    s += ["", "## Merveilles", "", "33,3 % = merveille neutre.", "",
          "| Merveille | Victoires (%) | Points |", "|---|---:|---:|"]
    s += [f"| {x['merveille']} | {x['victoires']} | {x['points']} |" for x in r["merveilles"]]
    s += ["", "## D'où viennent les points", "",
          "Simple constat (corrélation) : ne dit pas ce qui CAUSE la victoire.", "",
          "| Source | Gagnant | Perdants |", "|---|---:|---:|"]
    s += [f"| {x['source']} | {x['gagnant']} | {x['perdant']} |" for x in r["points"]]
    return "\n".join(s) + "\n"
