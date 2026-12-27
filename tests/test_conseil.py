import copy
import json
from pathlib import Path

import numpy as np
import pytest

from septmerveilles import moteur as m
from septmerveilles.conseil import conseiller, lire_situation
from septmerveilles.donnees import NOMS, NOMS_MERVEILLES
from septmerveilles.partie import EXPERT, choisir, tour_complet
from septmerveilles.reseau import MAX_ACTIFS, nouveau_reseau

BASE = json.loads((Path(__file__).parent.parent / "exemples/situation.json").read_text())
BASE.pop("sous_ma_merveille")  # les tests le remettent quand ils en ont besoin


def test_exemple():
    loc, J, G, K = lire_situation(BASE)
    assert J[0, m.SCI:m.SCI + 3].tolist() == [0, 1, 1]
    assert J[:, m.BOUCL].tolist() == [0, 4, 0, 0]
    d = copy.deepcopy(BASE)
    d["voisin_gauche"]["etages"] = 1  # Rhodes nuit : 1 bouclier par étage
    assert lire_situation(d)[1][1, m.BOUCL] == 5
    r = conseiller((loc, J, G, K), 0, nouveau_reseau(8, 8), essais=20)
    assert len(r) == 8 and all(0 <= x["victoire"] <= 1 for x in r)


@pytest.mark.parametrize("champ,valeur,message", [
    ("main", ["École"], "main doit avoir"),
    ("main", ["École"] * 6, "trop de fois"),
    ("main", ["Marché"] + BASE["main"][1:], "trop de fois"),
    ("main", ["Palace"] + BASE["main"][1:], "n'existe pas encore"),
    ("main", ["Ecolle"] + BASE["main"][1:], "Carte inconnue"),
    ("age", 4, "age doit"),
    ("trou", 1, "Champs inconnus"),
])
def test_erreurs_claires(champ, valeur, message):
    d = copy.deepcopy(BASE)
    d[champ] = valeur
    with pytest.raises(ValueError, match=message):
        lire_situation(d)


def test_le_conseiller_ne_triche_pas():
    """Échanger des cartes que je n'ai pas vues ne doit rien changer au conseil."""
    m.graine(3)
    loc, J, G, K = m.nouvelle_partie(np.array([0, 2, 4, 6]))
    net = nouveau_reseau(8, 8)
    a = conseiller((loc, J, G, K), 0, net, essais=30)
    x, y = np.flatnonzero(loc == 1)[0], np.flatnonzero(loc == 2)[0]
    loc2, K2 = loc.copy(), K.copy()
    loc2[x], loc2[y] = 2, 1
    m.regarder_main(loc2, G, K2, 1), m.regarder_main(loc2, G, K2, 2)
    assert conseiller((loc2, J, G, K2), 0, net, essais=30) == a


@pytest.mark.parametrize("N", [3, 4])
def test_json_equivalent_a_la_vraie_partie(N):
    """Décrire une position en JSON redonne exactement l'état public du moteur."""
    from septmerveilles.conseil import PLACES
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes, idx, val = np.empty(m.MAX_ACTIONS), np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    net = nouveau_reseau(8, 8)
    for graine in range(40):
        m.graine(graine)
        loc, J, G, K = m.nouvelle_partie(np.full(N, -1))
        for _ in range(graine % 18):
            A, X, Y = (np.empty(N, np.int64) for _ in range(3))
            for p in range(N):
                i, _n = choisir(loc, J, G, K, p, EXPERT, net, 0.0, np.zeros(9), act, pg, pd, notes, idx, val)
                A[p], X[p], Y[p] = act[i], pg[i], pd[i]
            tour_complet(loc, J, G, K, A, X, Y, [EXPERT] * N, net)
            m.fin_de_tour(loc, J, G, K)
        noms = lambda masque: [NOMS[c] for c in np.flatnonzero(masque)]
        d = {"age": int(G[0]) + 1, "tour": int(G[1]) + 1,
             "main": noms(loc == m.main_de(0, G[0], G[1], N))}
        for p, q in enumerate(PLACES[N]):
            d[q] = {"merveille": NOMS_MERVEILLES[J[p, m.MERV]], "pieces": int(J[p, m.PIECES]),
                    "etages": int(J[p, m.ETAGES]), "points_guerre": int(J[p, m.VICT]),
                    "defaites": int(J[p, m.DEFAITES]), "cartes": noms(loc == m.BATIE + p)}
        J2 = lire_situation(json.loads(json.dumps(d)))[1]
        assert np.array_equal(J, J2)


def test_defausse_des_ages_passes():
    """Cartes sorties = défausse + étages bâtis, même si le JSON ne peut pas dire lesquelles."""
    from septmerveilles.donnees import AGE_DE
    d = copy.deepcopy(BASE)
    loc, J, G, K = lire_situation(d)
    vus = set()
    for g in range(30):
        m.graine(g)
        L, _ = m.tirer_monde(loc, J, G, K, 0)
        sorties = (L == m.DEFAUSSE) | (L == m.SOUS_MERVEILLE)
        assert (L == m.SOUS_MERVEILLE).sum() == J[:, m.ETAGES].sum() == 1
        # âge I : 28 cartes ; toutes celles qui ne sont pas construites sont sorties
        assert (sorties & (AGE_DE == 0)).sum() == 28 - ((loc >= m.BATIE) & (loc < m.DEFAUSSE) & (AGE_DE == 0)).sum()
        vus |= set(np.flatnonzero(L == m.SOUS_MERVEILLE).tolist())
    assert len(vus) > 3  # tirée au sort, pas figée


def test_cartes_enterrees_connues():
    d = copy.deepcopy(BASE)
    d["sous_ma_merveille"], d["defausse"] = ["Marché"], ["Tour de garde"]
    d["voisin_droite"]["cartes"].remove("Marché")
    loc, J, G, K = lire_situation(d)
    for g in range(10):
        m.graine(g)
        L, _ = m.tirer_monde(loc, J, G, K, 0)
        assert np.flatnonzero(L == m.SOUS_MERVEILLE).tolist() == [NOMS.index("Marché")]
        assert L[NOMS.index("Tour de garde")] == m.DEFAUSSE


def test_ne_triche_pas_sur_la_vieille_defausse():
    """Défausse et cartes enterrées des âges passés sont face cachée : les échanger ne change rien."""
    loc, J, G, K = lire_situation(BASE)
    a, b = NOMS.index("Tour de garde"), NOMS.index("Comptoir ouest")
    mondes = []
    for x, y in ((m.DEFAUSSE, m.SOUS_MERVEILLE), (m.SOUS_MERVEILLE, m.DEFAUSSE)):
        l2 = loc.copy()
        l2[a], l2[b] = x, y
        m.graine(5)
        mondes.append(m.tirer_monde(l2, J, G, K, 0)[0])
    assert np.array_equal(*mondes)
