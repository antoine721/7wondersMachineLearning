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


def test_exemple():
    loc, J, G, K = lire_situation(BASE)
    assert J[0, m.SCI:m.SCI + 3].tolist() == [0, 1, 1]
    assert J[:, m.BOUCL].tolist() == [0, 4, 0]
    d = copy.deepcopy(BASE)
    d["voisin_gauche"]["etages"] = 1  # Rhodes nuit : 1 bouclier par étage
    assert lire_situation(d)[1][1, m.BOUCL] == 5
    r = conseiller((loc, J, G, K), 0, nouveau_reseau(8, 8), essais=20)
    assert len(r) == 8 and all(0 <= x["victoire"] <= 1 for x in r)


@pytest.mark.parametrize("champ,valeur,message", [
    ("main", ["École"], "main doit avoir"),
    ("main", ["École"] * 6, "deux fois"),
    ("main", ["Bains"] + BASE["main"][1:], "deux fois"),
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
    loc, J, G, K = m.nouvelle_partie(0, 2, 4)
    net = nouveau_reseau(8, 8)
    a = conseiller((loc, J, G, K), 0, net, essais=30)
    x, y = np.flatnonzero(loc == 1)[0], np.flatnonzero(loc == 2)[0]
    loc2, K2 = loc.copy(), K.copy()
    loc2[x], loc2[y] = 2, 1
    m.regarder_main(loc2, G, K2, 1), m.regarder_main(loc2, G, K2, 2)
    assert conseiller((loc2, J, G, K2), 0, net, essais=30) == a


def test_json_equivalent_a_la_vraie_partie():
    """Décrire une position en JSON redonne exactement l'état public du moteur."""
    act, pg, pd = (np.empty(32, np.int64) for _ in range(3))
    notes, idx, val = np.empty(32), np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    net = nouveau_reseau(8, 8)
    for graine in range(40):
        m.graine(graine)
        loc, J, G, K = m.nouvelle_partie(-1, -1, -1)
        for _ in range(graine % 18):
            A, X, Y = (np.empty(3, np.int64) for _ in range(3))
            for p in range(3):
                i, _n = choisir(loc, J, G, K, p, EXPERT, net, 0.0, act, pg, pd, notes, idx, val)
                A[p], X[p], Y[p] = act[i], pg[i], pd[i]
            tour_complet(loc, J, G, K, A, X, Y, [EXPERT] * 3, net)
            m.fin_de_tour(loc, J, G, K)
        noms = lambda masque: [NOMS[c] for c in np.flatnonzero(masque)]
        d = {"age": int(G[0]) + 1, "tour": int(G[1]) + 1,
             "main": noms(loc == m.main_de(0, G[0], G[1]))}
        for p, q in enumerate(("moi", "voisin_gauche", "voisin_droite")):
            d[q] = {"merveille": NOMS_MERVEILLES[J[p, m.MERV]], "pieces": int(J[p, m.PIECES]),
                    "etages": int(J[p, m.ETAGES]), "points_guerre": int(J[p, m.VICT]),
                    "defaites": int(J[p, m.DEFAITES]), "cartes": noms(loc == 3 + p)}
        J2 = lire_situation(json.loads(json.dumps(d)))[1]
        assert np.array_equal(J, J2)
