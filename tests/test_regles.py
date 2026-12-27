"""Règles vérifiées à la main, plus des parties aléatoires contrôlées de bout en bout."""
import numpy as np
import pytest

from septmerveilles import moteur as m
from septmerveilles.donnees import (
    AGE_1, AGE_2, AGE_3, COUT, ID, JUMELLE, NC, NOMS_MERVEILLES, PROD, carte, merveille,
)
from septmerveilles.partie import EXPERT, GLOUTON, HASARD, choisir, tour_complet
from septmerveilles.reseau import MAX_ACTIFS, NF, decrire, nouveau_reseau


def etat(merveilles=("Gizeh jour", "Rhodes jour", "Olympie jour"), cartes=((), (), ()), pieces=(3, 3, 3)):
    loc, J, G, K = m.nouvelle_partie(np.array([merveille(x) for x in merveilles]))
    loc[:] = m.PIOCHE
    for p in range(len(J)):
        J[p, m.PIECES] = pieces[p]
        for c in cartes[p]:
            c = carte(c)
            m.poser_carte(loc, J, p, c if loc[c] == m.PIOCHE else JUMELLE[c])
    return loc, J, G, K


def cout(texte):
    return np.array([texte.count(x) for x in "BPAMVYT"], np.int64)


def points(loc, J, p=0):
    s = np.empty(7, np.int64)
    return m.score(loc, J, p, s), dict(zip(
        ["guerre", "tresor", "merveille", "civil", "science", "commerce", "guildes"], s.tolist()))


def test_paquets():
    assert len(AGE_1) == len(AGE_2) == len(AGE_3) + 5 == 21


@pytest.mark.parametrize("a,b,c,j,attendu", [
    (1, 0, 0, 0, 1), (1, 1, 0, 0, 2), (1, 1, 1, 0, 10), (2, 1, 1, 0, 13), (3, 0, 0, 0, 9),
    (2, 2, 2, 0, 26), (1, 1, 0, 1, 10), (3, 0, 0, 1, 16), (2, 1, 1, 2, 26),
])
def test_science(a, b, c, j, attendu):
    assert m.points_science(a, b, c, j) == attendu


def test_achat():
    # Gizeh produit de la pierre ; Rhodes (gauche) du minerai ; Olympie (droite) de l'argile
    loc, J, _, _ = etat()
    assert m.achat(loc, J, 0, cout("P"), 0) == (0, 0)
    assert m.achat(loc, J, 0, cout("M"), 0) == (2, 0)
    assert m.achat(loc, J, 0, cout("MA"), 0) == (2, 2)
    assert m.achat(loc, J, 0, cout("MM"), 0)[0] == m.IMPOSSIBLE
    assert m.achat(loc, J, 0, cout("V"), 0)[0] == m.IMPOSSIBLE


def test_comptoirs_et_marche():
    loc, J, _, _ = etat(cartes=(("Comptoir est", "Marché"), ("Chantier",), ("Chantier", "Presse I")))
    assert m.achat(loc, J, 0, cout("B"), 0) == (0, 1)      # est = voisin de droite
    assert m.achat(loc, J, 0, cout("BB"), 0) == (2, 1)
    assert m.achat(loc, J, 0, cout("Y"), 0) == (0, 1)
    loc, J, _, _ = etat(cartes=(("Comptoir ouest",), ("Chantier",), ("Chantier",)))
    assert m.achat(loc, J, 0, cout("B"), 0) == (1, 0)


def test_ressources_au_choix_et_non_vendables():
    loc, J, _, _ = etat(cartes=(("Fosse argileuse",), ("Caravansérail", "Forum"), ()))
    assert m.achat(loc, J, 0, cout("A"), 0) == (0, 0)
    assert m.achat(loc, J, 0, cout("AM"), 0) == (0, 2) or m.achat(loc, J, 0, cout("AM"), 0) == (2, 0)
    # Les cartes jaunes du voisin ne se vendent pas
    assert m.achat(loc, J, 0, cout("B"), 0)[0] == m.IMPOSSIBLE


def achat_force_brute(loc, J, p, c):
    """Énumère tous les choix possibles, sans la programmation dynamique du moteur."""
    besoin = [r for r in range(7) for _ in range(c[r])]
    sources = []
    for k, prix_brun in ((0, 0), (1, 1 if loc[m.C_OUEST] == m.BATIE + p else 2),
                         (2, 1 if loc[m.C_EST] == m.BATIE + p else 2)):
        q = (p + (0, 1, len(J) - 1)[k]) % len(J)
        gris = 0 if k == 0 else (1 if loc[m.C_MARCHE] == m.BATIE + p else 2)
        for r in range(7):
            sources += [({r}, prix_brun if r < 4 else gris)] * int(J[q, m.RES + r])
        for nom, ens in (("Fosse argileuse", {2, 3}), ("Exploitation forestière", {0, 1}),
                         ("Excavation", {1, 2})):
            if loc[ID[nom]] == m.BATIE + q:
                sources.append((ens, prix_brun))
        if k == 0:
            for nom, ens in (("Caravansérail", {0, 1, 2, 3}), ("Forum", {4, 5, 6})):
                if loc[ID[nom]] == m.BATIE + q:
                    sources.append((ens, 0))
            nom, e = NOMS_MERVEILLES[J[q, m.MERV]], J[q, m.ETAGES]
            if (nom, e >= 2) == ("Alexandrie jour", True) or (nom == "Alexandrie nuit" and e >= 1):
                sources.append(({0, 1, 2, 3}, 0))
            if nom == "Alexandrie nuit" and e >= 2:
                sources.append(({4, 5, 6}, 0))
    meilleur = [m.IMPOSSIBLE * 2]

    def essayer(i, pris, prix):
        if prix >= meilleur[0]:
            return
        if i == len(besoin):
            meilleur[0] = prix
            return
        vus = set()
        for k, (ens, px) in enumerate(sources):
            cle = (frozenset(ens), px)
            if k not in pris and besoin[i] in ens and cle not in vus:
                vus.add(cle)
                essayer(i + 1, pris | {k}, prix + px)
    essayer(0, frozenset(), 0)
    return meilleur[0]


def test_construction_chaine_cout_et_doublon():
    loc, J, G, _ = etat(cartes=(("Bains", "Presse I"), (), ()), pieces=(0, 3, 3))
    for c in ("Aqueduc", "Presse II", "Scierie", "Muraille"):
        loc[carte(c)] = 0
    a, g, d = (np.empty(32, np.int64) for _ in range(3))
    G[0] = 1
    n = m.actions_legales(loc, J, G, 0, a, g, d)
    construire = {x // 8 for x in a[:n] if x % 4 == m.CONSTRUIRE}
    assert construire == {carte("Aqueduc")}  # chaîne ; doublon, 1 pièce et 3 pierres refusés


def test_guerre():
    loc, J, _, _ = etat(cartes=(("Muraille",), ("Caserne",), ("Écuries",)))
    m.guerre(J, 1)
    assert J[:, m.VICT].tolist() == [3, 0, 3]
    assert J[:, m.DEFAITES].tolist() == [0, 2, 0]
    assert points(loc, J, 1)[1]["guerre"] == -2


def test_effets_jaunes_et_guildes():
    loc, J, _, _ = etat(cartes=(("Chantier", "Port", "Marché", "Phare", "Arène"),
                                ("Filon", "Scierie", "Presse I"), ("Cavité", "Autel")))
    J[0, m.ETAGES], J[1, m.ETAGES] = 2, 1
    assert m.pieces_carte(J, 0, carte("Vignoble")) == 4
    assert m.pieces_carte(J, 0, carte("Port")) == 1
    assert m.pieces_carte(J, 0, carte("Phare")) == 4  # se compte elle-même
    assert m.pieces_carte(J, 0, carte("Arène")) == 6
    assert points(loc, J)[1]["commerce"] == 1 + 4 + 2
    for g, attendu in (("travailleurs", 3), ("décorateurs", 0), ("artisans", 2), ("magistrats", 1), ("bâtisseurs", 3),
                       ("armateurs", 2), ("commerçants", 0)):
        l2, J2 = loc.copy(), J.copy()
        m.poser_carte(l2, J2, 0, carte("Guilde des " + g))
        assert points(l2, J2)[1]["guildes"] == attendu, g


def test_victoire_relative_et_egalites():
    loc, J, _, _ = etat(cartes=(("Aqueduc",), ("Autel",), ()), pieces=(0, 0, 0))
    w = np.empty(3)
    m.parts_de_victoire(loc, J, w)
    assert w.tolist() == [1, 0, 0]
    loc, J, _, _ = etat(cartes=(("Autel",), ("Théâtre",), ()), pieces=(1, 2, 0))
    m.parts_de_victoire(loc, J, w)
    assert w.tolist() == [0, 1, 0]  # 2-2 : le plus de pièces
    J[0, m.PIECES] = 2
    m.parts_de_victoire(loc, J, w)
    assert w.tolist() == [0.5, 0.5, 0]


def actions(loc, J, G, p):
    a, g, d = (np.empty(32, np.int64) for _ in range(3))
    n = m.actions_legales(loc, J, G, p, a, g, d)
    return {int(a[i]): (int(g[i]), int(d[i])) for i in range(n)}


def test_chainages_2020():
    from septmerveilles.donnees import CHAINE, NOMS
    chaine = lambda n: {NOMS[c] for c in CHAINE[ID[n]] if c >= 0}
    assert chaine("Panthéon") == {"Autel"} and chaine("Jardins") == {"Théâtre"}
    assert not chaine("Temple") and chaine("Statue") == {"Puits"}
    # chaque carte verte des âges I et II en débloque deux (règle rappelée par le livret)
    for n in ("Officine", "Atelier", "Dispensaire", "Laboratoire", "Bibliothèque", "École"):
        assert len({NOMS[c] for c in range(NC) if ID[n] in CHAINE[c]}) == 2, n


def test_guilde_des_decorateurs():
    loc, J, _, _ = etat(("Rhodes nuit", "Gizeh nuit", "Olympie jour"), (("Guilde des décorateurs",),) + ((),) * 2)
    J[0, m.ETAGES] = 1
    assert points(loc, J)[1]["guildes"] == 0
    J[0, m.ETAGES] = 2  # Rhodes nuit n'a que deux étages
    assert points(loc, J)[1]["guildes"] == 7


@pytest.mark.parametrize("face,etages,tour,cartes,attendu", [
    ("jour", 2, 3, (), True), ("jour", 1, 3, (), False), ("jour", 2, 3, ("Caserne",), False),
    ("nuit", 1, 0, ("Caserne",), True), ("nuit", 1, 5, (), False), ("nuit", 2, 5, (), True),
    ("nuit", 2, 3, (), False),
])
def test_olympie(face, etages, tour, cartes, attendu):
    loc, J, G, _ = etat((f"Olympie {face}", "Gizeh jour", "Rhodes jour"), (cartes, (), ()), (0, 0, 0))
    J[0, m.ETAGES] = etages
    G[:] = 1, tour
    c = carte("Muraille")
    loc[c] = m.main_de(0, 1, tour, 3)
    assert (c * 8 + m.GRATUIT in actions(loc, J, G, 0)) == attendu


def test_rhodes_nuit_et_ephese():
    loc, J, G, _ = etat(("Rhodes nuit", "Gizeh jour", "Éphèse nuit"))
    c = carte("Autel")
    m.poser(loc, J, 0, c * 8 + m.MERVEILLE, 0, 0)
    m.encaisser(J, 0, c * 8 + m.MERVEILLE, 0, 0)
    assert (J[0, m.BOUCL], J[0, m.PIECES], points(loc, J)[1]["merveille"]) == (1, 6, 3)
    m.poser(loc, J, 2, c * 8 + m.MERVEILLE, 0, 0)
    m.encaisser(J, 2, c * 8 + m.MERVEILLE, 0, 0)
    assert J[2, m.PIECES] == 7


def test_babylone_nuit_joue_sept_cartes():
    """Avec l'étage 1, la 7e carte est jouée et non perdue ; sans lui, elle est défaussée."""
    net = nouveau_reseau(8, 8)
    for etages in (0, 1):
        m.graine(4)
        loc, J, G, K = m.nouvelle_partie(np.array([merveille(x) for x in ("Babylone nuit", "Gizeh jour", "Rhodes jour")]))
        J[0, m.ETAGES] = etages
        G[1] = 5
        for s in range(3):
            loc[np.flatnonzero(loc == s)[2:]] = m.PIOCHE
        A = np.array([np.flatnonzero(loc == m.main_de(p, 0, 5, 3))[0] * 8 + m.JETER for p in range(3)])
        z = np.zeros(3, np.int64)
        sept, _ = tour_complet(loc, J, G, K, A, z, z, [GLOUTON] * 3, net)
        assert (sept >= 0) == bool(etages)
        assert not ((loc >= 0) & (loc < 3)).any()


def test_sens_de_passage():
    assert m.main_de(1, 0, 1, 4) == m.main_de(0, 0, 0, 4)  # âge I : vers la gauche (p -> p+1)
    assert m.main_de(3, 1, 1, 4) == m.main_de(0, 1, 0, 4)  # âge II : vers la droite


def etat_recalcule(loc, J, p):
    """Recalcule depuis zéro ce que J tient à jour au fil de l'eau."""
    from septmerveilles.donnees import COULEUR, M_PROD
    mes = [c for c in range(NC) if loc[c] == m.BATIE + p]
    assert np.array_equal(J[p, m.COUL:m.COUL + 7], np.bincount(COULEUR[mes], minlength=7))
    assert np.array_equal(J[p, m.RES:m.RES + 7], PROD[mes].sum(0) + M_PROD[J[p, m.MERV]])


def test_quatre_joueurs():
    # en face = ni voisin de commerce, ni de guerre, ni de guilde
    loc, J, G, K = etat(("Gizeh jour", "Rhodes jour", "Alexandrie jour", "Olympie jour"),
                        (("Puits", "Chambre de commerce", "Presse I"), ("Caserne",), ("Presse I", "Verrerie I", "Palissade"), ("Chantier", "Chantier")[:1]),
                        (9, 3, 3, 3))
    assert m.achat(loc, J, 0, cout("V"), 0)[0] == m.IMPOSSIBLE
    assert m.achat(loc, J, 0, cout("BM"), 0) == (2, 2)
    m.guerre(J, 0)
    assert J[:, m.VICT].tolist() == [0, 1, 1, 0] and J[:, m.DEFAITES].tolist() == [1, 0, 0, 1]
    assert points(loc, J)[1]["commerce"] == 2
    assert m.pieces_carte(J, 0, carte("Bazar")) == 2 and m.pieces_carte(J, 0, carte("Taverne")) == 5
    c = carte("Statue")
    G[:] = 1, 2
    loc[c] = m.main_de(0, 1, 2, 4)
    assert (c * 8 + m.CONSTRUIRE) in actions(loc, J, G, 0)  # chaînage par le Puits


def test_second_exemplaire():
    """On ne construit pas deux fois le même bâtiment ; les deux exemplaires chaînent."""
    loc, J, G, _ = etat(cartes=(("Tour de garde",), (), ()))
    a = carte("Tour de garde")
    loc[JUMELLE[a]] = m.main_de(0, 0, 0, 3)
    J[0, m.RES + 2] = 1
    assert JUMELLE[a] * 8 + m.CONSTRUIRE not in actions(loc, J, G, 0)
    s = JUMELLE[carte("Scriptorium")]
    m.poser_carte(loc, J, 0, s)
    assert m.par_chainage(loc, 0, carte("Bibliothèque"))


def test_partage_des_achats():
    loc, J, G, _ = etat(cartes=((), ("Chantier",), ("Chantier",)))
    c = carte("Palissade")
    loc[c] = 0
    acts = actions(loc, J, G, 0)
    assert acts[c * 8] == (2, 0) and acts[c * 8 + 4] == (0, 2)


@pytest.mark.parametrize("N", [3, 4])
def test_parties_completes(N):
    """300 parties : invariants, achats comparés à la force brute, savoir jamais faux."""
    net = nouveau_reseau(8, 8)
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes, idx, val = np.empty(m.MAX_ACTIONS), np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    m.graine(1)
    rng = np.random.default_rng(0)
    for partie in range(300):
        loc, J, G, K = m.nouvelle_partie(np.full(N, -1))
        assert len(set(J[:, m.MERV] // 2)) == N
        tours = 0
        while True:
            taille = 7 - G[1]
            assert [int((loc == s).sum()) for s in range(N)] == [taille] * N
            A, X, Y = [], [], []
            for p in range(N):
                qui = EXPERT if partie % 2 else HASARD
                i, n = choisir(loc, J, G, K, p, qui, net, 0.0, np.zeros(9), act, pg, pd, notes, idx, val)
                A.append(act[i]), X.append(pg[i]), Y.append(pd[i])
                # honnêteté : une carte crue en main est en main ou partie face cachée
                for c in range(NC):
                    if K[p, c] >= 0:
                        assert loc[c] == K[p, c] or loc[c] in (m.DEFAUSSE, m.SOUS_MERVEILLE)
                k = decrire(loc, J, G, K[p], p, idx, val)
                assert k < MAX_ACTIFS and idx[:k].max() < NF
                if rng.random() < 0.05:
                    c = rng.integers(NC)
                    g, d = m.achat(loc, J, p, COUT[c], 0)
                    assert min(g + d, 1998) == achat_force_brute(loc, J, p, COUT[c])
                if rng.random() < 0.05:
                    L, K2 = m.tirer_monde(loc, J, G, K, p)
                    assert [int((L == s).sum()) for s in range(N)] == [taille] * N
                    moi = m.main_de(p, G[0], G[1], N)
                    assert np.array_equal(L == moi, loc == moi)
                    for q in range(m.BATIE, m.BATIE + N):
                        assert np.array_equal(L == q, loc == q)
                    if G[0] == 2:
                        assert (L[m.PREMIERE_GUILDE:] == m.ABSENTE).sum() == 8 - N
            tour_complet(loc, J, G, K, np.array(A), np.array(X), np.array(Y), [qui] * N, net)
            assert (J[:, m.PIECES] >= 0).all()
            for p in range(N):
                etat_recalcule(loc, J, p)
            tours += 1
            if m.fin_de_tour(loc, J, G, K):
                break
        assert tours == 18
        assert (loc >= m.BATIE).sum() == 21 * N
