"""Joueurs automatiques et déroulement des parties."""
import numpy as np
from numba import njit, prange

from .donnees import (
    BOUCLIERS, BRUN, COULEUR, GRIS, JAUNE, NC, ROUGE, VERT,
)
from .moteur import (
    BOUCL, COUL, DEFAUSSE, JETER, MAX_ACTIONS, MERV, MERVEILLE, PIECES,
    actions_legales, deja_construite, encaisser, fin_de_tour, joue_double, jouer_septieme, jouer_tour, nouvelle_partie,
    parts_de_victoire, pieces_carte, poser, poser_carte, score, tirer_monde,
)
from .reseau import MAX_ACTIFS, apres_coup, decrire, evaluer

HASARD, GLOUTON, EXPERT, IA, IA_B = range(5)
NOMS_JOUEURS = ["hasard", "glouton", "expert", "ia", "ia_b"]
MAX_DECISIONS = 21  # 18 tours + au plus 3 choix en plus (Babylone ou Halicarnasse)


@njit(cache=True)
def note_simple(loc, J, G, p, a, g, d, expert):
    """glouton : points gagnés tout de suite. expert : règles écrites à la main."""
    s = np.empty(7, np.int64)
    L, J2 = loc.copy(), J.copy()
    avant = score(L, J2, p, s)
    poser(L, J2, p, a, g, d)
    encaisser(J2, p, a, g, d)
    note = float(score(L, J2, p, s) - avant)
    if not expert:
        return note + 0.01 * np.random.random()
    c, mode, age = a // 4, a % 4, G[0]
    note += 0.12 * (J2[p, PIECES] - J[p, PIECES]) - 0.15 * (g + d)
    if mode == MERVEILLE:
        note += 1.5
    elif mode != JETER:
        coul = COULEUR[c]
        if coul == BRUN:
            note += (4.0, 3.0, 0.0)[age] - 0.8 * J[p, COUL + BRUN]
        elif coul == GRIS:
            note += (3.5, 2.5, 0.0)[age]
        elif coul == JAUNE:
            note += (2.0, 2.0, 0.0)[age]
        elif coul == VERT:
            note += (2.5, 2.5, 0.0)[age] + 0.6 * J[p, COUL + VERT]
        elif coul == ROUGE:
            # valeur des guerres que ces boucliers font basculer, atténuée par le temps
            for v in ((p + 1) % 3, (p + 2) % 3):
                x, y = J[p, BOUCL], J[v, BOUCL]
                if x <= y and x + BOUCLIERS[c] >= y:
                    note += (2 * age + 1) * (0.5 if x + BOUCLIERS[c] == y or x == y else 1.0) + 0.5
    return note + 0.01 * np.random.random()


@njit(cache=True)
def _tirer(notes, n, temp):
    """Meilleure note, ou tirage softmax si temp > 0 (exploration)."""
    m = 0
    for i in range(1, n):
        if notes[i] > notes[m]:
            m = i
    if temp <= 0:
        return m
    tot = 0.0
    for i in range(n):
        tot += np.exp((notes[i] - notes[m]) / temp)
    x = np.random.random() * tot
    for i in range(n):
        x -= np.exp((notes[i] - notes[m]) / temp)
        if x <= 0:
            return i
    return m


@njit(cache=True)
def choisir(loc, J, G, K, p, qui, net, temp, act, pg, pd, notes, idx, val):
    """Indice du coup choisi par p. notes[] reçoit la note de chaque coup."""
    n = actions_legales(loc, J, G, p, act, pg, pd)
    for i in range(n):
        if qui == HASARD:
            notes[i] = np.random.random()
        elif qui == GLOUTON or qui == EXPERT:
            notes[i] = note_simple(loc, J, G, p, act[i], pg[i], pd[i], qui == EXPERT)
        else:
            k = apres_coup(loc, J, G, K, p, act[i], pg[i], pd[i], idx, val)
            notes[i] = evaluer(net, idx, val, k)
    return _tirer(notes, n, temp if qui >= IA else 0.0), n


@njit(cache=True)
def recuperer(loc, J, G, K, p, qui, net, idx, val):
    """Halicarnasse : construire gratuitement une carte de la défausse."""
    mieux, note = -1, -1e18
    s = np.empty(7, np.int64)
    for c in range(NC):
        if loc[c] != DEFAUSSE or deja_construite(loc, p, c):
            continue
        if qui == HASARD:
            x = np.random.random()
        else:
            L, J2 = loc.copy(), J.copy()
            poser_carte(L, J2, p, c)
            J2[p, PIECES] += pieces_carte(J2, p, c)
            if qui >= IA:
                x = evaluer(net, idx, val, decrire(L, J2, G, K[p], p, idx, val))
            else:
                x = float(score(L, J2, p, s))
        if x > note:
            mieux, note = c, x
    if mieux >= 0:
        poser_carte(loc, J, p, mieux)
        J[p, PIECES] += pieces_carte(J, p, mieux)
        K[:, mieux] = -2
    return mieux, note


@njit(cache=True)
def resoudre_tour(loc, J, G, K, A, PG, PD, qui, netA, netB, temp, X, V, nd):
    """Joue les trois coups choisis, puis la 7e carte de Babylone et la défausse d'Halicarnasse.

    Renvoie (action de la 7e carte ou -1, carte récupérée ou -1)."""
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    septieme = carte = -1
    r = jouer_tour(loc, J, G, K, A, PG, PD)
    p = joue_double(J, G)
    if p >= 0:
        act = np.empty(MAX_ACTIONS, np.int64)
        pg, pd = np.empty(MAX_ACTIONS, np.int64), np.empty(MAX_ACTIONS, np.int64)
        notes = np.empty(MAX_ACTIONS, np.float64)
        i, _ = choisir(loc, J, G, K, p, qui[p], netB if qui[p] == IA_B else netA, temp,
                       act, pg, pd, notes, idx, val)
        septieme = act[i]
        jouer_septieme(loc, J, K, p, act[i], pg[i], pd[i])
        if X.shape[0] > 0:
            noter_position(loc, J, G, K, p, notes[i], idx, val, X, V, nd)
    if r >= 0:
        carte, note = recuperer(loc, J, G, K, r, qui[r], netB if qui[r] == IA_B else netA,
                                idx, val)
        if X.shape[0] > 0 and carte >= 0:
            noter_position(loc, J, G, K, r, note, idx, val, X, V, nd)
    return septieme, carte


@njit(cache=True)
def noter_position(loc, J, G, K, p, note, idx, val, X, V, nd):
    k = decrire(loc, J, G, K[p], p, idx, val)
    for j in range(k):
        X[p, nd[p], idx[j]] = val[j]
    V[p, nd[p]] = note
    nd[p] += 1


@njit(cache=True)
def derouler(loc, J, G, K, qui, netA, netB, temp, jf, coup, X, V, nd):
    """Joue jusqu'à la fin (modifie l'état). Renvoie les totaux ; parts via parts_de_victoire.

    jf, coup : premier coup imposé au joueur jf (-1 : aucun).
    X, V, nd : si X n'est pas vide, on y note les positions choisies (entraînement)."""
    act = np.empty(MAX_ACTIONS, np.int64)
    pg, pd = np.empty(MAX_ACTIONS, np.int64), np.empty(MAX_ACTIONS, np.int64)
    notes = np.empty(MAX_ACTIONS, np.float64)
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    A, PG, PD = np.empty(3, np.int64), np.empty(3, np.int64), np.empty(3, np.int64)
    while True:
        for p in range(3):
            net = netB if qui[p] == IA_B else netA
            if p == jf:
                n = actions_legales(loc, J, G, p, act, pg, pd)
                i = -1
                for k in range(n):
                    if act[k] == coup:
                        i = k
                assert i >= 0
            else:
                i, n = choisir(loc, J, G, K, p, qui[p], net, temp, act, pg, pd, notes, idx, val)
            A[p], PG[p], PD[p] = act[i], pg[i], pd[i]
            if X.shape[0] > 0:
                k = apres_coup(loc, J, G, K, p, A[p], PG[p], PD[p], idx, val)
                for j in range(k):
                    X[p, nd[p], idx[j]] = val[j]
                V[p, nd[p]] = notes[i]
                nd[p] += 1
        jf = -1
        resoudre_tour(loc, J, G, K, A, PG, PD, qui, netA, netB, temp, X, V, nd)
        if fin_de_tour(loc, J, G, K):
            return


def tour_complet(loc, J, G, K, A, PG, PD, qui, net):
    """resoudre_tour pour une partie menée depuis Python, sans enregistrement."""
    return resoudre_tour(loc, J, G, K, A, PG, PD, np.asarray(qui), net, net, 0.0,
                         np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(3, np.int64))


@njit(parallel=True, cache=True)
def tournoi(n, qui, netA, netB, merv, graine):
    """n parties. La place de chaque joueur tourne à chaque partie.

    Renvoie parts de victoire, scores, merveilles et détail des points, par joueur."""
    parts = np.zeros((n, 3))
    total = np.zeros((n, 3), np.int64)
    merveilles = np.zeros((n, 3), np.int64)
    detail = np.zeros((n, 3, 7), np.int64)
    vide, V0, nd0 = np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(3, np.int64)
    for i in prange(n):
        np.random.seed(graine + i)
        loc, J, G, K = nouvelle_partie(merv[0], merv[1], merv[2])
        q = np.empty(3, np.int64)
        for p in range(3):
            q[(p + i) % 3] = qui[p]
        derouler(loc, J, G, K, q, netA, netB, 0.0, -1, 0, vide, V0, nd0)
        w = np.empty(3)
        t = parts_de_victoire(loc, J, w)
        for p in range(3):
            s = (p + i) % 3
            parts[i, p], total[i, p], merveilles[i, p] = w[s], t[s], J[s, MERV]
            score(loc, J, s, detail[i, p])
    return parts, total, merveilles, detail


@njit(parallel=True, cache=True)
def simuler_coups(loc, J, G, K, p, coups, net, nb, temp, graine):
    """Le cœur du conseiller. On fige la partie, on joue chaque coup nb fois jusqu'au bout.

    À chaque essai i on retire au sort les cartes inconnues. Le même tirage i sert à tous
    les coups : les écarts entre coups sont ainsi mesurés dans les mêmes mondes."""
    m = len(coups)
    gain = np.zeros((m, nb))
    marge = np.zeros((m, nb))
    qui = np.full(3, IA)
    vide, V0, nd0 = np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(3, np.int64)
    for x in prange(m * nb):
        k, i = x % m, x // m
        np.random.seed(graine + i)
        L, K2 = tirer_monde(loc, J, G, K, p)
        J2, G2 = J.copy(), G.copy()
        derouler(L, J2, G2, K2, qui, net, net, temp, p, coups[k], vide, V0, nd0)
        w = np.empty(3)
        t = parts_de_victoire(L, J2, w)
        gain[k, i] = w[p]
        marge[k, i] = t[p] - max(t[(p + 1) % 3], t[(p + 2) % 3])
    return gain, marge
