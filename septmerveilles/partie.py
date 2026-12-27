"""Joueurs automatiques et déroulement des parties."""
import numpy as np
from numba import njit, prange

from .donnees import BOUCLIERS, BRUN, COULEUR, GRIS, JAUNE, NC, ROUGE, VERT
from .moteur import (
    BOUCL, COUL, DEFAUSSE, JETER, MAX_ACTIONS, MERV, MERVEILLE, PIECES, actions_legales,
    deja_construite, encaisser, fin_de_tour, joue_double, jouer_septieme, jouer_tour,
    nouvelle_partie, parts_de_victoire, pieces_carte, poser, poser_carte, score, tirer_monde,
)
from .reseau import MAX_ACTIFS, apres_coup, decrire, evaluer

HASARD, GLOUTON, EXPERT, IA, IA_B = range(5)
NOMS_JOUEURS = ["hasard", "glouton", "expert", "ia", "ia_b"]
MAX_DECISIONS = 21  # 18 tours + au plus 3 choix en plus (Babylone ou Halicarnasse)

# Style d'un joueur : bonus ajouté à la note (en logit) de chaque sorte de coup.
# Colonnes : brun, gris, bleu, jaune, rouge, vert, violet, étage de merveille, défausser
NB_BIAIS = 9
STYLES = {
    "equilibre": [0, 0, 0, 0, 0, 0, 0, 0, 0],
    "science": [0, 0.3, -0.3, 0, -0.5, 1.5, 0, -0.2, 0],
    "militaire": [0, 0, -0.2, 0, 1.5, -0.4, 0, 0, 0],
    "civil": [0, 0, 1.2, 0, -0.5, -0.4, 0.3, 0, 0],
    "merveille": [0.3, 0, 0, 0, 0, 0, 0, 1.5, 0],
    "commerce": [0.2, 0.2, 0, 1.2, -0.3, -0.3, 0, 0, 0],
}
# Part de hasard : 0 = joue toujours le coup qu'il croit le meilleur
NIVEAUX = {"fort": 0.05, "moyen": 0.3, "debutant": 0.8}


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
    c, mode, age, N = a // 8, a % 4, G[0], len(J)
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
            # valeur des guerres que ces boucliers font basculer
            for v in ((p + 1) % N, (p + N - 1) % N):
                x, y = J[p, BOUCL], J[v, BOUCL]
                if x <= y and x + BOUCLIERS[c] >= y:
                    note += (2 * age + 1) * (0.5 if x + BOUCLIERS[c] == y or x == y else 1.0) + 0.5
    return note + 0.01 * np.random.random()


@njit(cache=True)
def _tirer(notes, n, temp):
    """Meilleure note, ou tirage softmax si temp > 0."""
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
def choisir(loc, J, G, K, p, qui, net, temp, biais, act, pg, pd, notes, idx, val):
    """Indice du coup choisi par p et nombre de coups. notes[] = note de chaque coup, style
    compris."""
    n = actions_legales(loc, J, G, p, act, pg, pd)
    for i in range(n):
        if qui == HASARD:
            notes[i] = np.random.random()
        elif qui == GLOUTON or qui == EXPERT:
            notes[i] = note_simple(loc, J, G, p, act[i], pg[i], pd[i], qui == EXPERT)
        else:
            k = apres_coup(loc, J, G, K, p, act[i], pg[i], pd[i], idx, val)
            mode = act[i] % 4
            sorte = 7 if mode == MERVEILLE else 8 if mode == JETER else COULEUR[act[i] // 8]
            notes[i] = evaluer(net, idx, val, k) + biais[sorte]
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
    return mieux


@njit(cache=True)
def _enregistrer(loc, J, G, Kp, p, net, idx, val, X, V, nd):
    """Note la position (déjà jouée) pour l'entraînement."""
    k = decrire(loc, J, G, Kp, p, idx, val)
    for j in range(k):
        X[p, nd[p], idx[j]] += val[j]
    V[p, nd[p]] = evaluer(net, idx, val, k)
    nd[p] += 1


@njit(cache=True)
def resoudre_tour(loc, J, G, K, A, PG, PD, qui, netA, netB, temp, biais, X, V, nd):
    """Joue les coups choisis, puis la 7e carte de Babylone et la défausse d'Halicarnasse.

    X vide = pas d'enregistrement ; sinon nd[p] < 0 = ne pas enregistrer ce joueur.
    Renvoie (action de la 7e carte ou -1, carte récupérée ou -1)."""
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    septieme = carte = -1
    r = jouer_tour(loc, J, G, K, A, PG, PD)
    p = joue_double(J, G)
    if p >= 0:
        act = np.empty(MAX_ACTIONS, np.int64)
        pg, pd = np.empty(MAX_ACTIONS, np.int64), np.empty(MAX_ACTIONS, np.int64)
        notes = np.empty(MAX_ACTIONS, np.float64)
        net = netB if qui[p] == IA_B else netA
        i, _ = choisir(loc, J, G, K, p, qui[p], net, temp[p], biais[p], act, pg, pd, notes,
                       idx, val)
        septieme = act[i]
        jouer_septieme(loc, J, K, p, act[i], pg[i], pd[i])
        if X.shape[0] > 0 and nd[p] >= 0:
            _enregistrer(loc, J, G, K[p], p, net, idx, val, X, V, nd)
    if r >= 0:
        net = netB if qui[r] == IA_B else netA
        carte = recuperer(loc, J, G, K, r, qui[r], net, idx, val)
        if X.shape[0] > 0 and carte >= 0 and nd[r] >= 0:
            _enregistrer(loc, J, G, K[r], r, net, idx, val, X, V, nd)
    return septieme, carte


@njit(cache=True)
def derouler(loc, J, G, K, qui, netA, netB, temp, biais, jf, coup, X, V, nd):
    """Joue jusqu'à la fin (modifie l'état).

    temp[N], biais[N, 9] : part de hasard et style de chaque joueur.
    jf, coup : premier coup imposé au joueur jf (-1 : aucun)."""
    N = len(J)
    act = np.empty(MAX_ACTIONS, np.int64)
    pg, pd = np.empty(MAX_ACTIONS, np.int64), np.empty(MAX_ACTIONS, np.int64)
    notes = np.empty(MAX_ACTIONS, np.float64)
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    A, PG, PD = np.empty(N, np.int64), np.empty(N, np.int64), np.empty(N, np.int64)
    while True:
        for p in range(N):
            net = netB if qui[p] == IA_B else netA
            if p == jf:
                n = actions_legales(loc, J, G, p, act, pg, pd)
                i = -1
                for k in range(n):
                    if act[k] == coup:
                        i = k
                assert i >= 0
            else:
                i, n = choisir(loc, J, G, K, p, qui[p], net, temp[p], biais[p], act, pg, pd,
                               notes, idx, val)
            A[p], PG[p], PD[p] = act[i], pg[i], pd[i]
            if X.shape[0] > 0 and nd[p] >= 0:
                k = apres_coup(loc, J, G, K, p, A[p], PG[p], PD[p], idx, val)
                for j in range(k):
                    X[p, nd[p], idx[j]] += val[j]
                V[p, nd[p]] = notes[i]  # les joueurs enregistrés n'ont pas de style
                nd[p] += 1
        jf = -1
        resoudre_tour(loc, J, G, K, A, PG, PD, qui, netA, netB, temp, biais, X, V, nd)
        if fin_de_tour(loc, J, G, K):
            return


def tour_complet(loc, J, G, K, A, PG, PD, qui, net, temp=None, biais=None):
    """resoudre_tour pour une partie menée depuis Python, sans enregistrement."""
    n = len(J)
    return resoudre_tour(loc, J, G, K, A, PG, PD, np.asarray(qui), net, net,
                         np.zeros(n) if temp is None else temp,
                         np.zeros((n, NB_BIAIS)) if biais is None else biais,
                         np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(n, np.int64))


@njit(parallel=True, cache=True)
def tournoi(n, qui, netA, netB, merv, graine, temp, biais):
    """n parties à len(qui) joueurs. La place de chaque joueur tourne à chaque partie.

    Renvoie parts de victoire, scores, merveilles et détail des points, par joueur."""
    N = len(qui)
    parts = np.zeros((n, N))
    total = np.zeros((n, N), np.int64)
    merveilles = np.zeros((n, N), np.int64)
    detail = np.zeros((n, N, 7), np.int64)
    vide, V0, nd0 = np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(N, np.int64)
    for i in prange(n):
        np.random.seed(graine + i)
        ici = (np.arange(N) - i) % N  # ici[s] = joueur assis à la place s
        loc, J, G, K = nouvelle_partie(merv[ici])
        derouler(loc, J, G, K, qui[ici], netA, netB, temp[ici], biais[ici], -1, 0, vide, V0, nd0)
        w = np.empty(N)
        t = parts_de_victoire(loc, J, w)
        for s in range(N):
            p = ici[s]
            parts[i, p], total[i, p], merveilles[i, p] = w[s], t[s], J[s, MERV]
            score(loc, J, s, detail[i, p])
    return parts, total, merveilles, detail


@njit(parallel=True, cache=True)
def simuler_coups(loc, J, G, K, p, coups, net, nb, graine, qui, temp, biais):
    """Le cœur du conseiller. On fige la partie, on joue chaque coup nb fois jusqu'au bout.

    À chaque essai i on retire au sort les cartes inconnues. Le même tirage i sert à tous
    les coups : les écarts entre coups sont ainsi mesurés dans les mêmes mondes.
    qui, temp, biais : comment jouent les autres (et p après ce coup)."""
    m, N = len(coups), len(J)
    gain = np.zeros((m, nb))
    marge = np.zeros((m, nb))
    vide, V0, nd0 = np.zeros((0, 0, 0), np.float32), np.zeros((0, 0)), np.zeros(N, np.int64)
    for x in prange(m * nb):
        k, i = x % m, x // m
        np.random.seed(graine + i)
        L, K2 = tirer_monde(loc, J, G, K, p)
        J2, G2 = J.copy(), G.copy()
        derouler(L, J2, G2, K2, qui, net, net, temp, biais, p, coups[k], vide, V0, nd0)
        w = np.empty(N)
        t = parts_de_victoire(L, J2, w)
        gain[k, i] = w[p]
        t0, t[p] = t[p], -10**6
        marge[k, i] = t0 - t.max()
    return gain, marge
