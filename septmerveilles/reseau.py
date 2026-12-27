"""Ce que voit l'IA, et le réseau qui estime P(victoire).

Le réseau note la position APRÈS un coup (« afterstate ») : on joue le coup sur une copie
de l'état, on décrit le résultat, et le réseau répond « voici ta chance de gagner ».
"""
import numpy as np
from numba import njit

from .donnees import NC, NM
from .moteur import (
    BOUCL, COUL, DEFAITES, ETAGES, JOKER, MERV, PIECES, RES, SCI, VICT, encaisser,
    main_de, poser, score,
)

PAR_JOUEUR = NC + NM + 5 + 34
NF = 3 * PAR_JOUEUR + 3 * NC + 18 + 6
MAX_ACTIFS = 400


@njit(cache=True)
def decrire(loc, J, G, Kp, p, idx, val):
    """Description creuse de la position vue par p : renvoie le nombre d'entrées non nulles.

    Kp = ce que p sait des mains ; aucune information cachée n'entre ici."""
    n = 0
    s = np.empty(7, np.int64)
    total = np.empty(3, np.int64)
    for k in range(3):  # moi, voisin de gauche, voisin de droite
        q = (p + k) % 3
        b = k * PAR_JOUEUR
        for c in range(NC):
            if loc[c] == 3 + q:
                idx[n], val[n] = b + c, 1.0
                n += 1
        b += NC
        idx[n], val[n] = b + J[q, MERV], 1.0
        n += 1
        b += NM
        idx[n], val[n] = b + J[q, ETAGES], 1.0
        n += 1
        b += 5
        total[k] = score(loc, J, q, s)
        for i in range(7):
            idx[n + i], val[n + i] = b + i, s[i] / 10.0
        for i in range(7):
            idx[n + 7 + i], val[n + 7 + i] = b + 7 + i, J[q, COUL + i] / 4.0
        for i in range(7):
            idx[n + 14 + i], val[n + 14 + i] = b + 14 + i, J[q, RES + i] / 2.0
        for i in range(4):  # compas, rouage, tablette, joker
            idx[n + 21 + i], val[n + 21 + i] = b + 21 + i, J[q, SCI + i] / 2.0
        n += 25
        b += 25
        autres = (min(J[q, PIECES], 12) / 6.0, J[q, PIECES] / 15.0, J[q, BOUCL] / 5.0,
                  J[q, VICT] / 9.0, J[q, DEFAITES] / 3.0, total[k] / 30.0,
                  1.0 if J[q, PIECES] < 2 else 0.0,
                  min(J[q, SCI], J[q, SCI + 1], J[q, SCI + 2]) / 1.0,
                  J[q, JOKER] / 1.0)
        for i in range(9):
            idx[n], val[n] = b + i, autres[i]
            n += 1
    b = 3 * PAR_JOUEUR
    # Mains telles que p les connaît. Une carte partie face cachée depuis qu'il l'a vue y figure
    # encore : p ne peut pas le savoir.
    for c in range(NC):
        if Kp[c] >= 0:
            for k in range(3):
                if main_de((p + k) % 3, G[0], G[1] + 1) == Kp[c]:
                    idx[n], val[n] = b + k * NC + c, 1.0
                    n += 1
    b += 3 * NC
    idx[n], val[n] = b + 6 * G[0] + G[1], 1.0
    n += 1
    b += 18
    for k in range(2):
        v = (p + 1 + k) % 3
        db = J[p, BOUCL] - J[v, BOUCL]
        idx[n], val[n] = b + 3 * k, 1.0 if db > 0 else (-1.0 if db < 0 else 0.0)
        idx[n + 1], val[n + 1] = b + 3 * k + 1, db / 4.0
        idx[n + 2], val[n + 2] = b + 3 * k + 2, (total[0] - total[1 + k]) / 15.0
        n += 3
    return n


def nouveau_reseau(h1=128, h2=64, graine=0):
    r = np.random.default_rng(graine)
    f = np.float32
    return (
        (r.normal(size=(NF, h1)) * 0.1).astype(f), np.zeros(h1, f),
        (r.normal(size=(h1, h2)) * np.sqrt(2 / h1)).astype(f), np.zeros(h2, f),
        (r.normal(size=(h2, 2)) * 0.01).astype(f), np.array([-0.69, 0.0], f),
    )


def sauver(chemin, net):
    np.savez_compressed(chemin, **{f"p{i}": x.astype(np.float16) for i, x in enumerate(net)})


def charger(chemin):
    d = np.load(chemin)
    net = tuple(np.ascontiguousarray(d[f"p{i}"].astype(np.float32)) for i in range(6))
    if net[0].shape[0] != NF:
        raise ValueError(f"{chemin} a été entraîné avec une autre description du jeu")
    return net


@njit(cache=True, fastmath=True)
def evaluer(net, idx, val, n):
    """Renvoie le logit de P(victoire)."""
    W1, b1, W2, b2, W3, b3 = net
    h = b1.copy()
    for i in range(n):
        v, ligne = val[i], W1[idx[i]]
        for j in range(h.size):
            h[j] += v * ligne[j]
    h2 = b2.copy()
    for i in range(h.size):
        if h[i] > 0:
            v, ligne = h[i], W2[i]
            for j in range(h2.size):
                h2[j] += v * ligne[j]
    y = b3[0]
    for j in range(h2.size):
        if h2[j] > 0:
            y += h2[j] * W3[j, 0]
    return y


@njit(cache=True)
def apres_coup(loc, J, G, K, p, a, g, d, idx, val):
    """Décrit la position après le coup a de p, les adversaires n'ayant pas encore joué."""
    L, J2, Kp = loc.copy(), J.copy(), K[p].copy()
    poser(L, J2, p, a, g, d)
    encaisser(J2, p, a, g, d)
    Kp[a // 4] = -2
    return decrire(L, J2, G, Kp, p, idx, val)
