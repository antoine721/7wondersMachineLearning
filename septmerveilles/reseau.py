"""Ce que voit l'IA, et le réseau qui estime P(victoire).

Le réseau note la position APRÈS un coup (« afterstate ») : on joue le coup sur une copie
de l'état, on décrit le résultat, et le réseau répond « voici ta chance de gagner ».
"""
import numpy as np
from numba import njit

from .donnees import (
    AGE_DE, COUT, COUT_PIECES, M_COUT, M_ETAGES, NC, NM, NN, NOM_ID, SANS_COUT,
)
from .moteur import (
    BOUCL, COUL, DEFAITES, ETAGES, JOKER, MERV, PIECES, RES, SCI, VICT, achat, batie,
    deja_construite, encaisser, main_de, par_chainage, poser, score,
)

# Quatre places vues de p : moi, voisin de gauche, voisin de droite, en face (vide à 3 joueurs)
PLACES = 4
PAR_JOUEUR = NN + NM + 5 + 38
NF = PLACES * PAR_JOUEUR + PLACES * NN + 3 * NN + 18 + 2 * 2 + 3 * 2 + 3
MAX_ACTIFS = 500


@njit(cache=True)
def joueur_en_place(p, k, N):
    return (p, (p + 1) % N, (p + N - 1) % N, (p + 2) % N)[k]


@njit(cache=True)
def peut_batir(loc, J, q, c):
    """q peut-il construire c avec ses ressources, ses pièces et ses voisins actuels ?"""
    if deja_construite(loc, q, c):
        return False
    if SANS_COUT[c] or par_chainage(loc, q, c):
        return True
    g, d = achat(loc, J, q, COUT[c], 0)
    return g + d + COUT_PIECES[c] <= J[q, PIECES]


@njit(cache=True)
def decrire(loc, J, G, Kp, p, idx, val):
    """Description creuse de la position vue par p : renvoie le nombre d'entrées non nulles.

    Kp = ce que p sait des mains ; aucune information cachée n'entre ici. Un même idx peut
    revenir (deux exemplaires d'une carte) : les valeurs s'additionnent."""
    n = 0
    N = len(J)
    s = np.empty(7, np.int64)
    projet = np.zeros(PLACES)
    for k in range(N):
        q = joueur_en_place(p, k, N)
        b = k * PAR_JOUEUR
        for c in range(NC):
            if loc[c] == 10 + q:
                idx[n], val[n] = b + NOM_ID[c], 1.0
                n += 1
        b += NN
        w, e = J[q, MERV], J[q, ETAGES]
        idx[n], val[n] = b + w, 1.0
        b += NM
        idx[n + 1], val[n + 1] = b + e, 1.0
        n += 2
        b += 5
        total = score(loc, J, q, s)
        guerre = 0  # points de guerre si l'âge finissait maintenant
        for v in ((q + 1) % N, (q + N - 1) % N):
            if J[q, BOUCL] > J[v, BOUCL]:
                guerre += 2 * G[0] + 1
            elif J[q, BOUCL] < J[v, BOUCL]:
                guerre -= 1
        projet[k] = total + guerre
        for i in range(7):
            idx[n + i], val[n + i] = b + i, s[i] / 10.0
            idx[n + 7 + i], val[n + 7 + i] = b + 7 + i, J[q, COUL + i] / 4.0
            idx[n + 14 + i], val[n + 14 + i] = b + 14 + i, J[q, RES + i] / 2.0
        for i in range(4):  # compas, rouage, tablette, joker
            idx[n + 21 + i], val[n + 21 + i] = b + 21 + i, J[q, SCI + i] / 2.0
        n += 25
        b += 25
        paye = 99
        if e < M_ETAGES[w]:
            g, d = achat(loc, J, q, M_COUT[w, e], 0)
            paye = g + d
        autres = (min(J[q, PIECES], 12) / 6.0, J[q, PIECES] / 15.0, J[q, BOUCL] / 5.0,
                  J[q, VICT] / 9.0, J[q, DEFAITES] / 3.0, total / 30.0,
                  1.0 if J[q, PIECES] < 2 else 0.0,
                  min(J[q, SCI], J[q, SCI + 1], J[q, SCI + 2]) / 1.0,
                  J[q, JOKER] / 1.0, guerre / 10.0, projet[k] / 30.0,
                  1.0 if paye <= J[q, PIECES] else 0.0, min(paye, 12) / 6.0)
        for i in range(13):
            idx[n], val[n] = b + i, autres[i]
            n += 1
    b = PLACES * PAR_JOUEUR
    if G[1] < 5:  # au dernier tour, les mains ne comptent plus
        # Mains telles que p les connaît, rangées par futur tenant. Une carte partie face cachée
        # depuis qu'il l'a vue y figure encore : p ne peut pas le savoir.
        passee = main_de(p, G[0], G[1], N)
        for c in range(NC):
            if AGE_DE[c] != G[0]:
                continue
            nom = NOM_ID[c]
            if Kp[c] >= 0:
                for k in range(N):
                    q = joueur_en_place(p, k, N)
                    if main_de(q, G[0], G[1] + 1, N) != Kp[c]:
                        continue
                    idx[n], val[n] = b + k * NN + nom, 1.0
                    n += 1
                    # Ce que je recevrai et pourrai bâtir ; ce que je donne et qu'on bâtira
                    if k == 0 and peut_batir(loc, J, p, c):
                        idx[n], val[n] = b + 4 * NN + nom, 1.0
                        n += 1
                    elif k > 0 and Kp[c] == passee and peut_batir(loc, J, q, c):
                        idx[n], val[n] = b + 5 * NN + nom, 1.0
                        n += 1
            elif Kp[c] == -2 and not batie(loc[c]):
                idx[n], val[n] = b + 6 * NN + nom, 1.0  # sortie du jeu, et p le sait
                n += 1
    b += 7 * NN
    idx[n], val[n] = b + 6 * G[0] + G[1], 1.0
    n += 1
    b += 18
    for k in range(2):
        db = J[p, BOUCL] - J[joueur_en_place(p, k + 1, N), BOUCL]
        idx[n], val[n] = b + 2 * k, 1.0 if db > 0 else (-1.0 if db < 0 else 0.0)
        idx[n + 1], val[n + 1] = b + 2 * k + 1, db / 4.0
        n += 2
    b += 4
    mieux = -1e9
    for k in range(1, N):
        ecart = (projet[0] - projet[k]) / 15.0
        mieux = max(mieux, projet[k])
        idx[n], val[n] = b + 2 * k - 2, ecart
        idx[n + 1], val[n + 1] = b + 2 * k - 1, ecart * (6 * G[0] + G[1]) / 17.0
        n += 2
    b += 6
    ecart = (projet[0] - mieux) / 15.0  # ce qui décide de la victoire
    idx[n], val[n] = b, ecart
    idx[n + 1], val[n + 1] = b + 1, ecart * (6 * G[0] + G[1]) / 17.0
    idx[n + 2], val[n + 2] = b + 2, 1.0 if ecart > 0 else 0.0
    return n + 3


def nouveau_reseau(h1=160, h2=64, graine=0):
    r = np.random.default_rng(graine)
    f = np.float32
    return (
        (r.normal(size=(NF, h1)) * 0.1).astype(f), np.zeros(h1, f),
        (r.normal(size=(h1, h2)) * np.sqrt(2 / h1)).astype(f), np.zeros(h2, f),
        (r.normal(size=(h2, 2)) * 0.01).astype(f), np.array([-1.1, 0.0], f),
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
    Kp[a // 8] = -2
    return decrire(L, J2, G, Kp, p, idx, val)
