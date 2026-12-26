"""Apprentissage par auto-affrontement.

Boucle : l'IA joue des milliers de parties contre elle-même en explorant un peu, puis on
corrige le réseau pour que ses prédictions collent à l'issue des parties.
La cible est la VICTOIRE (1, 0, ou partage), pas le nombre de points. Une sortie annexe
prédit l'écart de points avec le meilleur adversaire : elle aide à apprendre plus vite mais
n'intervient jamais dans le choix d'un coup.
"""
import time

import numpy as np
from numba import njit, prange

from .moteur import nouvelle_partie, parts_de_victoire
from .partie import EXPERT, GLOUTON, HASARD, IA, IA_B, MAX_DECISIONS, derouler, tournoi
from .reseau import NF, nouveau_reseau, sauver


@njit(parallel=True, cache=True)
def generer(n, net, temp, lam, graine):
    """n parties d'IA contre elle-même -> positions X, cibles (victoire, écart)."""
    X = np.zeros((n, 3, MAX_DECISIONS, NF), np.float32)
    Y = np.zeros((n, 3, MAX_DECISIONS, 2), np.float32)
    N = np.zeros((n, 3), np.int64)
    qui = np.full(3, IA)
    for i in prange(n):
        np.random.seed(graine + i)
        loc, J, G, K = nouvelle_partie(-1, -1, -1)
        V = np.zeros((3, MAX_DECISIONS))
        derouler(loc, J, G, K, qui, net, net, temp, -1, 0, X[i], V, N[i])
        w = np.empty(3)
        t = parts_de_victoire(loc, J, w)
        for p in range(3):
            m = max(t[(p + 1) % 3], t[(p + 2) % 3])
            cible = w[p]
            for k in range(N[i, p] - 1, -1, -1):  # TD(lambda) en remontant la partie
                Y[i, p, k, 0], Y[i, p, k, 1] = cible, (t[p] - m) / 15.0
                cible = lam * cible + (1 - lam) / (1 + np.exp(-V[p, k]))
    return X, Y, N


class Adam:
    def __init__(self, net):
        self.net = [x.copy() for x in net]
        self.m = [np.zeros_like(x) for x in net]
        self.v = [np.zeros_like(x) for x in net]
        self.t = 0

    def pas(self, x, y, lr):
        """Un pas de gradient. Perte = entropie croisée (victoire) + 0,1 * erreur² (écart)."""
        W1, b1, W2, b2, W3, b3 = self.net
        h1 = np.maximum(x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        o = h2 @ W3 + b3
        pr = 1 / (1 + np.exp(-o[:, 0]))
        d = np.empty_like(o)
        d[:, 0] = pr - y[:, 0]
        d[:, 1] = 0.2 * (o[:, 1] - y[:, 1])
        d /= len(x)
        g3 = h2.T @ d
        d2 = (d @ W3.T) * (h2 > 0)
        g2 = h1.T @ d2
        d1 = (d2 @ W2.T) * (h1 > 0)
        grads = [x.T @ d1, d1.sum(0), g2, d2.sum(0), g3, d.sum(0)]
        self.t += 1
        c = lr * np.sqrt(1 - 0.999**self.t) / (1 - 0.9**self.t)
        for p, g, m, v in zip(self.net, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= (c * m / (np.sqrt(v) + 1e-8)).astype(np.float32)
        return -np.mean(y[:, 0] * np.log(pr + 1e-7) + (1 - y[:, 0]) * np.log(1 - pr + 1e-7))

    def reseau(self):
        return tuple(np.ascontiguousarray(x) for x in self.net)


def taux(net, adversaire, n, net_b=None, graine=10**7):
    """% de victoires du 1er joueur contre deux copies de l'adversaire, et marge à 95 %."""
    qui = np.array([IA, adversaire, adversaire])
    parts = tournoi(n, qui, net, net_b or net, np.array([-1, -1, -1]), graine)[0][:, 0]
    return 100 * parts.mean(), 196 * parts.std() / np.sqrt(n)


def entrainer(minutes, sortie, net=None, parties=2500, lot=1024, lr=1e-3, journal=print):
    net = net or nouveau_reseau()
    opt, rng = Adam(net), np.random.default_rng(0)
    ancien, debut, it = net, time.time(), 0
    while (av := (time.time() - debut) / (60 * minutes)) < 1:
        # Moins d'exploration et des pas plus fins au fil du temps
        temp = 0.25 * (1 - av) + 0.05
        X, Y, N = generer(parties, opt.reseau(), temp, 0.8, 10**8 + it * parties)
        garde = np.arange(MAX_DECISIONS)[None, None, :] < N[:, :, None]
        ou = np.argwhere(garde)
        rng.shuffle(ou)
        pertes = []
        for k in range(0, len(ou) - lot + 1, lot):
            i, p, t = ou[k:k + lot].T
            pertes.append(opt.pas(X[i, p, t], Y[i, p, t], lr * (1 - 0.95 * av)))
        it += 1
        if it % 25 == 0:
            net = opt.reseau()
            sauver(sortie, net)
            e, _ = taux(net, EXPERT, 3000)
            a, _ = taux(net, IA_B, 3000, ancien)
            journal(f"{(time.time() - debut) / 60:5.1f} min  {it * parties:>8} parties  "
                    f"perte {np.mean(pertes):.4f}  contre 2 experts {e:.1f} %  "
                    f"contre 2 versions précédentes {a:.1f} %", flush=True)
            ancien = net
    net = opt.reseau()
    sauver(sortie, net)
    return net


def bilan(net, n=20000):
    return {nom: taux(net, adv, n) for nom, adv in
            (("hasard", HASARD), ("glouton", GLOUTON), ("expert", EXPERT))}
