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
from .partie import (
    EXPERT, GLOUTON, HASARD, IA, IA_B, MAX_DECISIONS, NB_BIAIS, STYLES, derouler, tournoi,
)
from .reseau import NF, nouveau_reseau, sauver


@njit(parallel=True, cache=True)
def generer(n, N, net, temp0, lam, graine):
    """n parties à N joueurs -> positions X, cibles (victoire, écart).

    À une table, tout le monde ne joue pas comme l'IA. Une partie sur deux oppose donc l'IA à
    des joueurs au style et au niveau tirés au sort, et à des bots. On n'apprend que des
    décisions de l'IA normale."""
    X = np.zeros((n, N, MAX_DECISIONS, NF), np.float32)
    Y = np.zeros((n, N, MAX_DECISIONS, 2), np.float32)
    D = np.zeros((n, N), np.int64)
    for i in prange(n):
        np.random.seed(graine + i)
        loc, J, G, K = nouvelle_partie(np.full(N, -1))
        qui, temp, biais = np.full(N, IA), np.full(N, temp0), np.zeros((N, NB_BIAIS))
        if i % 2:
            eleve = np.random.randint(N)
            for p in range(N):
                x = np.random.random()
                if p == eleve or x < 0.2:
                    continue
                D[i, p] = -1
                if x < 0.35:
                    qui[p] = EXPERT if x < 0.3 else GLOUTON
                else:
                    temp[p] = np.random.uniform(0.05, 0.8)
                    for k in range(NB_BIAIS):
                        biais[p, k] = np.random.normal() * 0.5
                    biais[p, np.random.randint(8)] += np.random.uniform(0.0, 1.5)
        V = np.zeros((N, MAX_DECISIONS))
        derouler(loc, J, G, K, qui, net, net, temp, biais, -1, 0, X[i], V, D[i])
        w = np.empty(N)
        t = parts_de_victoire(loc, J, w)
        for p in range(N):
            m = -10**6
            for q in range(N):
                if q != p:
                    m = max(m, t[q])
            cible = w[p]
            for k in range(D[i, p] - 1, -1, -1):  # TD(lambda) en remontant la partie
                Y[i, p, k, 0], Y[i, p, k, 1] = cible, (t[p] - m) / 15.0
                cible = lam * cible + (1 - lam) / (1 + np.exp(-V[p, k]))
    return X, Y, D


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


def taux(net, adversaire, n, N=4, net_b=None, graine=10**7, temp=0.0, style=None):
    """% de victoires d'une IA contre N-1 copies de l'adversaire, et marge à 95 %."""
    qui = np.array([IA] + [adversaire] * (N - 1))
    temps, biais = np.full(N, temp), np.zeros((N, NB_BIAIS))
    temps[0] = 0
    if style:
        biais[1:] = STYLES[style]
    parts = tournoi(n, qui, net, net_b or net, np.full(N, -1), graine, temps, biais)[0][:, 0]
    return 100 * parts.mean(), 196 * parts.std() / np.sqrt(n)


def entrainer(minutes, sortie, net=None, joueurs=4, parties=2000, lot=1024, lr=1e-3,
              journal=print):
    net = net or nouveau_reseau()
    opt, rng = Adam(net), np.random.default_rng(0)
    debut, it, temoin = time.time(), 0, None
    while (av := (time.time() - debut) / (60 * minutes)) < 1:
        # Moins d'exploration et des pas plus fins au fil du temps
        temp = 0.25 * (1 - av) + 0.05
        X, Y, D = generer(parties, joueurs, opt.reseau(), temp, 0.8, 10**8 + it * parties)
        ou = np.argwhere(np.arange(MAX_DECISIONS)[None, None, :] < D[:, :, None])
        rng.shuffle(ou)
        pertes = []
        for k in range(0, len(ou) - lot + 1, lot):
            i, p, t = ou[k:k + lot].T
            pertes.append(opt.pas(X[i, p, t], Y[i, p, t], lr * (1 - 0.95 * av)))
        it += 1
        if it % 50 == 0:
            net = opt.reseau()
            sauver(sortie, net)
            # Le témoin est FIXE (réseau du 2e contrôle) : un progrès lent se voit
            if it == 100:
                temoin = net
            e, _ = taux(net, EXPERT, 4000, joueurs)
            a = taux(net, IA_B, 4000, joueurs, temoin)[0] if temoin else float("nan")
            journal(f"{(time.time() - debut) / 60:5.1f} min  {it * parties:>8} parties  "
                    f"perte {np.mean(pertes):.4f}  contre experts {e:.1f} %  "
                    f"contre témoin {a:.1f} %", flush=True)
    net = opt.reseau()
    sauver(sortie, net)
    return net


def bilan(net, joueurs=4, n=20000):
    r = {nom: taux(net, adv, n, joueurs) for nom, adv in
         (("hasard", HASARD), ("glouton", GLOUTON), ("expert", EXPERT))}
    for s in STYLES:
        r["ia " + s] = taux(net, IA, n, joueurs, temp=0.3, style=s)
    return r
