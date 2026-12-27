"""Moteur de règles, compilé par numba.

Un état de partie = 4 tableaux :
  loc[68]    où est chaque carte (constantes ci-dessous)
  J[3, NJ]   tout ce qui est public sur chaque joueur (pièces, boucliers...)
  G[2]       âge (0-2), tour (0-5)
  K[3, 68]   ce que chaque joueur SAIT des mains : numéro de main, -1 inconnu,
             -2 partie. L'IA ne voit que K, jamais les vraies mains adverses.

Joueurs assis en rond : le voisin de gauche de p est p+1, celui de droite p+2.
"""
import numpy as np
from numba import njit

from .donnees import (
    AGE_DE, BLEU, BOUCLIERS, BRUN, CHAINE, COULEUR, COUT, COUT_PIECES, GRIS, ID, JAUNE, JUMELLE,
    M_BOUCLIERS, M_BRUN, M_COULEUR, M_COUT, M_DEFAUSSE, M_DERNIERE, M_DOUBLE, M_ETAGES, M_GRIS,
    M_PIECES, M_POINTS, M_PREMIERE, M_PROD, M_SCIENCE, NB_GUILDES_EN_JEU, NC, NM, POINTS,
    PREMIERE_GUILDE, PROD, ROUGE, SYMBOLE, VERT, VIOLET,
)

# loc : 0-2 = main numéro s ; 3-5 = construite par le joueur loc-3
DEFAUSSE, SOUS_MERVEILLE, PIOCHE, ABSENTE = 6, 7, 8, -1

# Colonnes de J
PIECES, MERV, ETAGES, VICT, DEFAITES, BOUCL, PTS_BLEU = range(7)
SCI = 7     # 7-9 : compas, rouage, tablette
JOKER = 10  # symboles scientifiques au choix
COUL = 11   # 11-17 : nombre de cartes par couleur
RES = 18    # 18-24 : ressources fixes (vendables aux voisins)
NJ = 25

# Modes d'action. Une action = carte * 4 + mode
CONSTRUIRE, MERVEILLE, JETER, GRATUIT = range(4)
MAX_ACTIONS = 24

C_FOSSE, C_EXPLOIT = ID["Fosse argileuse"], ID["Exploitation forestière"]
C_CARAV, C_FORUM = ID["Caravansérail"], ID["Forum"]
C_EST, C_OUEST, C_MARCHE = ID["Comptoir est"], ID["Comptoir ouest"], ID["Marché"]
C_VIGNOBLE, C_PORT, C_PHARE, C_ARENE = ID["Vignoble"], ID["Port"], ID["Phare"], ID["Arène"]
G_SCIENCE = ID["Guilde des scientifiques"]
M_BOIS, M_PIERRE, M_ARGILE, M_MINERAI = 1, 2, 4, 8
R_BRUNES, R_GRISES = 15, 112

IMPOSSIBLE = 999


@njit(cache=True)
def graine(n):
    """Fixe le hasard de numba (le thread courant seulement)."""
    np.random.seed(n)


@njit(cache=True)
def main_de(p, age, tour):
    """Numéro de la main tenue par p : passage à gauche (âges I, III), à droite (II)."""
    return (p + tour) % 3 if age == 1 else (p - tour) % 3


@njit(cache=True)
def _source(dp, plein, besoin, n, masque_res, prix, cote):
    """Ajoute une source fournissant UNE unité parmi masque_res."""
    for m in range(plein, -1, -1):
        if dp[m] >= 10**6:
            continue
        for i in range(n):
            if not (m >> i) & 1 and (masque_res >> besoin[i]) & 1:
                v = dp[m] + prix * 100 + cote
                if v < dp[m | (1 << i)]:
                    dp[m | (1 << i)] = v


@njit(cache=True)
def achat(loc, J, p, cout):
    """Achat le moins cher pour couvrir `cout`. Renvoie (payé à gauche, payé à droite).

    À prix total égal, on paie d'abord le voisin le moins riche en pièces.
    Ressources vendables : cartes brunes et grises, et ressource de départ.
    """
    besoin = np.empty(8, np.int64)
    n = 0
    for r in range(7):
        for _ in range(cout[r] - J[p, RES + r]):
            besoin[n] = r
            n += 1
    if n == 0:
        return 0, 0
    plein = (1 << n) - 1
    dp = np.full(plein + 1, 10**6, np.int64)
    dp[0] = 0
    moi = 3 + p
    if loc[C_FOSSE] == moi:
        _source(dp, plein, besoin, n, M_ARGILE | M_MINERAI, 0, 0)
    if loc[C_EXPLOIT] == moi:
        _source(dp, plein, besoin, n, M_BOIS | M_PIERRE, 0, 0)
    if loc[C_CARAV] == moi:
        _source(dp, plein, besoin, n, R_BRUNES, 0, 0)
    if loc[C_FORUM] == moi:
        _source(dp, plein, besoin, n, R_GRISES, 0, 0)
    for e in range(J[p, ETAGES]):
        if M_BRUN[J[p, MERV], e]:
            _source(dp, plein, besoin, n, R_BRUNES, 0, 0)
        if M_GRIS[J[p, MERV], e]:
            _source(dp, plein, besoin, n, R_GRISES, 0, 0)
    if dp[plein] == 0:
        return 0, 0
    g, d = (p + 1) % 3, (p + 2) % 3
    prix_gris = 1 if loc[C_MARCHE] == moi else 2
    # On encode le montant payé au voisin de gauche ou de droite le plus riche.
    riche = g if J[g, PIECES] > J[d, PIECES] else d
    for v, comptoir in ((g, C_OUEST), (d, C_EST)):
        prix_brun = 1 if loc[comptoir] == moi else 2
        for r in range(7):
            prix = prix_brun if r < 4 else prix_gris
            voulu = 0
            for i in range(n):
                voulu += besoin[i] == r
            for _ in range(min(voulu, J[v, RES + r])):
                _source(dp, plein, besoin, n, 1 << r, prix, prix if v == riche else 0)
        if loc[C_FOSSE] == 3 + v:
            _source(dp, plein, besoin, n, M_ARGILE | M_MINERAI, prix_brun,
                    prix_brun if v == riche else 0)
        if loc[C_EXPLOIT] == 3 + v:
            _source(dp, plein, besoin, n, M_BOIS | M_PIERRE, prix_brun,
                    prix_brun if v == riche else 0)
    if dp[plein] >= 10**6:
        return IMPOSSIBLE, IMPOSSIBLE
    au_riche = dp[plein] % 100
    a_l_autre = dp[plein] // 100 - au_riche
    return (au_riche, a_l_autre) if riche == g else (a_l_autre, au_riche)


@njit(cache=True)
def deja_construite(loc, p, c):
    return JUMELLE[c] >= 0 and loc[JUMELLE[c]] == 3 + p


@njit(cache=True)
def gratuite(J, G, p, c):
    """Pouvoirs d'Olympie : c peut-elle être construite sans payer ?"""
    w = J[p, MERV]
    for e in range(J[p, ETAGES]):
        if ((M_COULEUR[w, e] and J[p, COUL + COULEUR[c]] == 0)
                or (M_PREMIERE[w, e] and G[1] == 0) or (M_DERNIERE[w, e] and G[1] == 5)):
            return True
    return False


@njit(cache=True)
def actions_legales(loc, J, G, p, act, payG, payD):
    """Remplit act (carte*4+mode) et les paiements ; renvoie leur nombre."""
    s = main_de(p, G[0], G[1])
    w, e, or_ = J[p, MERV], J[p, ETAGES], J[p, PIECES]
    etage_ok = False
    mg = md = 0
    if e < M_ETAGES[w]:
        mg, md = achat(loc, J, p, M_COUT[w, e])
        etage_ok = mg + md <= or_
    n = 0
    for c in range(NC):
        if loc[c] != s:
            continue
        if not deja_construite(loc, p, c):
            chaine = False
            for k in range(2):
                chaine |= CHAINE[c, k] >= 0 and loc[CHAINE[c, k]] == 3 + p
            g = d = 0
            if not chaine:
                g, d = achat(loc, J, p, COUT[c])
            prix = g + d + COUT_PIECES[c]
            if prix > 0 and gratuite(J, G, p, c):  # jamais intéressant de payer quand même
                act[n], payG[n], payD[n] = c * 4 + GRATUIT, 0, 0
                n += 1
            elif prix <= or_:
                act[n], payG[n], payD[n] = c * 4 + CONSTRUIRE, g, d
                n += 1
        if etage_ok:
            act[n], payG[n], payD[n] = c * 4 + MERVEILLE, mg, md
            n += 1
        act[n], payG[n], payD[n] = c * 4 + JETER, 0, 0
        n += 1
    return n


@njit(cache=True)
def poser_carte(loc, J, p, c):
    loc[c] = 3 + p
    J[p, COUL + COULEUR[c]] += 1
    J[p, BOUCL] += BOUCLIERS[c]
    J[p, PTS_BLEU] += POINTS[c]
    if SYMBOLE[c] >= 0:
        J[p, SCI + SYMBOLE[c]] += 1
    if c == G_SCIENCE:
        J[p, JOKER] += 1
    for r in range(7):
        J[p, RES + r] += PROD[c, r]


@njit(cache=True)
def pieces_carte(J, p, c):
    """Pièces rapportées tout de suite par une carte jaune."""
    if c == C_VIGNOBLE:
        return J[0, COUL + BRUN] + J[1, COUL + BRUN] + J[2, COUL + BRUN]
    if c == C_PORT:
        return J[p, COUL + BRUN]
    if c == C_PHARE:
        return J[p, COUL + JAUNE]
    if c == C_ARENE:
        return 3 * J[p, ETAGES]
    return 0


@njit(cache=True)
def poser(loc, J, p, a, g, d):
    """Première moitié d'une action : payer et poser."""
    c, mode = a // 4, a % 4
    if mode == JETER:
        loc[c] = DEFAUSSE
        return
    J[p, PIECES] -= g + d
    if mode == MERVEILLE:
        loc[c] = SOUS_MERVEILLE
        w, e = J[p, MERV], J[p, ETAGES]
        J[p, ETAGES] += 1
        J[p, BOUCL] += M_BOUCLIERS[w, e]
        J[p, JOKER] += M_SCIENCE[w, e]
        return
    if mode != GRATUIT:
        J[p, PIECES] -= COUT_PIECES[c]
    poser_carte(loc, J, p, c)


@njit(cache=True)
def encaisser(J, p, a, g, d):
    """Seconde moitié, une fois que tout le monde a posé : les pièces arrivent."""
    c, mode = a // 4, a % 4
    J[(p + 1) % 3, PIECES] += g
    J[(p + 2) % 3, PIECES] += d
    if mode == JETER:
        J[p, PIECES] += 3
    elif mode == MERVEILLE:
        J[p, PIECES] += M_PIECES[J[p, MERV], J[p, ETAGES] - 1]
    else:
        J[p, PIECES] += pieces_carte(J, p, c)


@njit(cache=True)
def points_science(a, b, c, jokers):
    if jokers == 0:
        return a * a + b * b + c * c + 7 * min(a, b, c)
    return max(points_science(a + 1, b, c, jokers - 1),
               points_science(a, b + 1, c, jokers - 1),
               points_science(a, b, c + 1, jokers - 1))


@njit(cache=True)
def score(loc, J, p, s):
    """Remplit s : militaire, trésor, merveille, civil, science, commerce, guildes.

    Renvoie le total."""
    g, d = (p + 1) % 3, (p + 2) % 3
    moi = 3 + p
    s[0] = J[p, VICT] - J[p, DEFAITES]
    s[1] = J[p, PIECES] // 3
    s[2] = 0
    for e in range(J[p, ETAGES]):
        s[2] += M_POINTS[J[p, MERV], e]
    s[3] = J[p, PTS_BLEU]
    s[4] = points_science(J[p, SCI], J[p, SCI + 1], J[p, SCI + 2], J[p, JOKER])
    s[5] = 0
    if loc[C_PORT] == moi:
        s[5] += J[p, COUL + BRUN]
    if loc[C_PHARE] == moi:
        s[5] += J[p, COUL + JAUNE]
    if loc[C_ARENE] == moi:
        s[5] += J[p, ETAGES]
    s[6] = 0
    if J[p, COUL + VIOLET] > 0:
        G0 = PREMIERE_GUILDE
        if loc[G0 + 0] == moi:
            s[6] += J[g, COUL + BRUN] + J[d, COUL + BRUN]
        if loc[G0 + 1] == moi:
            s[6] += 2 * (J[g, COUL + GRIS] + J[d, COUL + GRIS])
        if loc[G0 + 2] == moi:
            s[6] += J[g, COUL + JAUNE] + J[d, COUL + JAUNE]
        if loc[G0 + 3] == moi:
            s[6] += J[g, COUL + VERT] + J[d, COUL + VERT]
        if loc[G0 + 4] == moi:
            s[6] += J[g, COUL + ROUGE] + J[d, COUL + ROUGE]
        if loc[G0 + 5] == moi and J[p, ETAGES] == M_ETAGES[J[p, MERV]]:
            s[6] += 7
        if loc[G0 + 6] == moi:
            s[6] += J[p, COUL + BRUN] + J[p, COUL + GRIS] + J[p, COUL + VIOLET]
        if loc[G0 + 8] == moi:
            s[6] += J[g, COUL + BLEU] + J[d, COUL + BLEU]
        if loc[G0 + 9] == moi:
            s[6] += J[p, ETAGES] + J[g, ETAGES] + J[d, ETAGES]
    t = 0
    for i in range(7):
        t += s[i]
    return t


@njit(cache=True)
def guerre(J, age):
    gain = 2 * age + 1
    for p in range(3):
        for v in ((p + 1) % 3, (p + 2) % 3):
            if J[p, BOUCL] > J[v, BOUCL]:
                J[p, VICT] += gain
            elif J[p, BOUCL] < J[v, BOUCL]:
                J[p, DEFAITES] += 1


@njit(cache=True)
def regarder_main(loc, G, K, p):
    """p découvre la main qu'il tient."""
    s = main_de(p, G[0], G[1])
    for c in range(NC):
        if loc[c] == s:
            K[p, c] = s
        elif K[p, c] == s:
            K[p, c] = -2  # partie face cachée


@njit(cache=True)
def distribuer(loc, J, G, K):
    """Distribue les cartes de l'âge G[0]."""
    age = G[0]
    cartes = np.empty(26, np.int64)
    n = 0
    for c in range(NC if age < 2 else PREMIERE_GUILDE):
        if AGE_DE[c] == age:
            cartes[n] = c
            n += 1
    if age == 2:
        ordre = np.random.permutation(10)
        for i in range(10):
            if i < NB_GUILDES_EN_JEU:
                cartes[n] = PREMIERE_GUILDE + ordre[i]
                n += 1
            else:
                loc[PREMIERE_GUILDE + ordre[i]] = ABSENTE
    ordre = np.random.permutation(n)
    for i in range(n):
        loc[cartes[ordre[i]]] = i % 3
    K[:] = -1
    G[1] = 0
    for p in range(3):
        regarder_main(loc, G, K, p)


@njit(cache=True)
def nouvelle_partie(m0, m1, m2):
    """Merveille -1 = cité et face tirées au hasard (toujours trois cités différentes)."""
    loc = np.full(NC, PIOCHE, np.int8)
    J = np.zeros((3, NJ), np.int64)
    G = np.zeros(2, np.int64)
    K = np.full((3, NC), -1, np.int8)
    choix = np.array([m0, m1, m2])
    for p in range(3):
        while choix[p] < 0:
            m = np.random.randint(NM)
            if m // 2 != choix[0] // 2 and m // 2 != choix[1] // 2 and m // 2 != choix[2] // 2:
                choix[p] = m
        J[p, MERV] = choix[p]
        J[p, PIECES] = 3
        for r in range(7):
            J[p, RES + r] = M_PROD[choix[p], r]
    distribuer(loc, J, G, K)
    return loc, J, G, K


@njit(cache=True)
def jouer_tour(loc, J, G, K, act, g, d):
    """Les trois actions sont simultanées. Renvoie le joueur qui doit choisir une
    carte dans la défausse (Halicarnasse), ou -1.

    Au dernier tour d'un âge, joue_double dit si quelqu'un garde encore sa 7e carte."""
    recup = -1
    for p in range(3):
        c, mode = act[p] // 4, act[p] % 4
        poser(loc, J, p, act[p], g[p], d[p])
        if mode == CONSTRUIRE or mode == GRATUIT:
            K[:, c] = -2  # tout le monde l'a vue
        else:
            K[p, c] = -2
            if mode == MERVEILLE and M_DEFAUSSE[J[p, MERV], J[p, ETAGES] - 1]:
                recup = p
    for p in range(3):
        encaisser(J, p, act[p], g[p], d[p])
    if G[1] == 5:  # la 7e carte part à la défausse, sans rapporter de pièces
        q = joue_double(J, G)
        for c in range(NC):
            if 0 <= loc[c] < 3 and (q < 0 or loc[c] != main_de(q, G[0], 5)):
                loc[c] = DEFAUSSE
    return recup


@njit(cache=True)
def joue_double(J, G):
    """Joueur qui joue aussi sa 7e carte à la fin de cet âge (Babylone nuit), ou -1."""
    if G[1] == 5:
        for p in range(3):
            for e in range(J[p, ETAGES]):
                if M_DOUBLE[J[p, MERV], e]:
                    return p
    return -1


@njit(cache=True)
def jouer_septieme(loc, J, K, p, a, g, d):
    """La 7e carte de Babylone : un petit tour à elle seule, avant la guerre."""
    poser(loc, J, p, a, g, d)
    encaisser(J, p, a, g, d)
    K[:, a // 4] = -2


@njit(cache=True)
def fin_de_tour(loc, J, G, K):
    """Passe les mains ou termine l'âge. Renvoie True si la partie est finie."""
    if G[1] == 5:
        guerre(J, G[0])
        if G[0] == 2:
            return True
        G[0] += 1
        distribuer(loc, J, G, K)
        return False
    G[1] += 1
    for p in range(3):
        regarder_main(loc, G, K, p)
    return False


@njit(cache=True)
def parts_de_victoire(loc, J, parts):
    """1 pour le gagnant ; égalité de points -> le plus de pièces ; sinon partage.

    Remplit parts[3] et renvoie les trois totaux."""
    s = np.empty(7, np.int64)
    t = np.empty(3, np.int64)
    for p in range(3):
        t[p] = score(loc, J, p, s)
    meilleur = -10**9
    for p in range(3):
        meilleur = max(meilleur, t[p] * 1000 + J[p, PIECES])
    n = 0
    for p in range(3):
        n += t[p] * 1000 + J[p, PIECES] == meilleur
    for p in range(3):
        parts[p] = 1.0 / n if t[p] * 1000 + J[p, PIECES] == meilleur else 0.0
    return t


@njit(cache=True)
def tirer_monde(loc, J, G, K, p):
    """Nouvelle disposition des cartes compatible avec ce que p sait.

    Sa main et les cartes construites sont fixes ; le reste de l'âge est retiré au sort."""
    age, tour = G[0], G[1]
    taille = 7 - tour
    ma = main_de(p, age, tour)
    L = loc.copy()
    pool = np.empty(26, np.int64)
    n = 0
    # Cartes communes dont p ignore la position
    for c in range(NC):
        if AGE_DE[c] != age or 3 <= loc[c] <= 5 or loc[c] == ma:
            continue
        if K[p, c] == -2:
            continue  # il sait qu'elle est sortie
        if K[p, c] == -1:
            if c < PREMIERE_GUILDE:
                pool[n] = c
                n += 1
            L[c] = SOUS_MERVEILLE
    if age == 2:
        connues = 0
        inconnues = np.empty(10, np.int64)
        m = 0
        for c in range(PREMIERE_GUILDE, NC):
            if K[p, c] == -1 and not 3 <= loc[c] <= 5:
                inconnues[m] = c
                m += 1
            else:
                connues += 1
        ordre = np.random.permutation(m)
        for i in range(m):
            if i < NB_GUILDES_EN_JEU - connues:
                pool[n] = inconnues[ordre[i]]
                n += 1
            else:
                L[inconnues[ordre[i]]] = ABSENTE
    ordre = np.random.permutation(n)
    k = 0
    vues = np.empty(26, np.int64)
    for s in range(3):
        if s == ma:
            continue
        m = 0
        for c in range(NC):
            if K[p, c] == s and AGE_DE[c] == age and not 3 <= loc[c] <= 5:
                vues[m] = c
                m += 1
        o2 = np.random.permutation(m)
        for i in range(m):  # trop de cartes vues : certaines ont été jouées face cachée
            L[vues[o2[i]]] = s if i < taille else DEFAUSSE
        for _ in range(taille - m):
            if k < n:
                L[pool[ordre[k]]] = s
                k += 1
    while k < n:
        L[pool[ordre[k]]] = DEFAUSSE
        k += 1
    # Défausse et cartes enterrées sont face cachée : on sait combien (un étage = une carte),
    # pas lesquelles. Celles que p connaît (K = -2) restent en place.
    enterrees = J[0, ETAGES] + J[1, ETAGES] + J[2, ETAGES]
    sorties = np.empty(NC, np.int64)
    m = 0
    for c in range(NC):
        if L[c] == DEFAUSSE or L[c] == SOUS_MERVEILLE:
            if K[p, c] == -2:
                enterrees -= L[c] == SOUS_MERVEILLE
            else:
                sorties[m] = c
                m += 1
    ordre = np.random.permutation(m)
    for i in range(m):
        L[sorties[ordre[i]]] = SOUS_MERVEILLE if i < enterrees else DEFAUSSE
    # Ce que les adversaires savent : au moins leur propre main
    K2 = K.copy()
    for q in range(3):
        if q == p:
            continue
        for c in range(NC):
            K2[q, c] = -1 if L[c] < 3 or L[c] > 5 else -2
        # ils ont aussi vu les mains déjà passées par eux
        for t in range(tour + 1):
            s = main_de(q, age, t)
            for c in range(NC):
                if L[c] == s:
                    K2[q, c] = s
    return L, K2
