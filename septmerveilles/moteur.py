"""Moteur de règles, compilé par numba.

Un état de partie = 4 tableaux :
  loc[NC]    où est chaque carte (constantes ci-dessous)
  J[N, NJ]   tout ce qui est public sur chaque joueur (pièces, boucliers...)
  G[2]       âge (0-2), tour (0-5)
  K[N, NC]   ce que chaque joueur SAIT des mains : numéro de main, -1 inconnu,
             -2 partie. L'IA ne voit que K, jamais les vraies mains adverses.

N = 3 ou 4 joueurs assis en rond : le voisin de gauche de p est p+1, celui de droite p-1.
À 4, le joueur d'en face n'est pas un voisin : ni commerce, ni guerre, ni guildes avec lui.
"""
import numpy as np
from numba import njit

from .donnees import (
    AGE_DE, BLEU, BOUCLIERS, BRUN, CANON, CHAINE, COULEUR, COUT, COUT_PIECES, GRIS, ID, JAUNE, JUMELLE,
    M_BOUCLIERS, M_BRUN, M_COULEUR, M_COUT, M_DEFAUSSE, M_DERNIERE, M_DOUBLE, M_ETAGES, M_GRIS,
    M_PIECES, M_POINTS, M_PREMIERE, M_PROD, M_SCIENCE, MIN_JOUEURS, NC, NM, POINTS,
    PREMIERE_GUILDE, PROD, ROUGE, SANS_COUT, SYMBOLE, VERT, VIOLET,
)

# loc : 0 à N-1 = main numéro s ; BATIE + p = construite par le joueur p
BATIE = 10
DEFAUSSE, SOUS_MERVEILLE, PIOCHE, ABSENTE = 20, 21, 22, -1

# Colonnes de J
PIECES, MERV, ETAGES, VICT, DEFAITES, BOUCL, PTS_BLEU = range(7)
SCI = 7     # 7-9 : compas, rouage, tablette
JOKER = 10  # symboles scientifiques au choix
COUL = 11   # 11-17 : nombre de cartes par couleur
RES = 18    # 18-24 : ressources fixes (vendables aux voisins)
NJ = 25

# Modes d'action. Une action = carte * 8 + mode,
# + 4 si l'on préfère payer le voisin de droite quand le prix total est le même des deux côtés
CONSTRUIRE, MERVEILLE, JETER, GRATUIT = range(4)
MAX_ACTIONS = 40

C_FOSSE, C_EXPLOIT = ID["Fosse argileuse"], ID["Exploitation forestière"]
C_EXCAV = ID["Excavation"]
C_CARAV, C_FORUM = ID["Caravansérail"], ID["Forum"]
C_EST, C_OUEST, C_MARCHE = ID["Comptoir est"], ID["Comptoir ouest"], ID["Marché"]
C_VIGNOBLE, C_PORT, C_PHARE, C_ARENE = ID["Vignoble"], ID["Port"], ID["Phare"], ID["Arène"]
C_TAVERNE, C_BAZAR, C_CHAMBRE = ID["Taverne"], ID["Bazar"], ID["Chambre de commerce"]
G_SCIENCE = ID["Guilde des scientifiques"]
M_BOIS, M_PIERRE, M_ARGILE, M_MINERAI = 1, 2, 4, 8
R_BRUNES, R_GRISES = 15, 112

IMPOSSIBLE = 999


@njit(cache=True)
def graine(n):
    """Fixe le hasard de numba (le thread courant seulement)."""
    np.random.seed(n)


@njit(cache=True)
def main_de(p, age, tour, N):
    """Numéro de la main tenue par p : passage à gauche (âges I, III), à droite (II)."""
    return (p + tour) % N if age == 1 else (p - tour) % N


@njit(cache=True)
def a_bati(loc, p, c):
    """p a-t-il ce bâtiment, quel que soit l'exemplaire ?"""
    return loc[c] == BATIE + p or (JUMELLE[c] >= 0 and loc[JUMELLE[c]] == BATIE + p)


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
def achat(loc, J, p, cout, prefere):
    """Achat le moins cher pour couvrir `cout`. Renvoie (payé à gauche, payé à droite).

    À prix total égal, on paie le plus possible à gauche (prefere = 0) ou à droite (1).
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
    N = len(J)
    plein = (1 << n) - 1
    dp = np.full(plein + 1, 10**6, np.int64)
    dp[0] = 0
    moi = BATIE + p
    if loc[C_FOSSE] == moi:
        _source(dp, plein, besoin, n, M_ARGILE | M_MINERAI, 0, 0)
    if loc[C_EXPLOIT] == moi:
        _source(dp, plein, besoin, n, M_BOIS | M_PIERRE, 0, 0)
    if loc[C_EXCAV] == moi:
        _source(dp, plein, besoin, n, M_PIERRE | M_ARGILE, 0, 0)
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
    prix_gris = 1 if loc[C_MARCHE] == moi else 2
    # `evite` = voisin qu'on préfère ne pas payer ; on encode à part ce qu'il reçoit
    g, d = (p + 1) % N, (p + N - 1) % N
    evite = d if prefere == 0 else g
    for v, comptoir in ((g, C_OUEST), (d, C_EST)):
        prix_brun = 1 if loc[comptoir] == moi else 2
        for r in range(7):
            prix = prix_brun if r < 4 else prix_gris
            voulu = 0
            for i in range(n):
                voulu += besoin[i] == r
            for _ in range(min(voulu, J[v, RES + r])):
                _source(dp, plein, besoin, n, 1 << r, prix, prix if v == evite else 0)
        for c, masque in ((C_FOSSE, M_ARGILE | M_MINERAI), (C_EXPLOIT, M_BOIS | M_PIERRE),
                          (C_EXCAV, M_PIERRE | M_ARGILE)):
            if loc[c] == BATIE + v:
                _source(dp, plein, besoin, n, masque, prix_brun, prix_brun if v == evite else 0)
    if dp[plein] >= 10**6:
        return IMPOSSIBLE, IMPOSSIBLE
    a_evite = dp[plein] % 100
    a_l_autre = dp[plein] // 100 - a_evite
    return (a_l_autre, a_evite) if evite == d else (a_evite, a_l_autre)


@njit(cache=True)
def deja_construite(loc, p, c):
    return JUMELLE[c] >= 0 and loc[JUMELLE[c]] == BATIE + p


@njit(cache=True)
def par_chainage(loc, p, c):
    return ((CHAINE[c, 0] >= 0 and a_bati(loc, p, CHAINE[c, 0]))
            or (CHAINE[c, 1] >= 0 and a_bati(loc, p, CHAINE[c, 1])))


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
def _ajouter(act, payG, payD, n, c, mode, loc, J, p, cout, fixe):
    """Ajoute le coup s'il est payable, avec ses deux partages d'achat s'ils diffèrent."""
    g, d = achat(loc, J, p, cout, 0)
    if g + d + fixe > J[p, PIECES]:
        return n
    act[n], payG[n], payD[n] = c * 8 + mode, g, d
    n += 1
    if g > 0:
        g2, d2 = achat(loc, J, p, cout, 1)
        if g2 != g:
            act[n], payG[n], payD[n] = c * 8 + mode + 4, g2, d2
            n += 1
    return n


@njit(cache=True)
def actions_legales(loc, J, G, p, act, payG, payD):
    """Remplit act (carte*8+mode) et les paiements ; renvoie leur nombre."""
    s = main_de(p, G[0], G[1], len(J))
    w, e = J[p, MERV], J[p, ETAGES]
    # L'étage coûte pareil quelle que soit la carte enterrée : on le calcule une fois
    etA, etG, etD = np.empty(2, np.int64), np.empty(2, np.int64), np.empty(2, np.int64)
    ne = 0
    if e < M_ETAGES[w]:
        ne = _ajouter(etA, etG, etD, 0, 0, MERVEILLE, loc, J, p, M_COUT[w, e], 0)
    n = 0
    for c in range(NC):
        if loc[c] != s:
            continue
        # Deux exemplaires dans la même main : un seul suffit
        if JUMELLE[c] >= 0 and JUMELLE[c] < c and loc[JUMELLE[c]] == s:
            continue
        if not deja_construite(loc, p, c):
            if SANS_COUT[c] or par_chainage(loc, p, c):
                act[n], payG[n], payD[n] = c * 8 + CONSTRUIRE, 0, 0
                n += 1
            else:
                g, d = achat(loc, J, p, COUT[c], 0)
                # payer quand même n'a pas d'intérêt si Olympie rend la carte gratuite
                if g + d + COUT_PIECES[c] > 0 and gratuite(J, G, p, c):
                    act[n], payG[n], payD[n] = c * 8 + GRATUIT, 0, 0
                    n += 1
                else:
                    n = _ajouter(act, payG, payD, n, c, CONSTRUIRE, loc, J, p, COUT[c],
                                 COUT_PIECES[c])
        for i in range(ne):
            act[n], payG[n], payD[n] = c * 8 + etA[i], etG[i], etD[i]
            n += 1
        act[n], payG[n], payD[n] = c * 8 + JETER, 0, 0
        n += 1
    return n


@njit(cache=True)
def poser_carte(loc, J, p, c):
    loc[c] = BATIE + p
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
    N = len(J)
    if c == C_TAVERNE:
        return 5
    if c == C_VIGNOBLE:
        k = COUL + BRUN
        return J[p, k] + J[(p + 1) % N, k] + J[(p + N - 1) % N, k]
    if c == C_BAZAR:
        k = COUL + GRIS
        return 2 * (J[p, k] + J[(p + 1) % N, k] + J[(p + N - 1) % N, k])
    if CANON[c] == C_PORT:
        return J[p, COUL + BRUN]
    if c == C_CHAMBRE:
        return 2 * J[p, COUL + GRIS]
    if c == C_PHARE:
        return J[p, COUL + JAUNE]
    if c == C_ARENE:
        return 3 * J[p, ETAGES]
    return 0


@njit(cache=True)
def poser(loc, J, p, a, g, d):
    """Première moitié d'une action : payer et poser."""
    c, mode = a // 8, a % 4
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
    c, mode = a // 8, a % 4
    N = len(J)
    J[(p + 1) % N, PIECES] += g
    J[(p + N - 1) % N, PIECES] += d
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
    N = len(J)
    g, d = (p + 1) % N, (p + N - 1) % N
    moi = BATIE + p
    s[0] = J[p, VICT] - J[p, DEFAITES]
    s[1] = J[p, PIECES] // 3
    s[2] = 0
    for e in range(J[p, ETAGES]):
        s[2] += M_POINTS[J[p, MERV], e]
    s[3] = J[p, PTS_BLEU]
    s[4] = points_science(J[p, SCI], J[p, SCI + 1], J[p, SCI + 2], J[p, JOKER])
    s[5] = 0
    if a_bati(loc, p, C_PORT):
        s[5] += J[p, COUL + BRUN]
    if loc[C_CHAMBRE] == moi:
        s[5] += 2 * J[p, COUL + GRIS]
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
    N = len(J)
    for p in range(N):
        for v in ((p + 1) % N, (p + N - 1) % N):
            if J[p, BOUCL] > J[v, BOUCL]:
                J[p, VICT] += gain
            elif J[p, BOUCL] < J[v, BOUCL]:
                J[p, DEFAITES] += 1


@njit(cache=True)
def regarder_main(loc, G, K, p):
    """p découvre la main qu'il tient."""
    s = main_de(p, G[0], G[1], len(K))
    for c in range(NC):
        if loc[c] == s:
            K[p, c] = s
        elif K[p, c] == s:
            K[p, c] = -2  # partie face cachée


@njit(cache=True)
def distribuer(loc, J, G, K):
    """Distribue les cartes de l'âge G[0]."""
    age, N = G[0], len(J)
    cartes = np.empty(NC, np.int64)
    n = 0
    for c in range(PREMIERE_GUILDE):
        if AGE_DE[c] == age and MIN_JOUEURS[c] <= N:
            cartes[n] = c
            n += 1
    if age == 2:
        ordre = np.random.permutation(10)
        for i in range(10):
            if i < N + 2:
                cartes[n] = PREMIERE_GUILDE + ordre[i]
                n += 1
            else:
                loc[PREMIERE_GUILDE + ordre[i]] = ABSENTE
    ordre = np.random.permutation(n)
    for i in range(n):
        loc[cartes[ordre[i]]] = i % N
    K[:] = -1
    G[1] = 0
    for p in range(N):
        regarder_main(loc, G, K, p)


@njit(cache=True)
def nouvelle_partie(merveilles):
    """Une merveille par joueur (3 ou 4) ; -1 = cité et face au hasard. Cités toutes différentes."""
    N = len(merveilles)
    loc = np.full(NC, PIOCHE, np.int8)
    for c in range(NC):
        if MIN_JOUEURS[c] > N:
            loc[c] = ABSENTE
    J = np.zeros((N, NJ), np.int64)
    G = np.zeros(2, np.int64)
    K = np.full((N, NC), -1, np.int8)
    prises = np.zeros(NM // 2, np.bool_)
    for p in range(N):
        if merveilles[p] >= 0:
            prises[merveilles[p] // 2] = True
    for p in range(N):
        w = merveilles[p]
        while w < 0:
            x = np.random.randint(NM)
            if not prises[x // 2]:
                w = x
                prises[x // 2] = True
        J[p, MERV] = w
        J[p, PIECES] = 3
        for r in range(7):
            J[p, RES + r] = M_PROD[w, r]
    distribuer(loc, J, G, K)
    return loc, J, G, K


@njit(cache=True)
def jouer_tour(loc, J, G, K, act, g, d):
    """Les actions sont simultanées. Renvoie le joueur qui doit choisir une
    carte dans la défausse (Halicarnasse), ou -1.

    Au dernier tour d'un âge, joue_double dit si quelqu'un garde encore sa 7e carte."""
    recup = -1
    for p in range(len(J)):
        c, mode = act[p] // 8, act[p] % 4
        poser(loc, J, p, act[p], g[p], d[p])
        if mode == CONSTRUIRE or mode == GRATUIT:
            K[:, c] = -2  # tout le monde l'a vue
        else:
            K[p, c] = -2
            if mode == MERVEILLE and M_DEFAUSSE[J[p, MERV], J[p, ETAGES] - 1]:
                recup = p
    for p in range(len(J)):
        encaisser(J, p, act[p], g[p], d[p])
    if G[1] == 5:  # la 7e carte part à la défausse, sans rapporter de pièces
        q = joue_double(J, G)
        for c in range(NC):
            if 0 <= loc[c] < BATIE and (q < 0 or loc[c] != main_de(q, G[0], 5, len(J))):
                loc[c] = DEFAUSSE
    return recup


@njit(cache=True)
def joue_double(J, G):
    """Joueur qui joue aussi sa 7e carte à la fin de cet âge (Babylone nuit), ou -1."""
    if G[1] == 5:
        for p in range(len(J)):
            for e in range(J[p, ETAGES]):
                if M_DOUBLE[J[p, MERV], e]:
                    return p
    return -1


@njit(cache=True)
def jouer_septieme(loc, J, K, p, a, g, d):
    """La 7e carte de Babylone : un petit tour à elle seule, avant la guerre."""
    poser(loc, J, p, a, g, d)
    encaisser(J, p, a, g, d)
    K[:, a // 8] = -2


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
    for p in range(len(J)):
        regarder_main(loc, G, K, p)
    return False


@njit(cache=True)
def parts_de_victoire(loc, J, parts):
    """1 pour le gagnant ; égalité de points -> le plus de pièces ; sinon partage.

    Remplit parts et renvoie les totaux."""
    s = np.empty(7, np.int64)
    t = np.empty(len(J), np.int64)
    for p in range(len(J)):
        t[p] = score(loc, J, p, s)
    meilleur = -10**9
    for p in range(len(J)):
        meilleur = max(meilleur, t[p] * 1000 + J[p, PIECES])
    n = 0
    for p in range(len(J)):
        n += t[p] * 1000 + J[p, PIECES] == meilleur
    for p in range(len(J)):
        parts[p] = 1.0 / n if t[p] * 1000 + J[p, PIECES] == meilleur else 0.0
    return t


@njit(cache=True)
def batie(x):
    return BATIE <= x < DEFAUSSE


@njit(cache=True)
def tirer_monde(loc, J, G, K, p):
    """Nouvelle disposition des cartes compatible avec ce que p sait.

    Sa main et les cartes construites sont fixes ; le reste de l'âge est retiré au sort."""
    age, tour, N = G[0], G[1], len(J)
    taille = 7 - tour
    ma = main_de(p, age, tour, len(J))
    L = loc.copy()
    pool = np.empty(NC, np.int64)
    n = 0
    # Cartes communes dont p ignore la position
    for c in range(NC):
        if AGE_DE[c] != age or loc[c] == ABSENTE and c < PREMIERE_GUILDE or batie(loc[c]) or loc[c] == ma:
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
            if K[p, c] == -1 and not batie(loc[c]):
                inconnues[m] = c
                m += 1
            else:
                connues += 1
        ordre = np.random.permutation(m)
        for i in range(m):
            if i < N + 2 - connues:
                pool[n] = inconnues[ordre[i]]
                n += 1
            else:
                L[inconnues[ordre[i]]] = ABSENTE
    ordre = np.random.permutation(n)
    k = 0
    vues = np.empty(NC, np.int64)
    for s in range(N):
        if s == ma:
            continue
        m = 0
        for c in range(NC):
            if K[p, c] == s and AGE_DE[c] == age and not batie(loc[c]):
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
    enterrees = J[:, ETAGES].sum()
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
    for q in range(N):
        if q == p:
            continue
        for c in range(NC):
            K2[q, c] = -2 if batie(L[c]) else -1
        # ils ont aussi vu les mains déjà passées par eux
        for t in range(tour + 1):
            s = main_de(q, age, t, len(J))
            for c in range(NC):
                if L[c] == s:
                    K2[q, c] = s
    return L, K2
