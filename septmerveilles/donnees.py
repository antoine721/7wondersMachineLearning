"""Cartes et merveilles : 7 Wonders, deuxième édition (2020), 3 ou 4 joueurs, faces jour et nuit.

Sources : listes des cartes et plateaux du wiki 7-wonders.fandom.com (les 14 plateaux
ont été comparés à leurs photos), règles officielles de Repos Production.

C'est le seul fichier à modifier pour corriger une carte.
Coûts : B bois, P pierre, A argile, M minerai, V verre, Y papyrus, T tissu, $ pièce.
"""
import unicodedata

import numpy as np

RESSOURCES = ["bois", "pierre", "argile", "minerai", "verre", "papyrus", "tissu"]
LETTRES = "BPAMVYT"
COULEURS = ["brun", "gris", "bleu", "jaune", "rouge", "vert", "violet"]
BRUN, GRIS, BLEU, JAUNE, ROUGE, VERT, VIOLET = range(7)
SYMBOLES = ["compas", "rouage", "tablette"]

# (nom, couleur, coût, effet, cartes qui la rendent gratuite)
# effet : brun/gris = ressources produites ("A/M" = au choix), bleu = points,
#         rouge = boucliers, vert = symbole, jaune/violet = effet codé dans moteur.py
AGE_1 = [
    ("Chantier", "brun", "", "B", []),
    ("Cavité", "brun", "", "P", []),
    ("Bassin argileux", "brun", "", "A", []),
    ("Filon", "brun", "", "M", []),
    ("Fosse argileuse", "brun", "$", "A/M", []),
    ("Exploitation forestière", "brun", "$", "B/P", []),
    ("Métier à tisser I", "gris", "", "T", []),
    ("Verrerie I", "gris", "", "V", []),
    ("Presse I", "gris", "", "Y", []),
    ("Bains", "bleu", "P", 3, []),
    ("Autel", "bleu", "", 3, []),
    ("Théâtre", "bleu", "", 3, []),
    ("Comptoir est", "jaune", "", None, []),
    ("Comptoir ouest", "jaune", "", None, []),
    ("Marché", "jaune", "", None, []),
    ("Palissade", "rouge", "B", 1, []),
    ("Caserne", "rouge", "M", 1, []),
    ("Tour de garde", "rouge", "A", 1, []),
    ("Officine", "vert", "T", "compas", []),
    ("Atelier", "vert", "V", "rouage", []),
    ("Scriptorium", "vert", "Y", "tablette", []),
]
# Cartes ajoutées à 4 joueurs (certaines sont un second exemplaire)
AGE_1_A_4 = [
    ("Chantier", "brun", "", "B", []),
    ("Filon", "brun", "", "M", []),
    ("Excavation", "brun", "$", "P/A", []),
    ("Puits", "bleu", "", 3, []),
    ("Taverne", "jaune", "", None, []),
    ("Tour de garde", "rouge", "A", 1, []),
    ("Scriptorium", "vert", "Y", "tablette", []),
]
AGE_2 = [
    ("Scierie", "brun", "$", "BB", []),
    ("Carrière", "brun", "$", "PP", []),
    ("Briqueterie", "brun", "$", "AA", []),
    ("Fonderie", "brun", "$", "MM", []),
    ("Métier à tisser II", "gris", "", "T", []),
    ("Verrerie II", "gris", "", "V", []),
    ("Presse II", "gris", "", "Y", []),
    ("Aqueduc", "bleu", "PPP", 5, ["Bains"]),
    ("Temple", "bleu", "BAV", 4, []),
    ("Statue", "bleu", "MMB", 4, ["Puits"]),
    ("Tribunal", "bleu", "AAT", 4, ["Scriptorium"]),
    ("Forum", "jaune", "AA", None, ["Comptoir est", "Comptoir ouest"]),
    ("Caravansérail", "jaune", "BB", None, ["Marché"]),
    ("Vignoble", "jaune", "", None, []),
    ("Muraille", "rouge", "PPP", 2, []),
    ("Écuries", "rouge", "ABM", 2, ["Officine"]),
    ("Champs de tir", "rouge", "BBM", 2, ["Atelier"]),
    ("Dispensaire", "vert", "MMV", "compas", ["Officine"]),
    ("Laboratoire", "vert", "AAY", "rouage", ["Atelier"]),
    ("Bibliothèque", "vert", "PPT", "tablette", ["Scriptorium"]),
    ("École", "vert", "BY", "tablette", []),
]
AGE_2_A_4 = [
    ("Scierie", "brun", "$", "BB", []),
    ("Fonderie", "brun", "$", "MM", []),
    ("Carrière", "brun", "$", "PP", []),
    ("Briqueterie", "brun", "$", "AA", []),
    ("Bazar", "jaune", "", None, []),
    ("Place d'armes", "rouge", "MMB", 2, []),
    ("Dispensaire", "vert", "MMV", "compas", ["Officine"]),
]
AGE_3 = [
    ("Panthéon", "bleu", "AAMYTV", 7, ["Autel"]),
    ("Jardins", "bleu", "AAB", 5, ["Théâtre"]),
    ("Hôtel de ville", "bleu", "PPPV", 6, []),
    ("Palace", "bleu", "BPAMVYT", 8, []),
    ("Sénat", "bleu", "BBPM", 6, ["Bibliothèque"]),
    ("Port", "jaune", "BMT", None, ["Forum"]),
    ("Phare", "jaune", "PV", None, ["Caravansérail"]),
    ("Arène", "jaune", "AAM", None, ["Dispensaire"]),
    ("Fortifications", "rouge", "MMMA", 3, ["Muraille"]),
    ("Arsenal", "rouge", "BBMT", 3, []),
    ("Atelier de siège", "rouge", "AAAB", 3, ["Laboratoire"]),
    ("Loge", "vert", "AAYT", "compas", ["Dispensaire"]),
    ("Observatoire", "vert", "MMVT", "rouage", ["Laboratoire"]),
    ("Université", "vert", "BBYV", "tablette", ["Bibliothèque"]),
    ("Académie", "vert", "PPPV", "compas", ["École"]),
    ("Étude", "vert", "BYT", "rouage", ["École"]),
]
AGE_3_A_4 = [
    ("Jardins", "bleu", "AAB", 5, ["Théâtre"]),
    ("Port", "jaune", "BMT", None, ["Forum"]),
    ("Chambre de commerce", "jaune", "AAY", None, []),
    ("Cirque", "rouge", "AAAM", 3, ["Place d'armes"]),
    ("Castrum", "rouge", "AABY", 3, []),
    ("Université", "vert", "BBYV", "tablette", ["Bibliothèque"]),
]
# On en tire au hasard (nombre de joueurs + 2)
GUILDES = [
    ("Guilde des travailleurs", "violet", "MMAPB", None, []),
    ("Guilde des artisans", "violet", "PPM", None, []),
    ("Guilde des commerçants", "violet", "TYV", None, []),
    ("Guilde des philosophes", "violet", "AAATY", None, []),
    ("Guilde des espions", "violet", "AAV", None, []),
    ("Guilde des décorateurs", "violet", "MMPT", None, []),
    ("Guilde des armateurs", "violet", "BBBYV", None, []),
    ("Guilde des scientifiques", "violet", "BBMMY", None, []),
    ("Guilde des magistrats", "violet", "BBBPT", None, []),
    ("Guilde des bâtisseurs", "violet", "PPPAAV", None, []),
]

# (nom, ressource de départ, [(coût, points, effets)] par étage)
# effets : bouclier(s), pieces (nombre), science (symbole au choix), brun / gris (ressource au
# choix chaque tour), defausse (construire une carte de la défausse), double (jouer aussi la
# 7e carte de chaque âge), et les constructions gratuites : couleur (1re carte de chaque
# couleur), premiere / derniere (1re / dernière carte de chaque âge)
MERVEILLES = [
    ("Gizeh jour", "P", [("BB", 3, {}), ("AAT", 5, {}), ("PPPP", 7, {})]),
    ("Gizeh nuit", "P", [("BB", 3, {}), ("PPP", 5, {}), ("AAA", 5, {}), ("PPPPY", 7, {})]),
    ("Rhodes jour", "M", [("BB", 3, {}), ("AAA", 0, {"bouclier": 2}), ("MMMM", 7, {})]),
    ("Rhodes nuit", "M", [("PPP", 3, {"bouclier": 1, "pieces": 3}),
                          ("MMMM", 4, {"bouclier": 1, "pieces": 4})]),
    ("Alexandrie jour", "V", [("PP", 3, {}), ("MM", 0, {"brun": 1}), ("YT", 7, {})]),
    ("Alexandrie nuit", "V", [("AA", 0, {"brun": 1}), ("MMM", 0, {"gris": 1}), ("BBBB", 7, {})]),
    ("Éphèse jour", "Y", [("AA", 3, {}), ("BB", 0, {"pieces": 9}), ("MMV", 7, {})]),
    ("Éphèse nuit", "Y", [("PP", 2, {"pieces": 4}), ("BB", 3, {"pieces": 4}),
                          ("MMT", 5, {"pieces": 4})]),
    ("Babylone jour", "B", [("AA", 3, {}), ("MMT", 0, {"science": 1}), ("BBBB", 7, {})]),
    ("Babylone nuit", "B", [("PP", 0, {"double": 1}), ("AAAV", 0, {"science": 1})]),
    ("Olympie jour", "A", [("PP", 3, {}), ("BB", 0, {"couleur": 1}), ("AAA", 7, {})]),
    ("Olympie nuit", "A", [("MM", 2, {"premiere": 1}), ("AAA", 3, {"derniere": 1}),
                           ("VYT", 5, {})]),
    ("Halicarnasse jour", "T", [("MM", 3, {}), ("VY", 0, {"defausse": 1}), ("PPP", 7, {})]),
    ("Halicarnasse nuit", "T", [("AA", 2, {"defausse": 1}), ("VY", 1, {"defausse": 1}),
                                ("BBB", 0, {"defausse": 1})]),
]

PAQUETS = [(AGE_1, 0, 3), (AGE_1_A_4, 0, 4), (AGE_2, 1, 3), (AGE_2_A_4, 1, 4), (AGE_3, 2, 3),
           (AGE_3_A_4, 2, 4), (GUILDES, 2, 3)]
CARTES = [c for paquet, _, _ in PAQUETS for c in paquet]
AGE_DE = np.array([a for p, a, _ in PAQUETS for _ in p], np.int64)
MIN_JOUEURS = np.array([m for p, _, m in PAQUETS for _ in p], np.int64)
NC = len(CARTES)
PREMIERE_GUILDE = NC - len(GUILDES)
NOMS = [c[0] for c in CARTES]
ID = {}  # nom -> premier exemplaire
for _i, _n in enumerate(NOMS):
    ID.setdefault(_n, _i)

# Second exemplaire du même bâtiment (on ne peut pas construire les deux) : cartes grises des
# âges I et II, et cartes doublées à 4 joueurs.
JUMELLE = np.full(NC, -1, np.int64)
for _n in ("Métier à tisser", "Verrerie", "Presse"):
    JUMELLE[ID[_n + " I"]], JUMELLE[ID[_n + " II"]] = ID[_n + " II"], ID[_n + " I"]
for _i, _n in enumerate(NOMS):
    if ID[_n] != _i:
        JUMELLE[_i], JUMELLE[ID[_n]] = ID[_n], _i
# Numéro commun aux exemplaires d'un même bâtiment : c'est lui que voit le réseau
CANON = np.array([min(i, j) if j >= 0 else i for i, j in enumerate(JUMELLE)], np.int64)
NOM_ID = np.unique(CANON, return_inverse=True)[1].astype(np.int64)
NN = int(NOM_ID.max()) + 1

COULEUR = np.array([COULEURS.index(c[1]) for c in CARTES], np.int64)


def _cout(texte):
    return [texte.count(x) for x in LETTRES]


COUT = np.array([_cout(c[2]) for c in CARTES], np.int64)
COUT_PIECES = np.array([c[2].count("$") for c in CARTES], np.int64)
SANS_COUT = (COUT.sum(1) == 0) & (COUT_PIECES == 0)
PROD = np.array(
    [_cout(c[3]) if c[1] in ("brun", "gris") and "/" not in c[3] else [0] * 7 for c in CARTES],
    np.int64,
)
POINTS = np.array([c[3] if c[1] == "bleu" else 0 for c in CARTES], np.int64)
BOUCLIERS = np.array([c[3] if c[1] == "rouge" else 0 for c in CARTES], np.int64)
SYMBOLE = np.array([SYMBOLES.index(c[3]) if c[1] == "vert" else -1 for c in CARTES], np.int64)
CHAINE = np.array([[ID[n] for n in c[4]] + [-1] * (2 - len(c[4])) for c in CARTES], np.int64)
NOMS_MERVEILLES = [m[0] for m in MERVEILLES]  # numéro // 2 = la cité, pair = jour
NM = len(MERVEILLES)
M_PROD = np.array([_cout(m[1]) for m in MERVEILLES], np.int64)
M_ETAGES = np.array([len(m[2]) for m in MERVEILLES], np.int64)


def _etages(valeur):
    """Tableau [merveille, étage] complété par des zéros jusqu'à 4 étages."""
    vide = ("", 0, {})
    return np.array([[valeur(e) for e in m[2] + [vide] * (4 - len(m[2]))] for m in MERVEILLES],
                    np.int64)


M_COUT = _etages(lambda e: _cout(e[0]))
M_POINTS = _etages(lambda e: e[1])
M_BOUCLIERS, M_PIECES, M_SCIENCE, M_BRUN, M_GRIS, M_DEFAUSSE, M_DOUBLE, M_COULEUR, M_PREMIERE, \
    M_DERNIERE = (_etages(lambda e, k=k: e[2].get(k, 0)) for k in (
        "bouclier", "pieces", "science", "brun", "gris", "defausse", "double", "couleur",
        "premiere", "derniere"))


def _simple(texte):
    t = unicodedata.normalize("NFD", texte.lower())
    return "".join(x for x in t if x.isalnum())


def _chercher(texte, noms, quoi):
    trouves = [i for i, n in enumerate(noms) if _simple(n) == _simple(texte)]
    if not trouves:
        import difflib
        proches = difflib.get_close_matches(texte, noms, n=3, cutoff=0.4)
        raise ValueError(f"{quoi} inconnue : {texte!r}. Proches : {proches or noms}")
    return trouves[0]


def carte(texte):
    """Nom -> numéro, sans tenir compte des accents ni des majuscules."""
    return _chercher(texte, NOMS, "Carte")


def merveille(texte):
    return _chercher(texte, NOMS_MERVEILLES, "Merveille")
