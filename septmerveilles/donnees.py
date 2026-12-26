"""Cartes et merveilles : 7 Wonders, première édition, 3 joueurs, faces A.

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
    ("Autel", "bleu", "", 2, []),
    ("Théâtre", "bleu", "", 2, []),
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
AGE_2 = [
    ("Scierie", "brun", "$", "BB", []),
    ("Carrière", "brun", "$", "PP", []),
    ("Briqueterie", "brun", "$", "AA", []),
    ("Fonderie", "brun", "$", "MM", []),
    ("Métier à tisser II", "gris", "", "T", []),
    ("Verrerie II", "gris", "", "V", []),
    ("Presse II", "gris", "", "Y", []),
    ("Aqueduc", "bleu", "PPP", 5, ["Bains"]),
    ("Temple", "bleu", "BAV", 3, ["Autel"]),
    ("Statue", "bleu", "MMB", 4, ["Théâtre"]),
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
AGE_3 = [
    ("Panthéon", "bleu", "AAMYTV", 7, ["Temple"]),
    ("Jardins", "bleu", "AAB", 5, ["Statue"]),
    ("Hôtel de ville", "bleu", "PPMV", 6, []),
    ("Palace", "bleu", "BPAMVYT", 8, []),
    ("Sénat", "bleu", "BBPM", 6, ["Bibliothèque"]),
    ("Port", "jaune", "BMT", None, ["Forum"]),
    ("Phare", "jaune", "PV", None, ["Caravansérail"]),
    ("Arène", "jaune", "PPM", None, ["Dispensaire"]),
    ("Fortifications", "rouge", "MMMP", 3, ["Muraille"]),
    ("Arsenal", "rouge", "BBMT", 3, []),
    ("Atelier de siège", "rouge", "AAAB", 3, ["Laboratoire"]),
    ("Loge", "vert", "AAYT", "compas", ["Dispensaire"]),
    ("Observatoire", "vert", "MMVT", "rouage", ["Laboratoire"]),
    ("Université", "vert", "BBYV", "tablette", ["Bibliothèque"]),
    ("Académie", "vert", "PPPV", "compas", ["École"]),
    ("Étude", "vert", "BYT", "rouage", ["École"]),
]
# 5 guildes sur 10 sont tirées au hasard à 3 joueurs (nombre de joueurs + 2)
GUILDES = [
    ("Guilde des travailleurs", "violet", "MMAPB", None, []),
    ("Guilde des artisans", "violet", "MMPP", None, []),
    ("Guilde des commerçants", "violet", "TYV", None, []),
    ("Guilde des philosophes", "violet", "AAATY", None, []),
    ("Guilde des espions", "violet", "AAAV", None, []),
    ("Guilde des stratèges", "violet", "MMPT", None, []),
    ("Guilde des armateurs", "violet", "BBBYV", None, []),
    ("Guilde des scientifiques", "violet", "BBMMY", None, []),
    ("Guilde des magistrats", "violet", "BBBPT", None, []),
    ("Guilde des bâtisseurs", "violet", "PPAAV", None, []),
]
NB_GUILDES_EN_JEU = 5

# (nom, ressource de départ, [(coût, points, effet)] par étage)
MERVEILLES = [
    ("Gizeh", "P", [("PP", 3, ""), ("BBB", 5, ""), ("PPPP", 7, "")]),
    ("Rhodes", "M", [("BB", 3, ""), ("AAA", 0, "boucliers"), ("MMMM", 7, "")]),
    ("Alexandrie", "V", [("PP", 3, ""), ("MM", 0, "brun_au_choix"), ("VV", 7, "")]),
    ("Éphèse", "Y", [("PP", 3, ""), ("BB", 0, "neuf_pieces"), ("YY", 7, "")]),
    ("Babylone", "A", [("AA", 3, ""), ("BBB", 0, "science"), ("AAAA", 7, "")]),
    ("Olympie", "B", [("BB", 3, ""), ("PP", 0, "gratuite"), ("MM", 7, "")]),
    ("Halicarnasse", "T", [("AA", 3, ""), ("MMM", 0, "defausse"), ("TT", 7, "")]),
]

CARTES = AGE_1 + AGE_2 + AGE_3 + GUILDES
NC = len(CARTES)
NOMS = [c[0] for c in CARTES]
ID = {n: i for i, n in enumerate(NOMS)}
AGE_DE = np.array([0] * 21 + [1] * 21 + [2] * 26, np.int64)
PREMIERE_GUILDE = 58
COULEUR = np.array([COULEURS.index(c[1]) for c in CARTES], np.int64)


def _cout(texte):
    return [texte.count(x) for x in LETTRES]


COUT = np.array([_cout(c[2]) for c in CARTES], np.int64)
COUT_PIECES = np.array([c[2].count("$") for c in CARTES], np.int64)
PROD = np.array(
    [_cout(c[3]) if c[1] in ("brun", "gris") and "/" not in c[3] else [0] * 7 for c in CARTES],
    np.int64,
)
POINTS = np.array([c[3] if c[1] == "bleu" else 0 for c in CARTES], np.int64)
BOUCLIERS = np.array([c[3] if c[1] == "rouge" else 0 for c in CARTES], np.int64)
SYMBOLE = np.array([SYMBOLES.index(c[3]) if c[1] == "vert" else -1 for c in CARTES], np.int64)
CHAINE = np.array([[ID[n] for n in c[4]] + [-1] * (2 - len(c[4])) for c in CARTES], np.int64)
# Même bâtiment présent dans deux âges : on ne peut pas construire les deux.
JUMELLE = np.full(NC, -1, np.int64)
for _n in ("Métier à tisser", "Verrerie", "Presse"):
    JUMELLE[ID[_n + " I"]], JUMELLE[ID[_n + " II"]] = ID[_n + " II"], ID[_n + " I"]

NOMS_MERVEILLES = [m[0] for m in MERVEILLES]
M_PROD = np.array([_cout(m[1]) for m in MERVEILLES], np.int64)
M_COUT = np.array([[_cout(e[0]) for e in m[2]] for m in MERVEILLES], np.int64)
M_POINTS = np.array([[e[1] for e in m[2]] for m in MERVEILLES], np.int64)
EFFETS = ["", "boucliers", "brun_au_choix", "neuf_pieces", "science", "gratuite", "defausse"]
M_EFFET = np.array([[EFFETS.index(e[2]) for e in m[2]] for m in MERVEILLES], np.int64)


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
