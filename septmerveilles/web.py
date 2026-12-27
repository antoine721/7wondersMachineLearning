"""Exporte les cartes et le réseau vers web/ pour la page qui tourne dans le navigateur."""
import base64
import json
from pathlib import Path

import numpy as np

from . import donnees as d
from .partie import NIVEAUX, STYLES

WEB = Path(__file__).resolve().parent.parent / "web"


def donnees_js():
    merveilles = [{
        "nom": nom, "prod": d.M_PROD[i].tolist(),
        "etages": [{"cout": d._cout(c), "points": p, **effets} for c, p, effets in etages],
    } for i, (nom, _, etages) in enumerate(d.MERVEILLES)]
    x = {
        "noms": d.NOMS, "age": d.AGE_DE, "min_joueurs": d.MIN_JOUEURS, "couleur": d.COULEUR,
        "cout": d.COUT, "cout_pieces": d.COUT_PIECES, "sans_cout": d.SANS_COUT, "prod": d.PROD,
        "points": d.POINTS, "boucliers": d.BOUCLIERS, "symbole": d.SYMBOLE, "jumelle": d.JUMELLE,
        "nom_id": d.NOM_ID, "nn": d.NN, "premiere_guilde": d.PREMIERE_GUILDE,
        "chaine": [[int(c) for c in l if c >= 0] for l in d.CHAINE], "merveilles": merveilles,
    }
    x = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in x.items()}
    return "self.D=" + json.dumps(x, ensure_ascii=False, separators=(",", ":")) + ";\n"


def modele_js(net):
    poids = [base64.b64encode(p.astype("<f2").tobytes()).decode() for p in net]
    return "self.MODELE=" + json.dumps({"poids": poids}, separators=(",", ":")) + ";\n"


def fiche_js():
    """Analyse à 4 joueurs et conseils rédigés à partir d'elle (web/conseils.txt)."""
    analyse = WEB.parent / "resultats" / "analyse_4_joueurs.json"
    conseils = WEB / "conseils.txt"
    x = {"styles_ia": STYLES, "niveaux_ia": NIVEAUX,
         "analyse": json.loads(analyse.read_text()) if analyse.exists() else None,
         "conseils": conseils.read_text().splitlines() if conseils.exists() else []}
    return "self.FICHE=" + json.dumps(x, ensure_ascii=False, separators=(",", ":")) + ";\n"


def exporter(net, dossier=WEB):
    Path(dossier, "donnees.js").write_text(donnees_js())
    Path(dossier, "modele.js").write_text(modele_js(net))
    Path(dossier, "fiche.js").write_text(fiche_js())
