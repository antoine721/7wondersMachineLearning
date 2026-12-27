"""Ligne de commande : python -m septmerveilles --help"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import moteur as m
from .conseil import conseiller, lire_situation, nom_action, noter
from .donnees import NOMS, NOMS_MERVEILLES, merveille
from .partie import IA, NOMS_JOUEURS, choisir, tour_complet
from .reseau import MAX_ACTIFS, charger

MODELE = Path(__file__).resolve().parent.parent / "modeles" / "ia.npz"


def afficher_conseil(lignes):
    print(f"\n  {'chance de gagner':<18}{'coup'}")
    for i, x in enumerate(lignes):
        barre = "█" * round(20 * x["victoire"])
        # Un écart plus petit que l'incertitude n'est pas une vraie différence
        egal = i > 0 and x["retard_sur_le_meilleur"] <= x["incertitude"]
        achat = x["paye_gauche"] + x["paye_droite"]
        print(f"  {100 * x['victoire']:5.1f} %  {barre:<20} {x['coup']}"
              + (f"  [achats : {x['paye_gauche']} à gauche, {x['paye_droite']} à droite]"
                 if achat else "") + ("  ≈ à égalité avec le 1er" if egal else ""))


def cmd_conseil(o, net):
    texte = sys.stdin.read() if o.situation == "-" else Path(o.situation).read_text()
    lignes = conseiller(lire_situation(json.loads(texte)), 0, net, o.essais, o.candidats)
    if o.json:
        print(json.dumps(lignes, ensure_ascii=False, indent=2))
    else:
        afficher_conseil(lignes)


def cmd_partie(o, net):
    """Une partie commentée. Joueur 0 = « Moi », suivi à la loupe."""
    m.graine(o.graine)
    adv = NOMS_JOUEURS.index(o.contre)
    loc, J, G, K = m.nouvelle_partie(merveille(o.merveille) if o.merveille else -1, -1, -1)
    noms = ["Moi", "Gauche", "Droite"]
    for p in range(3):
        print(f"{noms[p]:<7}: {NOMS_MERVEILLES[J[p, m.MERV]]:<18}"
              f"({'ia' if p == 0 else o.contre})")
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes = np.empty(m.MAX_ACTIONS)
    idx, val = np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    fini = False
    while not fini:
        print(f"\n=== Âge {G[0] + 1}, tour {G[1] + 1} ===")
        s = m.main_de(0, G[0], G[1])
        print("Ma main : " + ", ".join(NOMS[c] for c in np.flatnonzero(loc == s)))
        A, X, Y = (np.empty(3, np.int64) for _ in range(3))
        for p in range(3):
            if p == 0 and o.essais:
                l = conseiller((loc, J, G, K), 0, net, o.essais, 5, o.graine + 1)
                A[p], X[p], Y[p] = l[0]["action"], l[0]["paye_gauche"], l[0]["paye_droite"]
                top = [(x["victoire"], x["coup"]) for x in l[:3]]
            elif p == 0:
                a, paye, pr = noter((loc, J, G, K), 0, net)
                A[p], X[p], Y[p] = a[0], paye[0][0], paye[0][1]
                top = [(pr[i], nom_action(a[i], J[0, m.ETAGES])) for i in range(min(3, len(a)))]
            else:
                i, _ = choisir(loc, J, G, K, p, adv, net, 0.0, act, pg, pd, notes, idx, val)
                A[p], X[p], Y[p] = act[i], pg[i], pd[i]
        for i, (x, coup) in enumerate(top):
            print(f"  {'->' if i == 0 else '  '} {100 * x:4.0f} %  {coup}")
        for p in (1, 2):
            print(f"  {noms[p]} : {nom_action(A[p], J[p, m.ETAGES])}")
        etages = J[:, m.ETAGES].copy()
        sept, c = tour_complet(loc, J, G, K, A, X, Y, [IA, adv, adv], net)
        if sept >= 0:
            p = m.joue_double(J, G)
            avant = etages[p] + (A[p] % 4 == m.MERVEILLE)
            print(f"  {noms[p]} joue aussi sa 7e carte : {nom_action(sept, avant)}")
        if c >= 0:
            p = next(q for q in range(3) if J[q, m.MERV] // 2 == 6)
            print(f"  {noms[p]} récupère dans la défausse : {NOMS[c]}")
        dernier = G[1] == 5
        fini = m.fin_de_tour(loc, J, G, K)
        if dernier:
            print("  Guerre : " + ", ".join(
                f"{noms[p]} {J[p, m.VICT] - J[p, m.DEFAITES]:+d}" for p in range(3)))
    print(f"\n{'':<8}guerre trésor merv. civil science comm. guildes  TOTAL")
    s, w = np.empty(7, np.int64), np.empty(3)
    m.parts_de_victoire(loc, J, w)
    for p in range(3):
        t = m.score(loc, J, p, s)
        print(f"{noms[p]:<8}" + "".join(f"{x:>6} " for x in s)
              + f"{t:>8}" + ("  <- gagne" if w[p] == 1 else "  <- égalité" if w[p] else ""))


def main():
    a = argparse.ArgumentParser(prog="septmerveilles", description="IA pour 7 Wonders, 3 joueurs")
    a.add_argument("--modele", default=MODELE, help="réseau entraîné (.npz)")
    s = a.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("conseil", help="meilleur coup pour une situation décrite en JSON")
    x.add_argument("situation", help="fichier JSON, ou - pour l'entrée standard")
    x.add_argument("--essais", type=int, default=2000, help="fins de partie jouées par coup")
    x.add_argument("--candidats", type=int, default=8, help="nombre de coups comparés")
    x.add_argument("--json", action="store_true")
    x = s.add_parser("partie", help="simuler une partie commentée")
    x.add_argument("--contre", choices=["hasard", "glouton", "expert", "ia"], default="ia")
    x.add_argument("--merveille", help='ma merveille et sa face, ex. "Gizeh nuit"')
    x.add_argument("--graine", type=int, default=1, help="autre nombre = autre partie")
    x.add_argument("--essais", type=int, default=400,
                   help="fins de partie jouées par coup (0 = avis direct du réseau)")
    s.add_parser("evaluer", help="taux de victoire contre les bots de référence")
    x = s.add_parser("analyser", help="quelles cartes font gagner, et quand")
    x.add_argument("--positions", type=int, default=3000)
    x.add_argument("--essais", type=int, default=60)
    x.add_argument("--dossier", default="resultats")
    x = s.add_parser("entrainer", help="entraîner un nouveau réseau")
    x.add_argument("--minutes", type=float, default=40)
    x.add_argument("--sortie", default="modeles/nouveau.npz")
    x.add_argument("--reprendre", action="store_true", help="partir du modèle actuel")
    o = a.parse_args()
    if o.cmd == "entrainer":
        from .entrainement import entrainer
        entrainer(o.minutes, o.sortie, charger(o.modele) if o.reprendre else None)
        return
    net = charger(o.modele)
    try:
        if o.cmd == "conseil":
            cmd_conseil(o, net)
        elif o.cmd == "partie":
            cmd_partie(o, net)
        elif o.cmd == "evaluer":
            from .entrainement import bilan
            print("Victoires contre deux adversaires identiques (33,3 % = même niveau)")
            for nom, (t, marge) in bilan(net).items():
                print(f"  {nom:<8} {t:5.1f} % ± {marge:.1f}")
        else:
            from .analyse import analyser
            analyser(net, o.positions, o.essais, o.dossier)
            print(f"Écrit dans {o.dossier}/analyse.md et analyse.json")
    except (ValueError, OSError) as e:
        sys.exit(f"Erreur : {e}")


if __name__ == "__main__":
    main()
