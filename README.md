# 7 Wonders : une IA qui cherche à gagner

Un simulateur complet de 7 Wonders, une IA qui a appris en jouant contre elle-même, et un
conseiller : tu décris ta situation, il te donne ta chance de gagner pour chaque coup possible.

## Le cadre

| Question | Choix |
|---|---|
| Jeu | 7 Wonders de base, **première édition**, 3 joueurs, faces A, sans extension |
| But de l'IA | **Finir premier.** Pas « marquer beaucoup » : une partie gagnée 45 à 44 vaut 1, une partie perdue 60 à 61 vaut 0 |
| Égalité | Le plus de pièces gagne ; si c'est encore égal, victoire partagée |
| Ce que voit l'IA | Seulement ce qu'un joueur attentif sait : les cartes posées, sa main, et les mains qu'elle a déjà vues passer |
| Coups possibles | Construire, bâtir un étage de merveille, défausser, pouvoirs d'Olympie et d'Halicarnasse |
| Niveau de référence | 33,3 % de victoires = même niveau que les adversaires |

## Utilisation

```bash
pip install -r requirements.txt
```

**Demander conseil.** Copie `exemples/situation.json` et modifie-le :

```bash
python -m septmerveilles conseil exemples/situation.json
```

**Regarder une partie simulée**, avec les 3 meilleurs coups à chaque tour
(`--graine 2`, `3`... pour d'autres parties) :

```bash
python -m septmerveilles partie --contre ia --merveille Gizeh
```

Les autres commandes : `evaluer` (niveau de l'IA), `analyser` (quelles cartes font gagner),
`entrainer` (nouvel entraînement). Le premier lancement prend une minute ou deux de compilation.

### Décrire une situation

```json
{
  "age": 2,
  "tour": 2,
  "moi": {
    "merveille": "Gizeh",
    "pieces": 4,
    "etages": 1,
    "points_guerre": 0,
    "defaites": 1,
    "cartes": ["Chantier", "Presse I", "Scriptorium"]
  },
  "voisin_gauche": {"merveille": "Rhodes", "pieces": 5, "cartes": ["Filon", "Caserne"]},
  "voisin_droite": {"merveille": "Éphèse", "pieces": 6, "cartes": ["Cavité", "Bains"]},
  "main": ["Laboratoire", "École", "Écuries", "Temple", "Fonderie", "Vignoble"],
  "vues_chez_gauche": ["Champs de tir", "Statue"]
}
```

- `tour` va de 1 à 6 ; la main a donc 7 cartes au tour 1 et 2 au tour 6.
- `points_guerre` : total des jetons de victoire (+1, +3, +5). `defaites` : nombre de jetons -1.
- Facultatif : `vues_chez_gauche` et `vues_chez_droite`, les cartes que tu sais être dans leurs
  mains ; `defausse`, les cartes que tu sais défaussées ; `gratuite_utilisee` pour Olympie.
- Les cartes grises portent leur âge : `Presse I`, `Presse II`. Accents et majuscules sont
  facultatifs. Tous les noms sont dans `septmerveilles/donnees.py`.

## Comment ça marche

1. **Simulateur** (`moteur.py`) : environ 1 500 parties d'IA par seconde sur 4 cœurs.
2. **Réseau** (`reseau.py`) : regarde la position après un coup et estime la chance de gagner.
3. **Apprentissage** (`entrainement.py`) : l'IA joue contre elle-même, puis le réseau est corrigé
   pour que ses prédictions collent aux victoires et aux défaites réelles.
4. **Conseiller** (`conseil.py`) : fige la partie, retire au sort les cartes que tu ne connais
   pas, et joue la suite des milliers de fois pour chaque coup. Tous les coups sont comparés dans
   les mêmes tirages.
5. **Analyse** (`analyse.py`) : même principe sur des milliers de positions, pour mesurer ce qui
   *cause* la victoire et pas seulement ce qui l'accompagne.

## Résultats

<!--RESULTATS-->

Le détail par carte et par situation est dans [`resultats/analyse.md`](resultats/analyse.md).

## Limites

- L'IA a appris contre elle-même. Ses pourcentages supposent des adversaires qui jouent comme
  elle ; face à des humains, l'ordre des coups est plus fiable que le chiffre exact.
- La deuxième édition (2020) change des merveilles, des chaînages et des coûts : il faudrait
  adapter `donnees.py` puis réentraîner.
- Les données des cartes viennent de la mémoire du modèle qui a écrit ce code. Une recherche web
  en a confirmé la plupart, par des résumés et non par les règles officielles. Un point reste
  contredit par une liste de fan : le coût de la Guilde des armateurs (ici 3 bois, papyrus,
  verre). À comparer avec tes cartes.
- Quand deux achats coûtent le même prix, le jeu paie d'office le voisin qui a le moins de pièces.
