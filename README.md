# 7 Wonders : une IA qui cherche à gagner

Un simulateur complet de 7 Wonders, une IA qui a appris en jouant contre elle-même, et un
conseiller : tu décris ta situation, il te donne ta chance de gagner pour chaque coup possible.

## Le cadre

| Question | Choix |
|---|---|
| Jeu | 7 Wonders, **deuxième édition (2020)**, 3 ou 4 joueurs, faces **jour et nuit**, sans extension |
| But de l'IA | **Finir premier.** Pas « marquer beaucoup » : une partie gagnée 45 à 44 vaut 1, une partie perdue 60 à 61 vaut 0 |
| Égalité | Le plus de pièces gagne ; si c'est encore égal, victoire partagée |
| Ce que voit l'IA | Seulement ce qu'un joueur attentif sait : les cartes posées, sa main, et les mains qu'elle a déjà vues passer |
| Coups possibles | Construire, bâtir un étage de merveille, défausser, et les pouvoirs des merveilles (constructions gratuites d'Olympie, 7e carte de Babylone, défausse d'Halicarnasse) |
| Niveau de référence | À 4 joueurs, 25 % de victoires = même niveau que les adversaires (33 % à 3) |

## À table, sur téléphone

La page `web/` fait tout dans le navigateur : tu touches tes cartes, elle simule des fins de partie
et classe tes coups, puis tu indiques ce que les autres ont posé. Elle retient les mains vues,
compte les pièces, les guerres et les points. L'onglet « Fiche de stratégie » résume l'analyse.

Pour l'essayer sur un ordinateur : `python -m http.server -d web`, puis http://localhost:8000.

## En ligne de commande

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
python -m septmerveilles partie --contre ia --merveille "Gizeh jour"
```

Les autres commandes : `evaluer` (niveau de l'IA), `analyser` (quelles cartes font gagner),
`entrainer` (nouvel entraînement). Le premier lancement prend une minute ou deux de compilation.

### Décrire une situation

```json
{
  "age": 2,
  "tour": 2,
  "moi": {
    "merveille": "Gizeh jour",
    "pieces": 4,
    "etages": 1,
    "points_guerre": 0,
    "defaites": 1,
    "cartes": ["Chantier", "Presse I", "Scriptorium"]
  },
  "voisin_gauche": {"merveille": "Rhodes nuit", "pieces": 5, "cartes": ["Filon", "Caserne"],
                    "style": "militaire"},
  "en_face": {"merveille": "Babylone jour", "pieces": 3, "cartes": ["Officine", "Taverne"],
              "style": "science", "niveau": "fort"},
  "voisin_droite": {"merveille": "Éphèse jour", "pieces": 6, "cartes": ["Cavité", "Bains"]},
  "main": ["Laboratoire", "École", "Écuries", "Temple", "Fonderie", "Vignoble"],
  "vues_chez_droite": ["Champs de tir", "Statue"]
}
```

- À 3 joueurs, enlève simplement `en_face`.
- `style` (facultatif) : `equilibre`, `science`, `militaire`, `civil`, `merveille`, `commerce`.
  `niveau` : `debutant`, `moyen` (par défaut), `fort`. Les simulations font jouer les autres ainsi.
- La merveille se note avec sa face : `Gizeh jour` ou `Gizeh nuit`.
- `tour` va de 1 à 6 ; la main a donc 7 cartes au tour 1 et 2 au tour 6.
- `points_guerre` : total des jetons de victoire (+1, +3, +5). `defaites` : nombre de jetons -1.
- Facultatif : `vues_chez_gauche`, `vues_en_face` et `vues_chez_droite`, les cartes que tu sais être dans leurs
  mains ; `defausse`, les cartes que tu sais
  défaussées ; `sous_ma_merveille`, celles qui t'ont servi à bâtir tes étages.
- Les cartes grises portent leur âge : `Presse I`, `Presse II`. Accents et majuscules sont
  facultatifs. Tous les noms sont dans `septmerveilles/donnees.py`.

## Comment ça marche

1. **Simulateur** (`moteur.py`) : environ 700 parties d'IA à 4 joueurs par seconde sur 4 cœurs.
2. **Réseau** (`reseau.py`) : regarde la position après un coup et estime la chance de gagner.
3. **Apprentissage** (`entrainement.py`) : l'IA joue contre elle-même, puis le réseau est corrigé
   pour que ses prédictions collent aux victoires et aux défaites réelles. Une partie sur deux
   l'oppose à des joueurs aux styles et aux niveaux variés.
4. **Conseiller** (`conseil.py`) : fige la partie, retire au sort les cartes que tu ne connais
   pas, et joue la suite des milliers de fois pour chaque coup. Tous les coups sont comparés dans
   les mêmes tirages.
5. **Analyse** (`analyse.py`) : même principe sur des milliers de positions, pour mesurer ce qui
   *cause* la victoire et pas seulement ce qui l'accompagne.

## Résultats

<!--RESULTATS-->

Le détail par carte et par situation est dans [`resultats/analyse_4_joueurs.md`](resultats/analyse_4_joueurs.md).

## Limites

- Les pourcentages supposent que les autres jouent comme des IA du style et du niveau choisis ; face à des humains, l'ordre des coups est plus fiable que le chiffre exact.
- Les données viennent du wiki 7-wonders.fandom.com. Les 14 plateaux ont été comparés à leurs
  photos ; les cartes, elles, reposent sur le texte du wiki. En cas d'écart avec ta boîte,
  corrige `donnees.py` et relance `entrainer`.
- Quand on ne voit pas à qui un adversaire achète, la page suppose le prix le plus bas. Corrige ses
  pièces avec + et − si besoin.
- Le moteur existe en double, en Python et en JavaScript. `tests/test_web.py` vérifie qu'ils sont
  identiques ; après un changement de cartes ou de réseau, lance `python -m septmerveilles web`.
