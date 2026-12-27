// Worker : joue la suite de la partie, chaque coup dans les mêmes tirages.
'use strict';
importScripts('donnees.js', 'modele.js', 'moteur.js');
onmessage = ({ data: { id, e, coups, mondes, temp, biais } }) => {
  postMessage({ id, res: simuler(e, coups, mondes, temp, biais) });
};
