// Suivi d'une vraie partie, vue par le joueur 0 : on ne connaît que ce qui est visible à table.
// Joueurs dans l'ordre des voisins de gauche : 0 moi, 1 à gauche, (2 en face), dernier à droite.
/* global D ; s’appuie sur moteur.js */
'use strict';
const ETAGE = 'etage', JETE = 'jete';

function creerPartie(merveilles, age = 0, tour = 0) {
  const N = merveilles.length, e = { N, loc: new Int8Array(NC).fill(SOUS), J: new Int32Array(N * NJ), age, tour, K: new Int8Array(N * NC).fill(-1) };
  for (let c = 0; c < NC; c++) e.loc[c] = D.min_joueurs[c] > N ? ABSENTE : D.age[c] > age ? PIOCHE : SOUS;
  merveilles.forEach((w, p) => {
    const b = p * NJ; e.J[b + MERV] = w; e.J[b + PIECES] = 3;
    for (let r = 0; r < 7; r++) e.J[b + RES + r] = D.merveilles[w].prod[r];
  });
  return e;
}
const copies = (e, nom) => D.noms.flatMap((x, c) => x === nom && e.loc[c] !== ABSENTE ? [c] : []);
// Noms des cartes d'un âge encore possibles, avec le nombre d'exemplaires restants
function restantes(e, age) {
  const r = new Map();
  for (let c = 0; c < NC; c++)
    if (D.age[c] === age && e.loc[c] !== ABSENTE && !batie(e.loc[c])) r.set(D.noms[c], (r.get(D.noms[c]) || 0) + 1);
  return r;
}
// Où est passée la carte ? Exemplaire le plus probable pour la main s
function exemplaire(e, nom, s, pris = []) {
  const rang = c => e.K[c] === s ? 0 : e.K[c] === -1 ? 1 : 2;
  return copies(e, nom).filter(c => !batie(e.loc[c]) && !pris.includes(c)).sort((a, b) => rang(a) - rang(b))[0];
}
function definirMain(e, noms) {
  const s = mainDe(0, e.age, e.tour, e.N), ids = [];
  for (const n of noms) { const c = exemplaire(e, n, s, ids); if (c === undefined) throw Error(n + ' est déjà sortie'); ids.push(c); }
  for (let c = 0; c < NC; c++) {
    if (ids.includes(c)) { e.loc[c] = s; e.K[c] = s; continue; }
    if (e.loc[c] === s) e.loc[c] = SOUS;
    if (e.K[c] === s && !batie(e.loc[c])) { e.K[c] = -2; e.loc[c] = DEFAUSSE; }
  }
  return ids;
}
const maMain = e => { const s = mainDe(0, e.age, e.tour, e.N), l = []; for (let c = 0; c < NC; c++) if (e.loc[c] === s) l.push(c); return l; };
// Cartes déjà vues dans la main que je reçois
const vuesDansMaMain = e => { const s = mainDe(0, e.age, e.tour, e.N), l = []; for (let c = 0; c < NC; c++) if (e.K[c] === s && !batie(e.loc[c])) l.push(c); return l; };
const vuesChez = (e, q) => { const s = mainDe(q, e.age, e.tour, e.N), l = []; for (let c = 0; c < NC; c++) if (e.K[c] === s && !batie(e.loc[c])) l.push(c); return l; };

// Coup visible d'un adversaire -> [action, payé à gauche, payé à droite], au prix le plus bas
function coupAdverse(e, q, quoi) {
  const b = q * NJ, et = D.merveilles[e.J[b + MERV]].etages;
  if (quoi === JETE) return [-8 + JETER, 0, 0];
  if (quoi === ETAGE) {
    if (e.J[b + ETAGES] >= et.length) throw Error('Merveille déjà terminée');
    const t = achat(e, q, et[e.J[b + ETAGES]].cout, 0);
    return [-8 + MERVEILLE, t < 999 ? aG : 0, t < 999 ? aD : 0];
  }
  const c = exemplaire(e, quoi, mainDe(q, e.age, e.tour, e.N), maMain(e));
  if (c === undefined) throw Error(quoi + ' est déjà sortie');
  if (dejaConstruite(e.loc, q, c)) throw Error('Ce joueur a déjà ' + quoi);
  if (D.sans_cout[c] || parChainage(e.loc, q, c)) return [c * 8, 0, 0];
  if (achat(e, q, D.cout[c], 0) + D.cout_pieces[c] > 0 && gratuite(e, q, c)) return [c * 8 + GRATUIT, 0, 0];
  const t = achat(e, q, D.cout[c], 0);
  return [c * 8, t < 999 ? aG : 0, t < 999 ? aD : 0];
}
// Pose les coups de tout le monde. Renvoie {septieme, reprise} : joueurs à qui il reste un choix, ou -1
function finaliser(e, coups) {
  let reprise = -1;
  coups.forEach(([a, g, d], p) => {
    poser(e, p, a, g, d);
    const c = a >> 3, mode = a & 3;
    if (c >= 0) e.K[c] = -2;
    if (mode === MERVEILLE && D.merveilles[e.J[p * NJ + MERV]].etages[e.J[p * NJ + ETAGES] - 1].defausse) reprise = p;
  });
  coups.forEach(([a, g, d], p) => encaisser(e, p, a, g, d));
  for (let p = 0; p < e.N; p++) if (e.J[p * NJ + PIECES] < 0) e.J[p * NJ + PIECES] = 0; // oubli à la saisie
  return { septieme: joueDouble(e), reprise };
}
function jouerEnPlus(e, p, coup) {
  poser(e, p, ...coup); encaisser(e, p, ...coup);
  if (coup[0] >> 3 >= 0) e.K[coup[0] >> 3] = -2;
}
function passer(e) { // tour suivant ; renvoie true si la partie est finie
  if (e.tour < 5) { e.tour++; return false; }
  guerre(e);
  if (e.age === 2) return true;
  e.age++; e.tour = 0; e.K.fill(-1);
  for (let c = 0; c < NC; c++) if (e.loc[c] !== ABSENTE && !batie(e.loc[c])) e.loc[c] = D.age[c] > e.age ? PIOCHE : SOUS;
  return false;
}
// ---- Corrections à la main
function ajouterCarte(e, p, nom) {
  const c = copies(e, nom).find(x => !batie(e.loc[x]));
  if (c === undefined || dejaConstruite(e.loc, p, c)) throw Error(nom + ' est déjà posée');
  poserCarte(e, p, c); e.K[c] = -2;
}
function retirerCarte(e, p, c) {
  const { J } = e, b = p * NJ;
  e.loc[c] = SOUS; e.K[c] = -1;
  J[b + COUL + D.couleur[c]]--; J[b + BOUCL] -= D.boucliers[c]; J[b + PTS_BLEU] -= D.points[c];
  if (D.symbole[c] >= 0) J[b + SCI + D.symbole[c]]--;
  if (c === G_SCIENCE) J[b + JOKER]--;
  for (let r = 0; r < 7; r++) J[b + RES + r] -= D.prod[c][r];
}
function changerEtages(e, p, n) {
  const b = p * NJ, et = D.merveilles[e.J[b + MERV]].etages;
  if (n < 0 || n > et.length) return;
  const signe = n > e.J[b + ETAGES] ? 1 : -1, x = et[Math.min(n, e.J[b + ETAGES])];
  if (n === e.J[b + ETAGES]) return;
  e.J[b + ETAGES] = n; e.J[b + BOUCL] += signe * (x.bouclier || 0); e.J[b + JOKER] += signe * (x.science || 0);
}
// ---- Pourquoi ce coup ? Des faits vérifiables, calculés sur la position
function raisons(e, [a, g, d]) {
  const c = a >> 3, mode = a & 3, f = copie(e), N = e.N, r = [], avant = score(e, 0);
  poser(f, 0, a, g, d); encaisser(f, 0, a, g, d);
  const gain = score(f, 0) - avant;
  if (gain) r.push(`${gain > 0 ? '+' : '−'}${Math.abs(gain)} point${Math.abs(gain) > 1 ? 's' : ''} tout de suite`);
  const pc = f.J[PIECES] - e.J[PIECES];
  if (pc > 0) r.push(`+${pc} pièces`);
  for (const [v, ou] of [[1, 'à gauche'], [N - 1, 'à droite']]) {
    const x = Math.sign(e.J[BOUCL] - e.J[v * NJ + BOUCL]), y = Math.sign(f.J[BOUCL] - f.J[v * NJ + BOUCL]);
    if (y > x) r.push(y > 0 ? `prend l’avantage militaire ${ou}` : `égalise à la guerre ${ou}`);
  }
  if (mode === CONSTRUIRE || mode === GRATUIT) {
    if (mode === CONSTRUIRE && !D.sans_cout[c] && parChainage(e.loc, 0, c)) r.push('gratuite par chaînage');
    if (mode === GRATUIT) r.push('gratuite grâce à ta merveille');
    if (D.symbole[c] >= 0) {
      const s = [0, 1, 2].map(i => f.J[SCI + i]);
      if (Math.min(...s) > Math.min(e.J[SCI], e.J[SCI + 1], e.J[SCI + 2])) r.push('complète un trio de symboles');
      else r.push(`symbole ${['compas', 'rouage', 'tablette'][D.symbole[c]]} n° ${s[D.symbole[c]]}`);
    }
    const suite = new Set();
    for (let x = 0; x < NC; x++) if (e.loc[x] !== ABSENTE && D.age[x] > e.age && D.chaine[x].some(y => y === c || y === D.jumelle[c])) suite.add(D.noms[x]);
    if (suite.size) r.push('rendra gratuit : ' + [...suite].join(', '));
  }
  if (e.tour < 5 && c >= 0) {
    const q = e.age === 1 ? N - 1 : 1; // qui reçoit ma main
    if (peutBatir(e, q, c)) r.push(`tu ne la laisses pas au voisin de ${q === 1 ? 'gauche' : 'droite'}, qui peut la construire`);
  }
  return r;
}
if (typeof module !== 'undefined') module.exports = { creerPartie, definirMain, coupAdverse, finaliser, jouerEnPlus, passer, raisons };
