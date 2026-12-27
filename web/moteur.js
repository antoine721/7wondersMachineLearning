// Portage JavaScript de septmerveilles/{moteur,reseau,partie}.py. Mêmes noms, mêmes règles.
// tests/test_web.py compare les deux sur des milliers de positions : toute modification du
// Python doit être reportée ici. Chargé par la page et par les workers de calcul.
/* global D, MODELE */
'use strict';
const BATIE = 10, DEFAUSSE = 20, SOUS = 21, PIOCHE = 22, ABSENTE = -1;
const PIECES = 0, MERV = 1, ETAGES = 2, VICT = 3, DEFAITES = 4, BOUCL = 5, PTS_BLEU = 6;
const SCI = 7, JOKER = 10, COUL = 11, RES = 18, NJ = 25;
const CONSTRUIRE = 0, MERVEILLE = 1, JETER = 2, GRATUIT = 3;
const BRUN = 0, GRIS = 1, BLEU = 2, JAUNE = 3, ROUGE = 4, VERT = 5, VIOLET = 6;
const NC = D.noms.length, id = n => D.noms.indexOf(n);
const C_FOSSE = id('Fosse argileuse'), C_EXPLOIT = id('Exploitation forestière'),
  C_EXCAV = id('Excavation'), C_CARAV = id('Caravansérail'), C_FORUM = id('Forum'),
  C_EST = id('Comptoir est'), C_OUEST = id('Comptoir ouest'), C_MARCHE = id('Marché'),
  C_VIGNOBLE = id('Vignoble'), C_PORT = id('Port'), C_PHARE = id('Phare'), C_ARENE = id('Arène'),
  C_TAVERNE = id('Taverne'), C_BAZAR = id('Bazar'), C_CHAMBRE = id('Chambre de commerce'),
  G_SCIENCE = id('Guilde des scientifiques'), G0 = D.premiere_guilde;
const CHOIX = [[C_FOSSE, 4 | 8], [C_EXPLOIT, 1 | 2], [C_EXCAV, 2 | 4]]; // masques de ressources

// Hasard reproductible (même graine = même monde pour tous les coups comparés)
let _g = 1;
const graine = n => { _g = n >>> 0; };
const alea = () => { _g = _g + 0x6D2B79F5 | 0; let t = Math.imul(_g ^ _g >>> 15, 1 | _g);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
function melange(a, n = a.length) {
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(alea() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
  return a;
}
const copie = e => ({ N: e.N, loc: e.loc.slice(), J: e.J.slice(), age: e.age, tour: e.tour, K: e.K.slice() });
const batie = x => x >= BATIE && x < DEFAUSSE;
const mainDe = (p, age, tour, N) => age === 1 ? (p + tour) % N : (((p - tour) % N) + N) % N;
const aBati = (loc, p, c) => loc[c] === BATIE + p || (D.jumelle[c] >= 0 && loc[D.jumelle[c]] === BATIE + p);
const dejaConstruite = (loc, p, c) => D.jumelle[c] >= 0 && loc[D.jumelle[c]] === BATIE + p;
const parChainage = (loc, p, c) => D.chaine[c].some(x => aBati(loc, p, x));

const dp = new Int32Array(256), besoin = new Int32Array(8);
let nb = 0, plein = 0;
function source(masque, prix, cote) {
  for (let m = plein; m >= 0; m--) {
    if (dp[m] >= 1e6) continue;
    for (let i = 0; i < nb; i++)
      if (!(m >> i & 1) && masque >> besoin[i] & 1) {
        const v = dp[m] + prix * 100 + cote, k = m | 1 << i;
        if (v < dp[k]) dp[k] = v;
      }
  }
}
let aG = 0, aD = 0; // résultat de achat() : payé à gauche, payé à droite
function achat(e, p, cout, prefere) {
  const { loc, J, N } = e, b = p * NJ, moi = BATIE + p;
  nb = 0; aG = aD = 0;
  for (let r = 0; r < 7; r++) for (let k = cout[r] - J[b + RES + r]; k > 0; k--) besoin[nb++] = r;
  if (!nb) return 0;
  plein = (1 << nb) - 1; dp.fill(1e6, 0, plein + 1); dp[0] = 0;
  for (const [c, m] of CHOIX) if (loc[c] === moi) source(m, 0, 0);
  if (loc[C_CARAV] === moi) source(15, 0, 0);
  if (loc[C_FORUM] === moi) source(112, 0, 0);
  const et = D.merveilles[J[b + MERV]].etages;
  for (let i = 0; i < J[b + ETAGES]; i++) { if (et[i].brun) source(15, 0, 0); if (et[i].gris) source(112, 0, 0); }
  if (dp[plein] === 0) return 0;
  const pg = loc[C_MARCHE] === moi ? 1 : 2, g = (p + 1) % N, d = (p + N - 1) % N, evite = prefere === 0 ? d : g;
  for (const v of [g, d]) {
    const pb = loc[v === g ? C_OUEST : C_EST] === moi ? 1 : 2;
    for (let r = 0; r < 7; r++) {
      let q = 0; for (let i = 0; i < nb; i++) if (besoin[i] === r) q++;
      const prix = r < 4 ? pb : pg;
      for (let k = Math.min(q, J[v * NJ + RES + r]); k > 0; k--) source(1 << r, prix, v === evite ? prix : 0);
    }
    for (const [c, m] of CHOIX) if (loc[c] === BATIE + v) source(m, pb, v === evite ? pb : 0);
  }
  if (dp[plein] >= 1e6) { aG = aD = 999; return 1998; }
  const x = dp[plein] % 100, y = Math.floor(dp[plein] / 100) - x;
  if (evite === d) { aG = y; aD = x; } else { aG = x; aD = y; }
  return aG + aD;
}
function gratuite(e, p, c) {
  const b = p * NJ, et = D.merveilles[e.J[b + MERV]].etages;
  for (let i = 0; i < e.J[b + ETAGES]; i++)
    if ((et[i].couleur && e.J[b + COUL + D.couleur[c]] === 0) || (et[i].premiere && e.tour === 0) ||
        (et[i].derniere && e.tour === 5)) return true;
  return false;
}
function ajouter(liste, c, mode, e, p, cout, fixe) {
  if (achat(e, p, cout, 0) + fixe > e.J[p * NJ + PIECES]) return;
  const g = aG; liste.push([c * 8 + mode, aG, aD]);
  if (g > 0) { achat(e, p, cout, 1); if (aG !== g) liste.push([c * 8 + mode + 4, aG, aD]); }
}
// Liste de [action, payé à gauche, payé à droite]
function actionsLegales(e, p) {
  const { loc, J, N } = e, b = p * NJ, s = mainDe(p, e.age, e.tour, N), et = D.merveilles[J[b + MERV]].etages;
  const etage = [], l = [];
  if (J[b + ETAGES] < et.length) ajouter(etage, 0, MERVEILLE, e, p, et[J[b + ETAGES]].cout, 0);
  for (let c = 0; c < NC; c++) {
    if (loc[c] !== s) continue;
    const ju = D.jumelle[c];
    if (ju >= 0 && ju < c && loc[ju] === s) continue;
    if (!dejaConstruite(loc, p, c)) {
      if (D.sans_cout[c] || parChainage(loc, p, c)) l.push([c * 8, 0, 0]);
      else if (achat(e, p, D.cout[c], 0) + D.cout_pieces[c] > 0 && gratuite(e, p, c)) l.push([c * 8 + GRATUIT, 0, 0]);
      else ajouter(l, c, CONSTRUIRE, e, p, D.cout[c], D.cout_pieces[c]);
    }
    for (const x of etage) l.push([c * 8 + x[0], x[1], x[2]]);
    l.push([c * 8 + JETER, 0, 0]);
  }
  return l;
}
function poserCarte(e, p, c) {
  const { J } = e, b = p * NJ; e.loc[c] = BATIE + p;
  J[b + COUL + D.couleur[c]]++; J[b + BOUCL] += D.boucliers[c]; J[b + PTS_BLEU] += D.points[c];
  if (D.symbole[c] >= 0) J[b + SCI + D.symbole[c]]++;
  if (c === G_SCIENCE) J[b + JOKER]++;
  for (let r = 0; r < 7; r++) J[b + RES + r] += D.prod[c][r];
}
function piecesCarte(e, p, c) {
  const { J, N } = e, b = p * NJ, g = (p + 1) % N * NJ, d = (p + N - 1) % N * NJ;
  if (c === C_TAVERNE) return 5;
  if (c === C_VIGNOBLE) return J[b + COUL] + J[g + COUL] + J[d + COUL];
  if (c === C_BAZAR) return 2 * (J[b + COUL + GRIS] + J[g + COUL + GRIS] + J[d + COUL + GRIS]);
  if (c === C_PORT || D.jumelle[c] === C_PORT) return J[b + COUL];
  if (c === C_CHAMBRE) return 2 * J[b + COUL + GRIS];
  if (c === C_PHARE) return J[b + COUL + JAUNE];
  if (c === C_ARENE) return 3 * J[b + ETAGES];
  return 0;
}
// c = -1 : carte inconnue (posée face cachée par un adversaire)
function poser(e, p, a, g, d) {
  const c = a >> 3, mode = a & 3, { J } = e, b = p * NJ;
  if (mode === JETER) { if (c >= 0) e.loc[c] = DEFAUSSE; return; }
  J[b + PIECES] -= g + d;
  if (mode === MERVEILLE) {
    if (c >= 0) e.loc[c] = SOUS;
    const x = D.merveilles[J[b + MERV]].etages[J[b + ETAGES]++];
    J[b + BOUCL] += x.bouclier || 0; J[b + JOKER] += x.science || 0; return;
  }
  if (mode !== GRATUIT) J[b + PIECES] -= D.cout_pieces[c];
  poserCarte(e, p, c);
}
function encaisser(e, p, a, g, d) {
  const c = a >> 3, mode = a & 3, { J, N } = e, b = p * NJ;
  J[(p + 1) % N * NJ + PIECES] += g; J[(p + N - 1) % N * NJ + PIECES] += d;
  if (mode === JETER) J[b + PIECES] += 3;
  else if (mode === MERVEILLE) J[b + PIECES] += D.merveilles[J[b + MERV]].etages[J[b + ETAGES] - 1].pieces || 0;
  else J[b + PIECES] += piecesCarte(e, p, c);
}
function pointsScience(a, b, c, j) {
  if (!j) return a * a + b * b + c * c + 7 * Math.min(a, b, c);
  return Math.max(pointsScience(a + 1, b, c, j - 1), pointsScience(a, b + 1, c, j - 1), pointsScience(a, b, c + 1, j - 1));
}
const S = new Int32Array(7);
function score(e, p) { // remplit S : militaire, trésor, merveille, civil, science, commerce, guildes
  const { loc, J, N } = e, b = p * NJ, g = (p + 1) % N * NJ, d = (p + N - 1) % N * NJ, moi = BATIE + p;
  const et = D.merveilles[J[b + MERV]].etages, deux = k => J[g + COUL + k] + J[d + COUL + k];
  S[0] = J[b + VICT] - J[b + DEFAITES]; S[1] = Math.floor(J[b + PIECES] / 3); S[2] = 0;
  for (let i = 0; i < J[b + ETAGES]; i++) S[2] += et[i].points;
  S[3] = J[b + PTS_BLEU]; S[4] = pointsScience(J[b + SCI], J[b + SCI + 1], J[b + SCI + 2], J[b + JOKER]);
  S[5] = 0; S[6] = 0;
  if (aBati(loc, p, C_PORT)) S[5] += J[b + COUL];
  if (loc[C_CHAMBRE] === moi) S[5] += 2 * J[b + COUL + GRIS];
  if (loc[C_PHARE] === moi) S[5] += J[b + COUL + JAUNE];
  if (loc[C_ARENE] === moi) S[5] += J[b + ETAGES];
  if (J[b + COUL + VIOLET] > 0) {
    if (loc[G0] === moi) S[6] += deux(BRUN);
    if (loc[G0 + 1] === moi) S[6] += 2 * deux(GRIS);
    if (loc[G0 + 2] === moi) S[6] += deux(JAUNE);
    if (loc[G0 + 3] === moi) S[6] += deux(VERT);
    if (loc[G0 + 4] === moi) S[6] += deux(ROUGE);
    if (loc[G0 + 5] === moi && J[b + ETAGES] === et.length) S[6] += 7;
    if (loc[G0 + 6] === moi) S[6] += J[b + COUL] + J[b + COUL + GRIS] + J[b + COUL + VIOLET];
    if (loc[G0 + 8] === moi) S[6] += deux(BLEU);
    if (loc[G0 + 9] === moi) S[6] += J[b + ETAGES] + J[g + ETAGES] + J[d + ETAGES];
  }
  return S[0] + S[1] + S[2] + S[3] + S[4] + S[5] + S[6];
}
const detailPoints = () => [...S]; // détail du dernier score() calculé
function guerre(e) {
  const { J, N } = e;
  for (let p = 0; p < N; p++) for (const v of [(p + 1) % N, (p + N - 1) % N]) {
    if (J[p * NJ + BOUCL] > J[v * NJ + BOUCL]) J[p * NJ + VICT] += 2 * e.age + 1;
    else if (J[p * NJ + BOUCL] < J[v * NJ + BOUCL]) J[p * NJ + DEFAITES]++;
  }
}
function regarderMain(e, p) {
  const s = mainDe(p, e.age, e.tour, e.N), k = p * NC;
  for (let c = 0; c < NC; c++) { if (e.loc[c] === s) e.K[k + c] = s; else if (e.K[k + c] === s) e.K[k + c] = -2; }
}
function distribuer(e) {
  const cartes = [], gu = [];
  for (let c = 0; c < G0; c++) if (D.age[c] === e.age && D.min_joueurs[c] <= e.N) cartes.push(c);
  if (e.age === 2) {
    for (let i = 0; i < 10; i++) gu.push(G0 + i);
    melange(gu).forEach((c, i) => { if (i < e.N + 2) cartes.push(c); else e.loc[c] = ABSENTE; });
  }
  melange(cartes).forEach((c, i) => { e.loc[c] = i % e.N; });
  e.K.fill(-1); e.tour = 0;
  for (let p = 0; p < e.N; p++) regarderMain(e, p);
}
function joueDouble(e) {
  if (e.tour === 5) for (let p = 0; p < e.N; p++) {
    const et = D.merveilles[e.J[p * NJ + MERV]].etages;
    for (let i = 0; i < e.J[p * NJ + ETAGES]; i++) if (et[i].double) return p;
  }
  return -1;
}
const connue = (e, c) => { for (let q = 0; q < e.N; q++) e.K[q * NC + c] = -2; };
function jouerTour(e, coups) {
  let recup = -1;
  coups.forEach(([a, g, d], p) => {
    poser(e, p, a, g, d);
    const c = a >> 3, mode = a & 3;
    if (mode === CONSTRUIRE || mode === GRATUIT) connue(e, c);
    else {
      e.K[p * NC + c] = -2;
      if (mode === MERVEILLE && D.merveilles[e.J[p * NJ + MERV]].etages[e.J[p * NJ + ETAGES] - 1].defausse) recup = p;
    }
  });
  coups.forEach(([a, g, d], p) => encaisser(e, p, a, g, d));
  if (e.tour === 5) {
    const q = joueDouble(e), m = q < 0 ? -9 : mainDe(q, e.age, 5, e.N);
    for (let c = 0; c < NC; c++) if (e.loc[c] >= 0 && e.loc[c] < BATIE && e.loc[c] !== m) e.loc[c] = DEFAUSSE;
  }
  return recup;
}
function finDeTour(e) {
  if (e.tour === 5) { guerre(e); if (e.age === 2) return true; e.age++; distribuer(e); return false; }
  e.tour++;
  for (let p = 0; p < e.N; p++) regarderMain(e, p);
  return false;
}
function partsDeVictoire(e) {
  const t = [], v = [];
  for (let p = 0; p < e.N; p++) { t.push(score(e, p)); v.push(t[p] * 1000 + e.J[p * NJ + PIECES]); }
  const m = Math.max(...v), n = v.filter(x => x === m).length;
  return [v.map(x => x === m ? 1 / n : 0), t];
}
function tirerMonde(e, p) {
  const { N, age, K } = e, L = copie(e), loc = L.loc, taille = 7 - e.tour, ma = mainDe(p, age, e.tour, N), k = p * NC;
  const pool = [];
  for (let c = 0; c < NC; c++) {
    if (D.age[c] !== age || (e.loc[c] === ABSENTE && c < G0) || batie(e.loc[c]) || e.loc[c] === ma) continue;
    if (K[k + c] === -1) { if (c < G0) pool.push(c); loc[c] = SOUS; }
  }
  if (age === 2) {
    let connues = 0; const inc = [];
    for (let c = G0; c < NC; c++) if (K[k + c] === -1 && !batie(e.loc[c])) inc.push(c); else connues++;
    melange(inc).forEach((c, i) => { if (i < N + 2 - connues) pool.push(c); else loc[c] = ABSENTE; });
  }
  melange(pool); let i0 = 0;
  for (let s = 0; s < N; s++) {
    if (s === ma) continue;
    const vues = [];
    for (let c = 0; c < NC; c++) if (K[k + c] === s && D.age[c] === age && !batie(e.loc[c])) vues.push(c);
    melange(vues).forEach((c, i) => { loc[c] = i < taille ? s : DEFAUSSE; });
    for (let i = vues.length; i < taille && i0 < pool.length; i++) loc[pool[i0++]] = s;
  }
  while (i0 < pool.length) loc[pool[i0++]] = DEFAUSSE;
  let ent = 0; const sorties = [];
  for (let q = 0; q < N; q++) ent += e.J[q * NJ + ETAGES];
  for (let c = 0; c < NC; c++) if (loc[c] === DEFAUSSE || loc[c] === SOUS) {
    if (K[k + c] === -2) { if (loc[c] === SOUS) ent--; } else sorties.push(c);
  }
  melange(sorties).forEach((c, i) => { loc[c] = i < ent ? SOUS : DEFAUSSE; });
  for (let q = 0; q < N; q++) if (q !== p) {
    for (let c = 0; c < NC; c++) L.K[q * NC + c] = batie(loc[c]) ? -2 : -1;
    for (let t = 0; t <= e.tour; t++) {
      const s = mainDe(q, age, t, N);
      for (let c = 0; c < NC; c++) if (loc[c] === s) L.K[q * NC + c] = s;
    }
  }
  return L;
}

// ---- Réseau
const NN = D.nn, NM = D.merveilles.length, PAR = NN + NM + 5 + 38, NF = 4 * PAR + 7 * NN + 18 + 13;
const place = (p, k, N) => [p, (p + 1) % N, (p + N - 1) % N, (p + 2) % N][k];
const idx = new Int32Array(500), val = new Float64Array(500);
let n = 0;
const met = (i, v) => { idx[n] = i; val[n++] = v; };
function peutBatir(e, q, c) {
  if (dejaConstruite(e.loc, q, c)) return false;
  if (D.sans_cout[c] || parChainage(e.loc, q, c)) return true;
  return achat(e, q, D.cout[c], 0) + D.cout_pieces[c] <= e.J[q * NJ + PIECES];
}
function decrire(e, p, kp) { // kp : position dans e.K de ce que p sait
  const { loc, J, N, age, tour, K } = e, projet = [0, 0, 0, 0];
  n = 0;
  for (let k = 0; k < N; k++) {
    const q = place(p, k, N), j = q * NJ; let b = k * PAR;
    for (let c = 0; c < NC; c++) if (loc[c] === BATIE + q) met(b + D.nom_id[c], 1);
    b += NN; const w = J[j + MERV], et = J[j + ETAGES], m = D.merveilles[w].etages;
    met(b + w, 1); b += NM; met(b + et, 1); b += 5;
    const total = score(e, q); let gu = 0;
    for (const v of [(q + 1) % N, (q + N - 1) % N]) {
      if (J[j + BOUCL] > J[v * NJ + BOUCL]) gu += 2 * age + 1; else if (J[j + BOUCL] < J[v * NJ + BOUCL]) gu--;
    }
    projet[k] = total + gu;
    for (let i = 0; i < 7; i++) { met(b + i, S[i] / 10); met(b + 7 + i, J[j + COUL + i] / 4); met(b + 14 + i, J[j + RES + i] / 2); }
    for (let i = 0; i < 4; i++) met(b + 21 + i, J[j + SCI + i] / 2);
    b += 25;
    const or = J[j + PIECES], paye = et < m.length ? achat(e, q, m[et].cout, 0) : 99;
    const a = [Math.min(or, 12) / 6, or / 15, J[j + BOUCL] / 5, J[j + VICT] / 9, J[j + DEFAITES] / 3, total / 30, or < 2 ? 1 : 0,
      Math.min(J[j + SCI], J[j + SCI + 1], J[j + SCI + 2]), J[j + JOKER], gu / 10, projet[k] / 30, paye <= or ? 1 : 0, Math.min(paye, 12) / 6];
    for (let i = 0; i < 13; i++) met(b + i, a[i]);
  }
  let b = 4 * PAR;
  if (tour < 5) {
    const passee = mainDe(p, age, tour, N);
    for (let c = 0; c < NC; c++) {
      if (D.age[c] !== age) continue;
      const x = K[kp + c], nom = D.nom_id[c];
      if (x >= 0) for (let k = 0; k < N; k++) {
        const q = place(p, k, N);
        if (mainDe(q, age, tour + 1, N) !== x) continue;
        met(b + k * NN + nom, 1);
        if (k === 0) { if (peutBatir(e, p, c)) met(b + 4 * NN + nom, 1); }
        else if (x === passee && peutBatir(e, q, c)) met(b + 5 * NN + nom, 1);
      }
      else if (x === -2 && !batie(loc[c])) met(b + 6 * NN + nom, 1);
    }
  }
  b += 7 * NN; met(b + 6 * age + tour, 1); b += 18;
  for (let k = 0; k < 2; k++) {
    const db = J[p * NJ + BOUCL] - J[place(p, k + 1, N) * NJ + BOUCL];
    met(b + 2 * k, Math.sign(db)); met(b + 2 * k + 1, db / 4);
  }
  b += 4; let mieux = -1e9; const t = (6 * age + tour) / 17;
  for (let k = 1; k < N; k++) {
    const x = (projet[0] - projet[k]) / 15; mieux = Math.max(mieux, projet[k]);
    met(b + 2 * k - 2, x); met(b + 2 * k - 1, x * t);
  }
  b += 6; const x = (projet[0] - mieux) / 15;
  met(b, x); met(b + 1, x * t); met(b + 2, x > 0 ? 1 : 0);
}
function demi(b64) { // base64 de float16 -> Float32Array
  const s = atob(b64), r = new Float32Array(s.length / 2);
  for (let i = 0; i < r.length; i++) {
    const h = s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8, ex = h >> 10 & 31, f = h & 1023;
    r[i] = (h >> 15 ? -1 : 1) * (ex ? 2 ** (ex - 15) * (1 + f / 1024) : f * 2 ** -24);
  }
  return r;
}
const [W1, B1, W2, B2, W3, B3] = MODELE.poids.map(demi), H1 = B1.length, H2 = B2.length;
// D'un coup à l'autre, presque rien ne change dans la description : on garde la 1re couche du
// joueur k et on n'ajoute que les différences (exact, et plusieurs fois plus rapide).
const memoire = [0, 1, 2, 3].map(() => ({ f: new Float64Array(NF), h: Float64Array.from(B1), idx: new Int32Array(500), n: 0 }));
const nv = new Float64Array(NF), h2 = new Float32Array(H2);
function evaluer(k) {
  const m = memoire[k], { f, h } = m;
  const change = i => { const v = nv[i] - f[i]; if (v !== 0) { f[i] = nv[i]; const o = i * H1; for (let j = 0; j < H1; j++) h[j] += v * W1[o + j]; } };
  for (let i = 0; i < n; i++) nv[idx[i]] += val[i];
  for (let i = 0; i < m.n; i++) change(m.idx[i]);
  for (let i = 0; i < n; i++) { change(idx[i]); m.idx[i] = idx[i]; }
  for (let i = 0; i < n; i++) nv[idx[i]] = 0;
  m.n = n; h2.set(B2);
  for (let i = 0; i < H1; i++) if (h[i] > 0) { const v = h[i], o = i * H2; for (let j = 0; j < H2; j++) h2[j] += v * W2[o + j]; }
  let y = B3[0]; for (let j = 0; j < H2; j++) if (h2[j] > 0) y += h2[j] * W3[2 * j];
  return y;
}
const T = { N: 0, loc: new Int8Array(NC), J: null, age: 0, tour: 0, K: new Int8Array(NC) };
function noteCoup(e, p, a, g, d) { // logit de P(victoire) après ce coup
  T.N = e.N; T.age = e.age; T.tour = e.tour; T.loc.set(e.loc);
  if (!T.J || T.J.length !== e.J.length) T.J = new Int32Array(e.J.length);
  T.J.set(e.J); T.K.set(e.K.subarray(p * NC, (p + 1) * NC));
  poser(T, p, a, g, d); encaisser(T, p, a, g, d); T.K[a >> 3] = -2;
  decrire(T, p, 0); return evaluer(p);
}
const sorte = a => (a & 3) === MERVEILLE ? 7 : (a & 3) === JETER ? 8 : D.couleur[a >> 3];
function choisir(e, p, temp, biais) {
  const l = actionsLegales(e, p); let m = 0;
  const x = l.map(([a, g, d]) => noteCoup(e, p, a, g, d) + biais[sorte(a)]);
  for (let i = 1; i < x.length; i++) if (x[i] > x[m]) m = i;
  if (temp > 0) {
    const w = x.map(v => Math.exp((v - x[m]) / temp)); let r = alea() * w.reduce((s, v) => s + v, 0);
    for (let i = 0; i < w.length; i++) { r -= w[i]; if (r <= 0) return l[i]; }
  }
  return l[m];
}
// Halicarnasse : note de chaque carte que p pourrait reprendre dans la défausse
function notesDefausse(e, p) {
  const l = [];
  for (let c = 0; c < NC; c++) if (e.loc[c] === DEFAUSSE && !dejaConstruite(e.loc, p, c)) {
    const f = copie(e); poserCarte(f, p, c); f.J[p * NJ + PIECES] += piecesCarte(f, p, c);
    decrire(f, p, p * NC); l.push([c, evaluer(p)]);
  }
  return l.sort((a, b) => b[1] - a[1]);
}
function reprendre(e, p, c) { poserCarte(e, p, c); e.J[p * NJ + PIECES] += piecesCarte(e, p, c); connue(e, c); }
function resoudreTour(e, coups, temp, biais) {
  const r = jouerTour(e, coups), p = joueDouble(e); let sept = -1, carte = -1;
  if (p >= 0) { const x = choisir(e, p, temp[p], biais[p]); sept = x[0]; poser(e, p, ...x); encaisser(e, p, ...x); connue(e, x[0] >> 3); }
  if (r >= 0) { const l = notesDefausse(e, r); if (l.length) { carte = l[0][0]; reprendre(e, r, carte); } }
  return [sept, carte];
}
function derouler(e, temp, biais, jf, coup) {
  for (;;) {
    const coups = [];
    for (let p = 0; p < e.N; p++) coups.push(p === jf ? coup : choisir(e, p, temp[p], biais[p]));
    jf = -1; resoudreTour(e, coups, temp, biais);
    if (finDeTour(e)) return partsDeVictoire(e);
  }
}
// Pour chaque monde (graine) : parts de victoire et écart de points de chaque coup
function simuler(e, coups, mondes, temp, biais) {
  return mondes.map(g => [g, coups.map(coup => {
    graine(g * 7919 + 13);
    const [w, t] = derouler(tirerMonde(e, 0), temp, biais, 0, coup);
    return [w[0], t[0] - Math.max(...t.slice(1))];
  })]);
}
if (typeof module !== 'undefined') module.exports = { actionsLegales, noteCoup, score, S, resoudreTour, finDeTour, tirerMonde, derouler, graine, copie, simuler, joueDouble, choisir, distribuer, NJ, NC, NF };
