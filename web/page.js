// Interface : saisie de la partie, conseil calculé par des workers, fiche de stratégie.
/* global D, FICHE ; s'appuie sur moteur.js et suivi.js */
'use strict';
{
const $ = (q, r = document) => r.querySelector(q), app = $('#app');
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const COUL_NOMS = ['brun', 'gris', 'bleu', 'jaune', 'rouge', 'vert', 'violet'];
const LONG = ['Brunes', 'Grises', 'Bleues', 'Jaunes', 'Rouges', 'Vertes', 'Guildes'], ROMAIN = ['I', 'II', 'III'];
const STYLES = FICHE.styles_ia, NIVEAUX = FICHE.niveaux_ia;
const NOM_STYLE = { equilibre: 'Équilibré', science: 'Science', militaire: 'Militaire', civil: 'Bleu', merveille: 'Merveille', commerce: 'Commerce' };
const NOM_NIVEAU = { debutant: 'Débutant', moyen: 'Moyen', fort: 'Fort' };
const CLE = 'conseiller-7w', villes = D.merveilles.filter((_, i) => i % 2 === 0).map(m => m.nom.replace(' jour', ''));
const places = N => N === 4 ? ['Toi', 'Gauche', 'En face', 'Droite'] : ['Toi', 'Gauche', 'Droite'];
const neuf = () => ({ ecran: 'config', N: 4, w: [0, 2, 8, 6], noms: ['', '', '', ''], styles: Array(4).fill('equilibre'), niveaux: ['fort', 'moyen', 'moyen', 'moyen'], age: 0, tour: 0, sel: [], coups: [], corrige: -1 });
let S = neuf(), passe = [], erreur = '', ageFiche = 0, doigt = false;

const brut = s => ({ ...s, e: s.e && { ...s.e, loc: [...s.e.loc], J: [...s.e.J], K: [...s.e.K] } });
const vif = s => ({ ...s, e: s.e && { ...s.e, loc: Int8Array.from(s.e.loc), J: Int32Array.from(s.e.J), K: Int8Array.from(s.e.K) } });
const photo = () => ({ S: brut(S), passe });
const garder = () => { try { localStorage.setItem(CLE, JSON.stringify(photo())); } catch { /* stockage indisponible */ } };
const memoriser = () => { passe.push(JSON.stringify(brut(S))); if (passe.length > 60) passe.shift(); };
const nomDe = p => p === 0 ? 'Toi' : S.noms[p] || places(S.N)[p];
const couleurDe = nom => COUL_NOMS[D.couleur[D.noms.indexOf(nom)]];
const chance = x => `${(100 * x).toFixed(0)} %`;

// ---- Conseil : fins de partie simulées, réparties sur plusieurs workers
const calcul = { id: 0, ouvriers: null, cands: [], fini: true };
function preparerOuvriers() {
  if (calcul.ouvriers) return;
  calcul.ouvriers = [];
  try {
    const n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
    for (let i = 0; i < n; i++) {
      const o = new Worker('calcul.js');
      o.onmessage = ({ data }) => { if (data.id === calcul.id) { recevoir(data.res); donner(o); } else donner(o); };
      o.onerror = () => { calcul.ouvriers = calcul.ouvriers.filter(x => x !== o); if (!calcul.ouvriers.length) secours(); };
      calcul.ouvriers.push(o);
    }
  } catch { calcul.ouvriers = []; }
}
const travail = () => {
  const vivants = calcul.cands.filter(c => c.vivant), mondes = [calcul.monde++, calcul.monde++];
  calcul.envoi.push(vivants); mondes.forEach(m => calcul.de.set(m, vivants));
  return { id: calcul.id, e: S.e, coups: vivants.map(c => c.coup), mondes, temp: calcul.temp, biais: calcul.biais };
};
function donner(o) { if (!calcul.fini) o.postMessage(travail()); }
function secours() { // pas de worker : calcul par petits morceaux dans la page
  const id = calcul.id;
  const suite = () => { if (calcul.fini || id !== calcul.id) return; const t = travail(); recevoir(simuler(t.e, t.coups, t.mondes.slice(0, 1), t.temp, t.biais)); setTimeout(suite, 10); };
  suite();
}
function lancerConseil() {
  const e = S.e, l = actionsLegales(e, 0).map(coup => ({ coup, p0: 1 / (1 + Math.exp(-noteCoup(e, 0, ...coup))), g: new Map(), pts: 0, vivant: true }));
  l.sort((a, b) => b.p0 - a.p0);
  const vus = {}, MAXI = { [MERVEILLE]: 3, [JETER]: 2 }; // sans quoi l'étage occuperait toute la liste
  const cands = l.filter(c => { const k = c.coup[0] & 3; vus[k] = (vus[k] || 0) + 1; return vus[k] <= (MAXI[k] || 9); }).slice(0, 8);
  Object.assign(calcul, { id: calcul.id + 1, tous: l, cands, monde: 0, de: new Map(), envoi: [], debut: Date.now(), fini: false,
    temp: S.styles.slice(0, S.N).map((_, p) => NIVEAUX[p ? S.niveaux[p] : 'fort']), biais: S.styles.slice(0, S.N).map((s, p) => p ? STYLES[s] : STYLES.equilibre) });
  estimer(); preparerOuvriers();
  if (calcul.ouvriers.length) calcul.ouvriers.forEach(donner); else secours();
}
const arreter = () => { calcul.fini = true; };
function recevoir(res) {
  for (const [m, r] of res) calcul.de.get(m).forEach((c, i) => { c.g.set(m, r[i][0]); c.pts += r[i][1]; });
  estimer();
  if (calcul.cands[0].g.size >= 700 || Date.now() - calcul.debut > 45000) arreter();
  if (S.phase === 'conseil' && S.ecran === 'jeu' && location.hash !== '#fiche' && (calcul.fini || Date.now() - calcul.dessin > 900) && !doigt) dessinerRangs();
}
// L'avis du réseau compte comme 100 simulations : il corrige le hasard des petits échantillons.
function estimer() {
  const l = calcul.cands; let sn = 0, sd = 0;
  for (const c of l) { let s = 0; c.g.forEach(x => { s += x; }); c.n = c.g.size; c.moy = c.n ? s / c.n : 0; sn += c.n; sd += c.n * (c.moy - c.p0); }
  const decalage = sn ? sd / sn : 0;
  for (const c of l) c.est = Math.min(1, Math.max(0, (c.n * c.moy + 100 * (c.p0 + decalage)) / (c.n + 100)));
  l.sort((a, b) => b.est - a.est);
  const m = l[0];
  for (const c of l) { // écart au premier, mesuré dans les mêmes mondes
    let n = 0, s = 0, s2 = 0;
    c.g.forEach((x, k) => { if (m.g.has(k)) { const d = m.g.get(k) - x; n++; s += d; s2 += d * d; } });
    c.err = n > 1 ? Math.sqrt(Math.max(s2 / n - (s / n) ** 2, .02) / (n + 100)) : .05;
    if (c !== m && c.n >= 40 && m.est - c.est > 2.5 * c.err) c.vivant = false;
  }
  m.vivant = true; if (l[1]) l[1].vivant = true;
}

// ---- Morceaux d'affichage
const carte = (nom, n = 0, pris = false, a = 'main') => `<button class="c ${couleurDe(nom)}${pris ? ' pris' : ''}" data-a="${a}" data-n="${esc(nom)}" aria-pressed="${pris}">${esc(nom)}${n > 1 ? `<b>×${n}</b>` : ''}</button>`;
function grille(noms, dessin) { // cartes rangées par couleur
  return COUL_NOMS.map((_, k) => { const l = noms.filter(n => D.couleur[D.noms.indexOf(n)] === k).sort((a, b) => a.localeCompare(b, 'fr')); return l.length ? `<div class="doux">${LONG[k]}</div><div class="cartes">${l.map(dessin).join('')}</div>` : ''; }).join('');
}
const combien = nom => S.sel.filter(x => x === nom).length;
function titreCoup([a, g, d]) {
  const c = a >> 3, mode = a & 3, nom = D.noms[c], paie = [g && `${g} à ${nomDe(1)}`, d && `${d} à ${nomDe(S.N - 1)}`].filter(Boolean).join(', ');
  const t = mode === JETER ? `Défausser ${nom}` : mode === MERVEILLE ? `Étage ${S.e.J[ETAGES] + 1} de ta merveille, avec ${nom}` : `Construire ${nom}`;
  return { t, paie: paie && `Paie ${paie}`, coul: mode === JETER || mode === MERVEILLE ? 'neutre' : COUL_NOMS[D.couleur[c]] };
}

function vueConfig() {
  const cls = S.N === 4 ? ['s-moi large', 's-gauche', 's-face large', 's-droite'] : ['s-moi large', 's-gauche', 's-droite'];
  const siege = p => `<div class="siege ${cls[p]}"><h3>${places(S.N)[p]}</h3>
    ${p ? `<input id="nom${p}" data-c="nom" data-p="${p}" maxlength="14" placeholder="Prénom" aria-label="Prénom" value="${esc(S.noms[p])}">` : ''}
    <select id="ville${p}" data-c="ville" data-p="${p}" aria-label="Merveille">${villes.map((v, i) => `<option value="${i}"${S.w[p] >> 1 === i ? ' selected' : ''}>${v}</option>`).join('')}</select>
    <select id="face${p}" data-c="face" data-p="${p}" aria-label="Face"><option value="0">Face jour</option><option value="1"${S.w[p] & 1 ? ' selected' : ''}>Face nuit</option></select>
    ${p ? choixStyle(p) : ''}</div>`;
  return `<div class="plan" style="margin-top:-20px">${[...Array(S.N).keys()].map(siege).join('')}<div class="rond">${S.N} joueurs</div></div>
  <section class="ligne"><button data-a="nb" data-n="4" aria-pressed="${S.N === 4}">4 joueurs</button><button data-a="nb" data-n="3" aria-pressed="${S.N === 3}">3 joueurs</button><button class="go" data-a="commencer">Commencer la partie</button></section>
  <details${S.age || S.tour ? ' open' : ''}><summary>La partie est déjà commencée</summary><p>Choisis où vous en êtes, puis ajoute les cartes, pièces et étages de chacun avec « Corriger » dans la partie « La table ».</p>
  <div class="ligne"><select id="age" data-c="age" style="width:auto" aria-label="Âge">${ROMAIN.map((r, i) => `<option value="${i}"${S.age === i ? ' selected' : ''}>Âge ${r}</option>`).join('')}</select><select id="tour" data-c="tour" style="width:auto" aria-label="Tour">${[0, 1, 2, 3, 4, 5].map(i => `<option value="${i}"${S.tour === i ? ' selected' : ''}>Tour ${i + 1}</option>`).join('')}</select></div></details>
  <p class="doux" style="margin-top:14px">Deuxième édition (2020), faces jour et nuit, sans extension. Préviens tes amis si tu l’utilises pendant la partie.</p>`;
}
const choixStyle = p => `<div class="ligne style"><select id="style${p}" data-c="style" data-p="${p}" aria-label="Style de jeu">${Object.keys(STYLES).map(s => `<option value="${s}"${S.styles[p] === s ? ' selected' : ''}>${NOM_STYLE[s]}</option>`).join('')}</select><select id="niveau${p}" data-c="niveau" data-p="${p}" aria-label="Niveau">${Object.keys(NOM_NIVEAU).map(s => `<option value="${s}"${S.niveaux[p] === s ? ' selected' : ''}>${NOM_NIVEAU[s]}</option>`).join('')}</select></div>`;

const pas = i => `<div class="pas">${['Ma main', 'Conseil', 'Les autres'].map((t, k) => `<span class="${k === i ? 'ici' : ''}">${t}</span>`).join('')}</div>`;
function vueMain() {
  const e = S.e, il = 7 - e.tour, vues = vuesDansMaMain(e).map(c => D.noms[c]), uniques = [...new Set(vues)], reste = [...restantes(e, e.age).keys()].filter(n => !uniques.includes(n));
  const dessin = n => carte(n, combien(n), combien(n) > 0);
  const toutConnu = vues.length > il || (e.tour >= S.N && vues.length >= il);
  return `${pas(0)}<h2>Quelles cartes as-tu en main ?</h2><p>Touche tes ${il} cartes. Une carte en double : touche-la deux fois.</p>
  ${uniques.length ? `<h3>Déjà vues dans cette main</h3><div class="cartes">${uniques.map(dessin).join('')}</div>` : ''}
  ${toutConnu ? `<details><summary>Toutes les autres cartes</summary>${grille(reste, dessin)}</details>` : grille(reste, dessin)}
  <div class="barre"><span><b>${S.sel.length} / ${il}</b> cartes</span><button class="go" data-a="conseil"${S.sel.length === il ? '' : ' disabled'}>Voir le meilleur coup</button></div>`;
}
function vueConseil() {
  const autres = S.phase === 'conseil' ? calcul.tous.filter(c => !calcul.cands.includes(c)) : [];
  return `${pas(1)}<h2>Tes meilleurs coups</h2><p id="etat" class="doux"></p><ol class="rangs" id="rangs"></ol>
  ${autres.length ? `<details><summary>J’ai joué autre chose</summary><div class="cartes">${autres.map(c => { const t = titreCoup(c.coup); return `<button class="c ${t.coul}" data-a="joue" data-i="${calcul.tous.indexOf(c)}">${esc(t.t)}${t.paie ? `<br>${esc(t.paie)}` : ''}</button>`; }).join('')}</div></details>` : ''}`;
}
function dessinerRangs() {
  const ol = $('#rangs'); if (!ol) return;
  calcul.dessin = Date.now();
  const l = calcul.cands, m = l?.[0]; if (!m) return;
  const total = l.reduce((s, c) => s + c.n, 0), proches = l.filter(c => c !== m && m.est - c.est < 2 * c.err).length;
  $('#etat').textContent = `${total.toLocaleString('fr')} fins de partie jouées${calcul.fini ? '.' : ', le calcul s’affine…'} ${total > 200 ? proches ? `Le premier et ${proches > 1 ? `les ${proches} suivants sont` : 'le suivant sont'} presque à égalité.` : 'Le premier se détache nettement.' : ''}`;
  ol.innerHTML = l.map((c, i) => {
    const t = titreCoup(c.coup), r = i < 4 ? raisons(S.e, c.coup) : [];
    return `<li><div><div class="nom"><i class="${t.coul}"></i>${esc(t.t)}</div>${t.paie ? `<div class="pq">${esc(t.paie)}</div>` : ''}${r.length ? `<div class="pq">${esc(r.join(' ; '))}</div>` : ''}</div>
    <div class="pc">${chance(c.est)}</div><div class="jauge"><div class="${t.coul}" style="width:${100 * c.est}%"></div></div><span class="pq">${i ? `${(100 * (c.est - m.est)).toFixed(1).replace('.', ',')} pts sur le premier (± ${(200 * c.err).toFixed(0)})` : 'chance de gagner contre des IA de ce niveau'}</span><button data-a="joue" data-i="${calcul.tous.indexOf(c)}">Je joue ça</button></li>`;
  }).join('');
}
function vueAutres() {
  const e = S.e, qui = S.coups.findIndex((c, p) => p && c === null), fait = p => { const c = S.coups[p]; return c === ETAGE ? 'un étage de merveille' : c === JETE ? 'une défausse' : c; };
  const recap = S.coups.map((c, p) => p && c !== null ? `<li>${esc(nomDe(p))} : ${esc(fait(p))} <button data-a="refaire" data-p="${p}">Changer</button></li>` : '').join('');
  let corps = '';
  if (qui > 0) {
    const vues = [...new Set(vuesChez(e, qui).map(c => D.noms[c]))], tout = [...restantes(e, e.age).entries()].filter(([n, k]) => k > maMain(e).filter(c => D.noms[c] === n).length + S.coups.filter(x => x === n).length).map(([n]) => n);
    const dessin = n => carte(n, 0, false, 'pose'), v = vues.filter(n => tout.includes(n)), complet = v.length >= 7 - e.tour;
    corps = `<h2>Qu’a joué ${esc(nomDe(qui))} ?</h2><div class="cartes" style="margin-top:12px"><button class="c neutre" data-a="pose" data-n="${ETAGE}">Un étage de merveille</button><button class="c neutre" data-a="pose" data-n="${JETE}">A défaussé (+3 pièces)</button></div>
    ${v.length ? `<h3>Cartes vues dans sa main</h3><div class="cartes">${v.map(dessin).join('')}</div>` : ''}${complet ? `<details><summary>Toutes les autres cartes</summary>${grille(tout.filter(n => !v.includes(n)), dessin)}</details>` : grille(tout.filter(n => !v.includes(n)), dessin)}`;
  } else corps = '<h2>Tout le monde a joué</h2>';
  return `${pas(2)}${corps}${recap ? `<ul class="regles">${recap}</ul>` : ''}<div class="barre"><span class="doux">Toi : ${esc(titreCoup(S.coups[0]).t)}</span><button class="go" data-a="finir"${qui > 0 ? ' disabled' : ''}>Tour suivant</button></div>`;
}
function vueSeptieme() {
  const e = S.e, p = S.septieme;
  if (p === 0) {
    const l = actionsLegales(e, 0).map(coup => ({ coup, x: noteCoup(e, 0, ...coup) })).sort((a, b) => b.x - a.x);
    return `<h2>Babylone : joue aussi ta dernière carte</h2><p>Du meilleur au moins bon :</p><div class="cartes">${l.map(({ coup }) => { const t = titreCoup(coup); return `<button class="c ${t.coul}" data-a="sept" data-k="${coup.join()}">${esc(t.t)}</button>`; }).join('')}</div>`;
  }
  const tout = [...restantes(e, e.age).keys()];
  return `<h2>${esc(nomDe(p))} joue aussi sa dernière carte</h2><div class="cartes" style="margin-top:12px"><button class="c neutre" data-a="sept" data-n="${ETAGE}">Un étage de merveille</button><button class="c neutre" data-a="sept" data-n="${JETE}">A défaussé</button></div>${grille(tout, n => carte(n, 0, false, 'sept'))}`;
}
function vueReprise() {
  const e = S.e, p = S.reprise, noms = [0, 1, 2].slice(0, e.age + 1).flatMap(a => [...restantes(e, a).keys()]);
  if (p) return `<h2>Quelle carte ${esc(nomDe(p))} reprend dans la défausse ?</h2><div class="ligne" style="margin:12px 0"><button data-a="reprend" data-n="">Aucune</button></div>${grille(noms, n => carte(n, 0, false, 'reprend'))}`;
  const l = conseilDefausse();
  return `<h2>Halicarnasse : choisis dans la défausse</h2><p>Touche les cartes qui sont dans la défausse, puis prends la première du classement.</p>
  ${l.length ? `<ol class="rangs">${l.slice(0, 5).map(([c, x], i) => `<li><div class="nom"><i class="${COUL_NOMS[D.couleur[c]]}"></i>${esc(D.noms[c])}</div><div class="pc">${chance(1 / (1 + Math.exp(-x)))}</div><span class="pq">${i ? '' : 'le meilleur choix'}</span><button data-a="reprend" data-n="${esc(D.noms[c])}">Je prends</button></li>`).join('')}</ol>` : ''}
  <div class="ligne" style="margin:12px 0"><button data-a="reprend" data-n="">Aucune carte à prendre</button></div>${grille(noms, n => carte(n, 0, S.sel.includes(n), 'jetee'))}`;
}
function conseilDefausse() {
  const f = copie(S.e), ids = S.sel.map(n => copies(f, n).find(c => !batie(f.loc[c])));
  for (let c = 0; c < NC; c++) if (f.loc[c] === DEFAUSSE) f.loc[c] = SOUS;
  ids.forEach(c => { if (c !== undefined) f.loc[c] = DEFAUSSE; });
  return notesDefausse(f, 0);
}
function vueFin() {
  const [w] = partsDeVictoire(S.e), noms = ['Guerre', 'Trésor', 'Merveille', 'Bleu', 'Science', 'Jaune', 'Guildes'];
  const l = w.map((g, p) => ({ p, g, t: score(S.e, p), d: detailPoints() })).sort((a, b) => b.g - a.g || b.t - a.t);
  return `<h2>${l[0].g < 1 ? 'Égalité !' : l[0].p ? `Victoire de ${esc(nomDe(l[0].p))}` : 'Tu as gagné !'}</h2><div class="scroll" style="margin:14px 0"><table><tr><th>Joueur</th><th>Total</th>${noms.map(n => `<th>${n}</th>`).join('')}</tr>${l.map(x => `<tr><td>${esc(nomDe(x.p))}</td><td><b>${x.t}</b></td>${x.d.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</table></div>`;
}
function vueTable() {
  const e = S.e;
  return `<section style="margin-top:34px"><h2 style="margin-bottom:6px">La table</h2><p class="doux">Vérifie surtout les pièces : quand quelqu’un achète, la page suppose le prix le plus bas.</p><div class="gens">${[...Array(e.N).keys()].map(p => {
    const b = p * NJ, J = e.J, m = D.merveilles[J[b + MERV]], ici = []; for (let c = 0; c < NC; c++) if (e.loc[c] === BATIE + p) ici.push(c);
    ici.sort((a, c) => D.couleur[a] - D.couleur[c]); const c = S.corrige === p;
    const pl = (t, k, v) => `<div class="plus"><span>${t}</span><button data-a="moins" data-p="${p}" data-k="${k}" aria-label="${t} moins">−</button><b>${v}</b><button data-a="plus" data-p="${p}" data-k="${k}" aria-label="${t} plus">+</button></div>`;
    return `<article><div class="tete"><h3>${esc(nomDe(p))}</h3><span class="pts">${score(e, p)} pt${score(e, p) > 1 ? 's' : ''}</span></div><div class="doux">${m.nom}, ${J[b + ETAGES]}/${m.etages.length} étages, ${J[b + BOUCL]} bouclier${J[b + BOUCL] > 1 ? 's' : ''}</div>
    ${pl('Pièces', 'pieces', J[b + PIECES])}
    <div class="mini">${ici.map(x => c ? `<button class="${COUL_NOMS[D.couleur[x]]}" data-a="retire" data-p="${p}" data-i="${x}">${esc(D.noms[x])} ✕</button>` : `<span class="${COUL_NOMS[D.couleur[x]]}">${esc(D.noms[x])}</span>`).join('') || '<em class="doux">Aucune carte posée</em>'}</div>
    ${p ? choixStyle(p) : ''}
    ${c ? `${pl('Étages', 'etages', J[b + ETAGES])}${pl('Points de guerre gagnés', 'vict', J[b + VICT])}${pl('Jetons −1', 'def', J[b + DEFAITES])}<select id="ajout" data-c="ajout" data-p="${p}" aria-label="Ajouter une carte"><option value="">Ajouter une carte…</option>${[0, 1, 2].slice(0, e.age + 1).map(a => `<optgroup label="Âge ${ROMAIN[a]}">${[...restantes(e, a).keys()].sort((x, y) => x.localeCompare(y, 'fr')).map(n => `<option>${esc(n)}</option>`).join('')}</optgroup>`).join('')}</select>` : ''}
    <button data-a="corrige" data-p="${p}" style="margin-top:8px">${c ? 'Terminé' : 'Corriger'}</button></article>`;
  }).join('')}</div></section><button data-a="nouvelle">Nouvelle partie</button>`;
}

// ---- Fiche de stratégie, tirée de l'analyse
const signe = x => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(1).replace('.', ',')}`;
function barres(l, max, nom, coul) {
  return l.map(x => { const w = Math.min(50, 50 * Math.abs(x.gain) / max); return `<div class="fb${Math.abs(x.gain) < x.marge ? ' flou' : ''}"><span>${esc(nom(x))}</span><div class="axe"><div class="${coul(x)}" style="width:${w}%;${x.gain < 0 ? `right:50%` : `left:50%`}"></div></div><span>${signe(x.gain)} ± ${x.marge.toFixed(0)}</span></div>`; }).join('');
}
const coulSorte = s => COUL_NOMS.includes(s) ? s : 'neutre';
const NOM_SORTE = { brun: 'Brune', gris: 'Grise', bleu: 'Bleue', jaune: 'Jaune', rouge: 'Rouge', vert: 'Verte', violet: 'Guilde', 'étage de merveille': 'Étage de merveille', 'défausser': 'Défausser' };
function vueFiche() {
  const F = FICHE.analyse; if (!F) return '<p>L’analyse n’est pas encore disponible.</p>';
  const max = l => Math.max(1, ...l.map(x => Math.abs(x.gain))), a = ageFiche + 1, C = F.cartes.filter(x => x.age === a), K = F.couleurs.filter(x => x.age === a).sort((x, y) => y.gain - x.gain);
  const cles = Object.keys(F.merveilles[0]).slice(2);
  return `<section><h2 style="margin-bottom:12px">Ce qui fait gagner à ${F.joueurs} joueurs</h2><ul class="regles">${FICHE.conseils.map(c => `<li>${esc(c)}</li>`).join('')}</ul></section>
  <section><h2>Quoi prendre, âge par âge</h2><div class="onglets">${ROMAIN.map((r, i) => `<button data-a="agef" data-n="${i}" aria-pressed="${ageFiche === i}">Âge ${r}</button>`).join('')}</div>
  <p class="doux">Points de % de victoire gagnés ou perdus par rapport au meilleur autre coup de la main. Compare les lignes entre elles : un chiffre négatif veut dire « souvent, il y avait mieux ». En pâle : trop incertain pour conclure.</p>
  <h3>Par couleur</h3>${barres(K, max(K), x => NOM_SORTE[x.sorte], x => coulSorte(x.sorte))}
  <h3 style="margin-top:20px">Carte par carte</h3><div class="deux"><div>${barres(C.slice(0, Math.ceil(C.length / 2)), max(C), x => x.carte, x => x.couleur)}</div><div>${barres(C.slice(Math.ceil(C.length / 2)), max(C), x => x.carte, x => x.couleur)}</div></div></section>
  <section><h2 style="margin-bottom:8px">Selon ta situation</h2>${barres(F.situations.filter(x => x.situation.startsWith(`Âge ${a}`)), max(F.situations), x => { const t = x.situation.replace(/^Âge \d( \((début|fin)\) :|,) ?/, (_, q, z) => z ? `${z} d’âge : ` : ''); return t[0].toUpperCase() + t.slice(1); }, x => /rouge/.test(x.situation) ? 'rouge' : /verte|symbole/.test(x.situation) ? 'vert' : /brune/.test(x.situation) ? 'brun' : /grise/.test(x.situation) ? 'gris' : 'neutre')}</section>
  <section><h2 style="margin-bottom:8px">Selon le style de tes voisins</h2><p class="doux">Même position, on change seulement leur façon de jouer. À droite : ce coup devient plus intéressant.</p><div class="deux">${[...new Set(F.styles.map(x => x.voisins))].map(v => { const l = F.styles.filter(x => x.voisins === v).sort((x, y) => y.gain - x.gain); return `<div><h3 style="margin:14px 0 6px">Voisins : ${NOM_STYLE[v].toLowerCase()}</h3>${barres(l, max(F.styles), x => NOM_SORTE[x.sorte], x => coulSorte(x.sorte))}</div>`; }).join('')}</div></section>
  <section><h2 style="margin-bottom:8px">Les merveilles</h2><p class="doux">${Math.round(100 / F.joueurs)} % = merveille neutre. Les autres colonnes : points moyens de l’IA avec cette merveille, pour voir d’où elle les tire.</p><div class="scroll"><table><tr><th>Merveille</th><th>Victoires</th>${cles.map(c => `<th>${esc(c[0].toUpperCase() + c.slice(1))}</th>`).join('')}</tr>${F.merveilles.map(m => `<tr><td>${esc(m.merveille)}</td><td><b>${m.victoires.toFixed(0)} %</b></td>${cles.map(c => `<td>${m[c].toFixed(0)}</td>`).join('')}</tr>`).join('')}</table></div></section>
  <p class="doux">Mesuré sur ${F.positions.toLocaleString('fr')} positions de parties simulées, contre des IA de niveau moyen aux styles variés. Des amis humains peuvent jouer autrement : l’ordre compte plus que le chiffre exact.</p>`;
}

function dessiner() {
  const fiche = location.hash === '#fiche', jeu = S.ecran === 'jeu', e = S.e;
  document.querySelectorAll('nav a').forEach(a => { if ((a.hash === '#fiche') === fiche) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  $('#annuler').hidden = !passe.length || fiche;
  $('#titre').textContent = jeu && !fiche ? S.phase === 'fin' ? 'Partie terminée' : `Âge ${ROMAIN[e.age]}, tour ${e.tour + 1} sur 6` : 'Conseiller 7 Wonders';
  const err = erreur ? `<div class="err" role="alert">${esc(erreur)}</div>` : ''; erreur = '';
  if (fiche) { app.innerHTML = vueFiche(); return; }
  if (!jeu) { app.innerHTML = vueConfig() + err; garder(); return; }
  if (S.phase === 'conseil' && !calcul.tous) lancerConseil();
  app.innerHTML = err + { main: vueMain, conseil: vueConseil, autres: vueAutres, septieme: vueSeptieme, reprise: vueReprise, fin: vueFin }[S.phase]() + vueTable();
  if (S.phase === 'conseil') dessinerRangs();
  garder();
}
const oublier = () => { arreter(); calcul.id++; calcul.tous = null; };
function apresExtras() {
  if (S.septieme >= 0) { S.phase = 'septieme'; return; }
  if (S.reprise >= 0) { S.phase = 'reprise'; S.sel = []; return; }
  S.phase = passer(S.e) ? 'fin' : 'main'; S.sel = []; S.coups = [];
  if (S.phase === 'main') { // main entièrement connue : rien à saisir
    const v = vuesDansMaMain(S.e); if (v.length === 7 - S.e.tour) S.sel = v.map(c => D.noms[c]);
  }
}
const CHAMP = { pieces: PIECES, vict: VICT, def: DEFAITES };
const actes = {
  nb(b) { S.N = +b.dataset.n; },
  commencer() {
    const w = S.N === 4 ? S.w : [S.w[0], S.w[1], S.w[3]];
    if (new Set(w.map(x => x >> 1)).size < S.N) throw Error('Chaque joueur doit avoir une cité différente.');
    memoriser();
    if (S.N === 3) for (const k of ['noms', 'styles', 'niveaux']) S[k] = [S[k][0], S[k][1], S[k][3] ?? S[k][2]];
    S.w = w; S.e = creerPartie(w, S.age, S.tour); Object.assign(S, { ecran: 'jeu', phase: 'main', sel: [], coups: [], corrige: -1 });
  },
  main(b) {
    const n = b.dataset.n, k = combien(n), max = Math.min(restantes(S.e, S.e.age).get(n), 2);
    if (k >= max || (k && S.sel.length >= 7 - S.e.tour)) S.sel = S.sel.filter(x => x !== n);
    else if (S.sel.length < 7 - S.e.tour) S.sel.push(n);
    else throw Error(`Tu as déjà choisi ${S.sel.length} cartes.`);
    return 'ici';
  },
  conseil() { memoriser(); definirMain(S.e, S.sel); oublier(); S.phase = 'conseil'; },
  joue(b) { memoriser(); const c = calcul.tous[+b.dataset.i].coup; oublier(); S.coups = [c, ...Array(S.N - 1).fill(null)]; S.phase = 'autres'; },
  pose(b) {
    const q = S.coups.findIndex((c, p) => p && c === null); coupAdverse(S.e, q, b.dataset.n);
    memoriser(); S.coups[q] = b.dataset.n;
  },
  refaire(b) { memoriser(); S.coups[+b.dataset.p] = null; },
  finir() {
    const pris = [S.coups[0]], f = copie(S.e); // deux joueurs peuvent poser les deux exemplaires d'une carte
    for (let p = 1; p < S.N; p++) { const x = coupAdverse(f, p, S.coups[p]); pris.push(x); if (x[0] >> 3 >= 0) f.loc[x[0] >> 3] = BATIE + 9; }
    memoriser(); Object.assign(S, finaliser(S.e, pris)); apresExtras();
  },
  sept(b) {
    const p = S.septieme, c = p ? coupAdverse(S.e, p, b.dataset.n) : b.dataset.k.split(',').map(Number);
    memoriser(); jouerEnPlus(S.e, p, c); S.septieme = -1; apresExtras();
  },
  jetee(b) { const n = b.dataset.n; S.sel = S.sel.includes(n) ? S.sel.filter(x => x !== n) : [...S.sel, n]; return 'ici'; },
  reprend(b) {
    const p = S.reprise, n = b.dataset.n, f = copie(S.e); if (n) ajouterCarte(f, p, n);
    memoriser();
    if (n) { S.e = f; const c = copies(f, n).find(x => f.loc[x] === BATIE + p); f.J[p * NJ + PIECES] += piecesCarte(f, p, c); }
    S.reprise = -1; apresExtras();
  },
  corrige(b) { const p = +b.dataset.p; S.corrige = S.corrige === p ? -1 : p; return 'ici'; },
  plus(b, d = 1) {
    memoriser(); const p = +b.dataset.p, k = b.dataset.k;
    if (k === 'etages') changerEtages(S.e, p, S.e.J[p * NJ + ETAGES] + d); else S.e.J[p * NJ + CHAMP[k]] = Math.max(0, S.e.J[p * NJ + CHAMP[k]] + d);
    recalculer(); return 'ici';
  },
  moins(b) { return actes.plus(b, -1); },
  retire(b) { memoriser(); retirerCarte(S.e, +b.dataset.p, +b.dataset.i); recalculer(); return 'ici'; },
  annuler() { oublier(); S = vif(JSON.parse(passe.pop())); },
  nouvelle() { memoriser(); oublier(); const v = S; S = neuf(); S.N = v.N; if (v.N === 4) Object.assign(S, { w: v.w, noms: v.noms, styles: v.styles, niveaux: v.niveaux }); },
  agef(b) { ageFiche = +b.dataset.n; return 'ici'; },
};
function recalculer() { if (S.phase === 'conseil') oublier(); }
// Ne pas redessiner sous un doigt posé : le clic serait perdu
addEventListener('pointerdown', () => { doigt = true; });
for (const t of ['pointerup', 'pointercancel']) addEventListener(t, () => setTimeout(() => { doigt = false; if (calcul.fini && S.phase === 'conseil') dessinerRangs(); }, 350));
document.addEventListener('click', ev => {
  const b = ev.target.closest('[data-a]'); if (!b) return;
  let ici; try { ici = actes[b.dataset.a](b); } catch (x) { erreur = x.message; }
  const y = scrollY, alerte = erreur; dessiner();
  scrollTo(0, ici === 'ici' && !alerte ? y : 0);
});
document.addEventListener('change', ev => {
  const x = ev.target, p = +x.dataset.p, v = x.value;
  switch (x.dataset.c) {
    case 'nom': S.noms[p] = v.trim(); garder(); return; // redessiner ferait perdre le clic en cours
    case 'ville': S.w[p] = 2 * v + (S.w[p] & 1); break;
    case 'face': S.w[p] = (S.w[p] & ~1) + +v; break;
    case 'style': S.styles[p] = v; recalculer(); break;
    case 'niveau': S.niveaux[p] = v; recalculer(); break;
    case 'age': S.age = +v; break;
    case 'tour': S.tour = +v; break;
    case 'ajout': try { const f = copie(S.e); ajouterCarte(f, p, v); memoriser(); S.e = f; recalculer(); } catch (z) { erreur = z.message; } break;
    default: return;
  }
  const y = scrollY; dessiner(); scrollTo(0, y);
});
addEventListener('hashchange', () => { dessiner(); scrollTo(0, 0); });
const demarrer = d => {
  try { d = d?.S ? d : JSON.parse(localStorage.getItem(CLE)); if (d?.S) { S = vif(d.S); passe = d.passe || []; } } catch { /* rien de sauvé */ }
  dessiner();
};
const chaud = window.claude?.hot;
chaud?.snapshot?.(photo);
if (chaud?.ready) chaud.ready(demarrer); else demarrer(chaud?.data);
}
