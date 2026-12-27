"""Le moteur JavaScript de la page doit donner exactement les mêmes résultats que le Python."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from septmerveilles import moteur as m
from septmerveilles.donnees import NC
from septmerveilles.partie import EXPERT, IA, choisir, tour_complet
from septmerveilles.reseau import MAX_ACTIFS, apres_coup, evaluer, nouveau_reseau
from septmerveilles.web import exporter

WEB = Path(__file__).parent.parent / "web"
JS = """
const fs=require('fs'),vm=require('vm');global.self=global;
for(const f of ['donnees.js','modele.js'])vm.runInThisContext(fs.readFileSync(process.argv[2]+'/'+f,'utf8'));
const M=require(process.argv[3]);let nb=0;
const dit=(ou,a,b)=>{nb++;if(JSON.stringify(a)!==JSON.stringify(b)){console.log('ECART',ou,JSON.stringify(a),JSON.stringify(b));process.exit(1)}};
const etat=x=>({N:x.N,loc:Int8Array.from(x.loc),J:Int32Array.from(x.J),age:x.G[0],tour:x.G[1],K:Int8Array.from(x.K)});
for(const x of JSON.parse(fs.readFileSync(process.argv[2]+'/cas.json'))){
  const e=etat(x);
  for(let p=0;p<x.N;p++){
    const t=M.score(e,p);dit('score',[t,...M.S],x.scores[p]);
    const l=M.actionsLegales(e,p);dit('actions',l,x.actions[p]);
    l.forEach((a,i)=>{nb++;const y=M.noteCoup(e,p,...a);if(Math.abs(y-x.notes[p][i])>2e-3){console.log('NOTE',y,x.notes[p][i]);process.exit(1)}});
    const w=M.tirerMonde(e,p);
    for(let s=0;s<x.N;s++)dit('main',w.loc.filter(c=>c===s).length,7-e.tour);
  }
  const z=Array(9).fill(0),r=M.resoudreTour(e,x.coups,Array(x.N).fill(0),Array(x.N).fill(z));
  dit('extra',r,x.extra);dit('J',[...e.J],x.J2);dit('loc',[...e.loc],x.loc2);dit('K',[...e.K],x.K2);
}
M.graine(1);const e=etat(JSON.parse(fs.readFileSync(process.argv[2]+'/cas.json'))[0]);
const [w]=M.derouler(M.tirerMonde(e,0),Array(e.N).fill(.3),Array(e.N).fill(Array(9).fill(0)),-1,null);
dit('partie finie',Math.round(w.reduce((a,b)=>a+b)*1e6),1e6);
console.log('OK',nb);
"""
SUIVI = """
const fs=require('fs'),vm=require('vm');global.self=global;
for(const f of ['donnees.js','modele.js'])vm.runInThisContext(fs.readFileSync(process.argv[2]+'/'+f,'utf8'));
for(const f of ['moteur.js','suivi.js'])vm.runInThisContext(fs.readFileSync(process.argv[3]+'/'+f,'utf8').replace(/if \\(typeof module.*/,''));
vm.runInThisContext(`
let tours=0,plus=0;const z=Array(9).fill(0);
for(let g=0;g<60;g++){
  graine(g);const N=3+g%2,villes=melange([0,1,2,3,4,5,6]).slice(0,N);if(g%3==0&&!villes.includes(4))villes[g%N]=4;if(g%3==1&&!villes.includes(6))villes[g%N]=6;
  const W=villes.map(v=>2*v+(alea()<.6?1:0)),v=creerPartie(W),s=creerPartie(W);distribuer(v);
  for(;;){
    tours++;const noms=maMain(v).map(c=>D.noms[c]);
    definirMain(s,noms);
    if(JSON.stringify(maMain(s).map(c=>D.noms[c]).sort())!==JSON.stringify(noms.sort()))throw Error('main');
    raisons(s,actionsLegales(s,0)[0]);const m0=tirerMonde(s,0);
    for(let h=0;h<N;h++)if(m0.loc.filter(c=>c===h).length!==7-s.tour)throw Error('monde');
    const coups=[],vus=[];
    for(let p=0;p<N;p++){
      const l=actionsLegales(v,p).filter(x=>!(x[0]&4)),x=l[Math.floor(alea()*l.length)];coups.push(x);
      const mode=x[0]&3,nom=D.noms[x[0]>>3];
      vus.push(p?coupAdverse(s,p,mode===1?ETAGE:mode===2?JETE:nom):actionsLegales(s,0).find(y=>(y[0]&7)===(x[0]&7)&&D.noms[y[0]>>3]===nom));
    }
    const r=jouerTour(v,coups),q=joueDouble(v),f=finaliser(s,vus);
    if(f.reprise!==r||f.septieme!==q)throw Error('pouvoir');
    if(q>=0){plus++;const x=actionsLegales(v,q).filter(y=>!(y[0]&4))[0],m=x[0]&3;poser(v,q,...x);encaisser(v,q,...x);connue(v,x[0]>>3);
      jouerEnPlus(s,q,q?coupAdverse(s,q,m===1?ETAGE:m===2?JETE:D.noms[x[0]>>3]):actionsLegales(s,0).find(y=>(y[0]&7)===(x[0]&7)&&D.noms[y[0]>>3]===D.noms[x[0]>>3]));}
    if(r>=0){const l=notesDefausse(v,r);if(l.length){plus++;reprendre(v,r,l[0][0]);ajouterCarte(s,r,D.noms[l[0][0]]);s.J[r*NJ]=v.J[r*NJ];}}
    if(JSON.stringify([...v.J])!==JSON.stringify([...s.J]))throw Error('J '+g+' '+v.age+' '+v.tour);
    const a=finDeTour(v),b=passer(s);if(a!==b)throw Error('fin');if(a)break;
  }
  for(let p=0;p<N;p++)if(score(v,p)!==score(s,p))throw Error('score');
}
console.log('OK',tours,plus);`);
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node absent")
def test_moteur_js_identique(tmp_path):
    # poids arrondis comme dans l'export, pour comparer les mêmes réseaux
    net = tuple(np.ascontiguousarray(x.astype(np.float16).astype(np.float32))
                for x in nouveau_reseau(16, 16, 3))
    net[4][:] = np.random.default_rng(0).normal(size=net[4].shape)
    exporter(net, tmp_path)
    act, pg, pd = (np.empty(m.MAX_ACTIONS, np.int64) for _ in range(3))
    notes, idx, val = np.empty(m.MAX_ACTIONS), np.empty(MAX_ACTIFS, np.int64), np.empty(MAX_ACTIFS, np.float32)
    cas, extras = [], [0, 0]
    for g in range(90):
        N = 3 + (g % 3 > 0)
        m.graine(g)
        w = np.full(N, -1)
        w[0] = (9, 13, 11, 5, -1)[g % 5]  # faces nuit à pouvoirs spéciaux plus souvent
        loc, J, G, K = m.nouvelle_partie(w)
        fini = False
        while not fini:
            x = {"N": N, "loc": loc.tolist(), "J": J.ravel().tolist(), "G": G.tolist(),
                 "K": K.ravel().tolist(), "scores": [], "actions": [], "notes": [], "coups": []}
            for p in range(N):
                s = np.empty(7, np.int64)
                t = m.score(loc, J, p, s)
                x["scores"].append([int(t), *s.tolist()])
                i, n = choisir(loc, J, G, K, p, EXPERT, net, 0.0, np.zeros(9), act, pg, pd, notes, idx, val)
                x["coups"].append([int(act[i]), int(pg[i]), int(pd[i])])
                x["actions"].append(np.stack([act[:n], pg[:n], pd[:n]], 1).tolist())
                x["notes"].append([float(evaluer(net, idx, val, apres_coup(
                    loc, J, G, K, p, act[k], pg[k], pd[k], idx, val))) for k in range(n)])
            c = np.array(x["coups"])
            x["extra"] = [int(v) for v in tour_complet(loc, J, G, K, c[:, 0], c[:, 1], c[:, 2], [IA] * N, net)]
            extras = [a + (b >= 0) for a, b in zip(extras, x["extra"])]
            x["J2"], x["loc2"], x["K2"] = J.ravel().tolist(), loc.tolist(), K.ravel().tolist()
            cas.append(x)
            fini = m.fin_de_tour(loc, J, G, K)
    assert min(extras) > 5, "les pouvoirs de Babylone et Halicarnasse doivent être couverts"
    (tmp_path / "cas.json").write_text(json.dumps(cas))
    (tmp_path / "t.js").write_text(JS)
    r = subprocess.run(["node", tmp_path / "t.js", tmp_path, WEB / "moteur.js"], capture_output=True, text=True)
    assert r.stdout.startswith("OK"), r.stdout[:1500] + r.stderr[:1500]


@pytest.mark.skipif(not shutil.which("node"), reason="node absent")
def test_suivi_d_une_vraie_partie(tmp_path):
    """La page, qui ne voit que les cartes posées, retrouve pièces, guerres et scores exacts."""
    exporter(nouveau_reseau(16, 16, 3), tmp_path)
    (tmp_path / "s.js").write_text(SUIVI)
    r = subprocess.run(["node", tmp_path / "s.js", tmp_path, WEB], capture_output=True, text=True)
    assert r.stdout.startswith("OK"), r.stdout[:1500] + r.stderr[:2500]
