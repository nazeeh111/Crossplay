"use strict";
// The same pure calculations run in the offline viewer and the release check.
const codes = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
function calibrate(p, q) {
  let best = 0, matched = -1;
  for(let d=0;d<6;d++){
    const c = codes[d];
    const hits = Number(c[p[0]]===q[0])+Number(c[p[1]]===q[1])+Number(c[p[2]]===q[2]);
    if(hits>matched){best=d;matched=hits;}
  }
  return best;
}
function scorePair(tbl,members,k,i,j){
  const [p] = tbl.teams[members[i]], [q,e] = tbl.teams[members[j]];
  const code = calibrate(p,q);
  let before = 0, after = 0;
  for(const [x,y,a] of tbl.rows){
    before += Number(e[3*y+p[x]]===a);
    after += Number(e[3*y+codes[code][p[x]]]===a);
  }
  const n=tbl.rows.length;
  return [(before/n)**k,(after/n)**k,code,before,after];
}

function fold(checksum,r) {
  return Math.imul(checksum ^ (r[3]*128+r[4]*6+r[2]),16777619)>>>0;
}

// Each row uses only the one observed correspondence. Neither the completion
// nor its tie rule can query the actions used to score the unseen meanings.
function oneExample(tbl,source,target) {
  const [p]=tbl.teams[source], [q,e]=tbl.teams[target];
  const changed = c => c.filter((v,i)=>i!==v).length;
  return [0,1,2].map(h=>{
    const compatible=codes.filter(c=>c[p[h]]===q[h]).sort((a,b)=>changed(a)-changed(b));
    const hidden=tbl.rows.filter(([x])=>x!==h);
    const rates=compatible.map(c=>hidden.filter(([x,y,ans])=>e[3*y+c[p[x]]]===ans).length/hidden.length);
    return {label:h,sent:p[h],wanted:q[h],preferred:compatible[0],other:compatible[1],
            one:rates[0],alternative:rates[1],uniform:(rates[0]+rates[1])/2};
  });
}
if(typeof module!=="undefined")module.exports={scorePair,fold,codes,oneExample};
