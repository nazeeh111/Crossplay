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

function tracePair(tbl, source, target, code) {
  const [p] = tbl.teams[source], [,executor] = tbl.teams[target];
  return tbl.rows.map(([x,state,required])=>{
    const sent=p[x], delivered=codes[code][sent];
    return {x,state,required,sent,delivered, raw:executor[3*state+sent], translated:executor[3*state+delivered]};
  });
}

// A local consistency check over the ordered public policies and request support.
// The independent release check compares each action with the archived trace.
function identity(tbl,members) {
  const text=JSON.stringify([tbl.rows,members.map(id=>[id,...tbl.teams[id]])]);
  let checksum=2166136261;
  for(let i=0;i<text.length;i++)checksum=Math.imul(checksum^text.charCodeAt(i),16777619)>>>0;
  return checksum;
}

function directionStats(grid,rows,cols) {
  const planners=new Set(rows),executors=new Set(cols);
  let raw=0,translated=0,opposite=0,extra=0,directions=0,changed=0,misses=0,low=1,example=null;
  for(const i of rows)for(const j of cols){
    const [x,y]=grid[i][j],back=grid[j][i][0];
    raw+=x; translated+=y; opposite+=back; directions++;
    if(x<low){low=x;example=[i,j];}
    if(x<1)misses++;
    if(x!==back)changed++;
    // Include a reversed pair only when it was absent from the original matrix.
    if(!planners.has(j)||!executors.has(i)){extra+=back;directions++;}
  }
  const n=rows.length*cols.length;
  return {n,directions,changed,misses,example,
    raw:n?raw/n:null, translated:n?translated/n:null, low:n?low:null,
    reverse:n?opposite/n:null, both:n?(raw+extra)/directions:null};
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
if(typeof module!=="undefined")module.exports={scorePair,fold,codes,oneExample,tracePair,identity,directionStats};
