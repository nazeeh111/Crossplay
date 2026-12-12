"use strict";
// Run as node viewer/verify.js < explorer.html. No DOM, browser or network.
const {scorePair,fold,codes,oneExample}=require("./scores.js");
const fs=require("node:fs");
const path=require("node:path");
const input=fs.readFileSync(0,"utf8");
const tables=JSON.parse(input.split('<script id="data" type="application/json">')[1].split('</script>')[0]);
let total=0;
for(const [id,tbl] of Object.entries(tables)){
  const members=Object.keys(tbl.teams).sort();
  const k=Number(id.split("-k")[1].charAt(0));
  let checksum=2166136261;
  for(let i=0;i<members.length;i++){
    for(let j=0;j<members.length;j++){
      const r=scorePair(tbl,members,k,i,j);
      if(!Number.isFinite(r[0]+r[1])||r[0]>1||r[1]>1||!codes[r[2]])throw Error(id);
      checksum=fold(checksum,r);
      total++;
    }
  }
  if(checksum!==tbl.check)throw Error(id+" differs from the CSV trace");
}
console.log(total+" ordered pairs in "+Object.keys(tables).length+" views agree with the trace checksums.");
const ref=JSON.parse(fs.readFileSync(path.join(__dirname,"../artifacts/statistics/matched.json"),"utf8"));
for(const game of ["schedule","circuit"]){
  const id=game+"-k1l1", tbl=tables[id], members=Object.keys(tbl.teams).sort();
  const good=members.filter((s,i)=>scorePair(tbl,members,1,i,i)[0]===1);
  const focal=good.filter(s=>s.startsWith("main."));
  const panel=good.filter(s=>s.startsWith("panel.")&&!s.includes(".anchor."));
  const expected=ref[game].unanchored;
  let n=0,one=0,coin=0;
  for(const a of focal) for(const b of panel){
    for(const [p,q] of [[a,b],[b,a]]) for(const test of oneExample(tbl,p,q)){
      if(test.preferred[test.sent]!==test.wanted || test.other[test.sent]!==test.wanted ||
         Math.max(test.one,test.alternative)!==1)throw Error("Incorrect calibration");
      n++; one+=test.one; coin+=test.uniform;
    }
  }
  if(n!==3*expected.directed || Math.abs(one/n-expected.one.estimate)>1e-10 ||
     Math.abs(coin/n-expected.one_null.estimate)>1e-10)throw Error(game+" calibration differs");
  console.log(game,n,"one-example trials agree with the withheld-meaning analysis.");
}
