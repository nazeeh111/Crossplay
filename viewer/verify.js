"use strict";
// Run as node viewer/verify.js < explorer.html. No DOM, browser or network.
const {scorePair,fold,codes}=require("./scores.js");
const fs=require("node:fs");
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
