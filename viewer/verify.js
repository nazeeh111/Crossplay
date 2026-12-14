"use strict";
// Run as node viewer/verify.js < explorer.html. No DOM, browser or network.
const {scorePair,fold,codes,oneExample,tracePair,identity,directionStats}=require("./scores.js");
const fs=require("node:fs");
const {gunzipSync}=require("node:zlib");
const {isDeepStrictEqual:same}=require("node:util");
const path=require("node:path");

function verify(input){
  const tables=JSON.parse(input.split('<script id="data" type="application/json">')[1].split('</script>')[0]);
  const directory=path.join(__dirname,"../artifacts");
  const policies=JSON.parse(fs.readFileSync(path.join(directory,"policies.json"),"utf8"));
  const meta=JSON.parse(fs.readFileSync(path.join(directory,"evaluation.json"),"utf8"));
  const names=["schedule","circuit"].flatMap(g=>["k1l1","k1l8","k2l1","k2l8"].map(tag=>g+"-"+tag));
  if(meta.panel!=="open"||!same(Object.keys(tables).sort(),names.sort()))throw Error("Expected all eight open views");
  let total=0;
  const comparisons={};
  for(const [id,tbl] of Object.entries(tables)){
    const members=Object.keys(tbl.teams).sort();
    const k=Number(id.split("-k")[1].charAt(0));
    const game=id.split("-")[0];
    if(!same(tbl.teams,policies[id])||!same(tbl.rows,meta.order[game]))throw Error(id+" policies or request order differ");
    const lines=gunzipSync(fs.readFileSync(path.join(directory,"matrices",id+"-traces.csv.gz"))).toString().trimEnd().split(/\r?\n/);
    if(lines.length!==members.length**2+1||lines[0]!=="planner,executor,dictionary,actions,hits,translated_actions,translated_hits")
      throw Error(id+" incomplete open trace");
    let checksum=identity(tbl,members);
    const grid=[];
    for(let i=0;i<members.length;i++){
      grid.push([]);
      for(let j=0;j<members.length;j++){
        const r=scorePair(tbl,members,k,i,j);
        if(!Number.isFinite(r[0]+r[1])||r[0]>1||r[1]>1||!codes[r[2]])throw Error(id);
        const steps=tracePair(tbl,members[i],members[j],r[2]);
        const row=[members[i],members[j],codes[r[2]].join("")];
        for(const key of ["raw","translated"]){
          row.push(steps.map(step=>step[key]).join(""),
            steps.map(step=>Number(step[key]===step.required)).join(""));
        }
        if(row.join(",")!==lines[1+i*members.length+j])throw Error(id+" request trace differs at "+i+","+j);
        grid[i].push(r);
        checksum=fold(checksum,r);
        total++;
      }
    }
    if(id.endsWith("k1l1")){
      const perfect=members.map((_,i)=>i).filter(i=>grid[i][i][0]===1);
      const rows=perfect.filter(i=>members[i].startsWith("main."));
      const cols=perfect.filter(i=>members[i].startsWith("panel.")&&!members[i].includes(".anchor."));
      comparisons[game]=directionStats(grid,rows,cols);
    }
    if(checksum!==tbl.check)throw Error(id+" differs from the CSV trace");
  }
  console.log(total+" ordered pairs in "+Object.keys(tables).length+" views agree with the full ordered request traces.");
  const ref=JSON.parse(fs.readFileSync(path.join(__dirname,"../artifacts/statistics/matched.json"),"utf8"));
  for(const game of ["schedule","circuit"]){
    const id=game+"-k1l1", tbl=tables[id], members=Object.keys(tbl.teams).sort();
    const good=members.filter((s,i)=>scorePair(tbl,members,1,i,i)[0]===1);
    const focal=good.filter(s=>s.startsWith("main."));
    const panel=good.filter(s=>s.startsWith("panel.")&&!s.includes(".anchor."));
    const expected=ref[game].unanchored;
    const both=comparisons[game];
    if(both.directions!==expected.directed || Math.abs(both.both-expected.raw.estimate)>1e-10)
      throw Error(game+" combined score differs from the matched analysis");
    console.log(game,both.directions,"directions agree. Cells changing on reversal",both.changed);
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
}

try{
  verify(fs.readFileSync(0,"utf8"));
}catch(error){
  console.error("Explorer verification failed. "+error.message+". Check the open release and rebuild viewer/build.py.");
  process.exitCode=1;
}
