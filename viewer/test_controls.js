"use strict";
// Offline unit harness for the controls. No browser and no network.
const fs=require("node:fs"),path=require("node:path"), assert=require("node:assert/strict");
const root=path.resolve(__dirname,"..");
const load=file=>fs.readFileSync(path.join(root,file),"utf8");
const page=load("explorer.html"), scores=load("viewer/scores.js"), app=load("viewer/explorer.js");
assert(page.includes(scores+app), "Rebuild the viewer after changing its scripts");
assert(!/https?:\/\//i.test(page));
// Only the DOM operations exercised by the local controller are supplied.
const handles=new Map();
let painted=0,labels=0,focus=null;
const ctx={};
for(const name of ["scale","fillRect","beginPath","moveTo","lineTo","stroke","strokeRect","fillText"])
  ctx[name]=()=>{};
ctx.fillRect=()=>painted++;
ctx.fillText=()=>labels++;
class Tag{
  focus(){focus=this;}
  constructor(){this.value="";this.textContent="";this.innerHTML="";this.hidden=false;this.style={};this.dataset={};}
  getBoundingClientRect(){return {width:600,height:384,top:0,left:0};}
  getContext(key){assert.equal(key,"2d");return ctx;}
  replaceChildren(...items){this.items=items; this.value=items.length?items[0].value:""; this.textContent=this.innerHTML="";}
  setAttribute(n,v){this[n]=String(v);}
}
for(const tag of page.matchAll(/ id="([^"]+)"/g)){assert(!handles.has(tag[1]));handles.set(tag[1],new Tag());}
const get=id=>{assert(handles.has(id),id);return handles.get(id);};
const modes=["schedule","circuit"].map(g=>{const tag=new Tag();tag.dataset.game=g;return tag;});
get("data").textContent=page.split('<script id="data" type="application/json">')[1].split('</script>')[0];
get("perfect").checked=true; get("cell").value="11";
global.document={getElementById:get,querySelectorAll(q){assert.equal(q,"[data-game]");return modes;}};
global.window={devicePixelRatio:2};
global.Option=class {constructor(text,value){this.text=text;this.value=value;}};
global.ResizeObserver=class {observe(){}};
Object.assign(global,require(path.join(root,"viewer/scores.js")));
require(path.join(root,"viewer/explorer.js"));
const text=id=>get(id).textContent;
const count=()=>Number(text('count').replace(/[^0-9]/g,''));
const click=id=>get(id).onclick();
const set=(id,v)=>{get(id).value=v;get(id).onchange();};
assert.equal(get("failure").hidden,true);
assert.equal(count(),5246); assert.equal(text("cal"),"100.0%");
assert.equal(text("both"),"37.1%");assert.equal(text("mean"),"36.9%");
assert.match(text("comparison"),/10,492 .*37.4% raw.*677 of 5,246/);
click("gap");
assert.equal(focus,get("matrix"));
const shifted=text("before");
click("reverse");
assert.notEqual(text("before"),shifted);
assert.equal(text("both"),"37.1%");assert.equal(text("mean"),"37.4%");
click("matched");
assert.equal(get("partial").hidden,false);
assert.equal(get("alternatives").innerHTML.split("<tr>").length-1,3);
const original=[get("p").title,get("e").title]; click("reverse");
assert.deepEqual([get("e").title,get("p").title],original);click("reverse");
click("translated");assert.equal(get("translated")["aria-pressed"],"true");
click("raw");assert.equal(get("raw")["aria-pressed"],"true");
const first=get("e").title, originalPaint=painted;
get("matrix").onkeydown({key:"ArrowRight",preventDefault(){}}); assert.notEqual(first,get("e").title);
get("matrix").onkeydown({key:"ArrowLeft",preventDefault(){}});assert.equal(first,get("e").title);
assert.equal(painted,originalPaint,"Selection movement repainted the whole grid");
get("matrix").onclick({clientX:600,clientY:384});
get("matrix").onpointermove({pointerType:"mouse",clientX:20,clientY:55});
assert(!get("tip").hidden);get("matrix").onpointerleave();assert(get("tip").hidden);
click("next");assert.notEqual(text("before"),"100.0%");
modes[1].onclick();assert.equal(count(),2295);
assert.equal(text("both"),"33.9%");assert.match(text("comparison"),/4,590 .* 0 of 2,295/);
assert(get("gap").disabled);
const ids=Object.keys(JSON.parse(text("data"))["circuit-k1l1"].teams).sort();
set("p",String(ids.indexOf("main.gated.credit.301.0")));
set("e",String(ids.indexOf("panel.product.credit.502.0")));
assert.equal(text("before"),"0.0%");assert.equal(text("after"),"100.0%");
assert.equal(get("events").innerHTML.split("<tr>").length-1,18);
assert.equal(get("bridge")["aria-label"],"0 maps to 2, 1 maps to 0, 2 maps to 1");
assert(text("partialSummary").includes("averages 0.0%."));
assert(text("partialSummary").includes("scores 50.0%."));
set("source","only-ind-fixed");assert.equal(count(),0);
assert(get("reverse").disabled && get("partial").hidden && get("next").disabled);
assert.equal(get("bridge")["aria-label"],"No selected dictionary");
assert.equal(text("pId"),"");assert.equal(text("eId"),"");assert.equal(text("both"),"—");
assert(get("zoom").disabled&&get("cursor").hidden);
click("scope");assert.equal(count(),110224);
assert.match(text("comparison"),/^110,224 /);
assert.equal(text("mean"),text("both"));
const full=painted, previousLabels=labels;
get("matrix").onkeydown({key:"End",ctrlKey:true,preventDefault(){}});
assert.equal(painted,full);
assert.match(text("selection"),/^Row 332, column 332/);
get("matrix").getBoundingClientRect=()=>({width:254,height:240,left:0,top:0});
click("zoom");
assert.equal(focus,get("matrix"));
assert.equal(painted-full,8*9);
assert.equal(labels-previousLabels,8*9);
assert.match(text("rowaxis"),/325–332 of 332/);assert.match(text("colaxis"),/324–332 of 332/);
get("matrix").onclick({clientX:1,clientY:1});
assert.match(text("selection"),/^Row 325, column 324/);
get("matrix").onkeydown({key:"Home",ctrlKey:true,preventDefault(){}});
assert.match(text("selection"),/^Row 1, column 1/);
assert.match(text("rowaxis"),/1–8 of 332/);
click("zoom");
for (const [v,n] of [["18",23104],["21",19600],["28",23104],["11",110224]]){
  set("cell",v); assert.equal(count(),n); assert(get("failure").hidden);
}
set("source","only-anchor");set("target","anchor");assert.equal(text("mean"),"100.0%");
assert.equal(count(),720);assert(get("next").disabled);
modes[0].onclick();assert.equal(text("min"),"100.0%");
click("worked");
assert.equal(focus,get("pairTitle"));assert.equal(count(),2295);
assert.equal(text("pId"),"main.gated.credit.301.0");
assert.equal(text("eId"),"panel.product.credit.502.0");
assert.match(text("caseText"),/0 of 18 .* 18 after/);
assert(get("events").innerHTML.includes("<td>012</td><td>1</td><td>0</td>"));
assert.equal(text("before"),"0.0%");assert.equal(text("after"),"100.0%");
const check=global.identity;
global.identity=()=>-1;
set("cell","28");assert(!get("failure").hidden && get("content").hidden);
for(const id of ["mean","cal","min","count","both","comparison","pId","eId","selection","caseText","tip"])
  assert.equal(text(id),"",id);
for(const id of ["events","bridge","alternatives"])assert.equal(get(id).innerHTML,"",id);
for(const id of ["p","e"]){assert.equal(get(id).title,"");assert.equal(get(id).items.length,0);}
assert.equal(get("before").textContent,"—");
assert.equal(get("matrix").width,0);
assert(get("cursor").hidden);
global.identity=check;
set("cell","11");assert(get("failure").hidden && !get("content").hidden);
assert.equal(text("both"),"33.9%");
assert(get("events").innerHTML.includes("<td>"));
// The union is smaller than twice the matrix when the axes overlap.
const fixture=[
  [[1,1],[.5,1],[0,1]],
  [[.25,1],[1,1],[.5,1]],
  [[.75,1],[0,1],[1,1]]
];
const union=directionStats(fixture,[0,1],[1,2]);
assert.equal(union.directions,7);
assert.equal(union.both,(.5+0+1+.5+.25+.75+0)/7);
assert.equal(union.changed,3);
assert.equal(directionStats(fixture,[],[1]).both,null);
console.log("Controls passed. Both games, full and matched subsets, empty selection, four grids, keyboard, cell hit, reversal, calibrated example and protocol-only check.");

// A count-only audit previously missed these three changed displays.
const {spawnSync}=require("node:child_process");
for(const kind of ["missing grid","request order","renamed team"]){
  const cells=JSON.parse(text("data")), first=Object.keys(cells)[0], table=cells[first];
  if(kind==="missing grid")delete cells[first];
  if(kind==="request order")table.rows.reverse();
  if(kind==="renamed team"){
    const old=Object.keys(table.teams)[0];
    table.teams[old+"-changed"]=table.teams[old];
    delete table.teams[old];
  }
  const result=spawnSync(process.execPath,[path.join(root,"viewer/verify.js")],{
    input:page.replace(text("data"),JSON.stringify(cells)),encoding:"utf8"
  });
  assert.equal(result.status,1,kind);
  assert.match(result.stderr,/Expected all eight open views|policies or request order differ/);
}
console.log("Release check rejected a missing grid, a renamed team and reordered requests.");
