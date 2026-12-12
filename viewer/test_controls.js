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
const ctx={};
for(const name of ["scale","fillRect","beginPath","moveTo","lineTo","stroke","strokeRect","fillText"])
  ctx[name]=()=>{};
class Tag{
  constructor(){this.value="";this.textContent="";this.innerHTML="";this.hidden=false;this.style={};this.dataset={};}
  getBoundingClientRect(){return {width:600,height:384,top:0,left:0};}
  getContext(key){assert.equal(key,"2d");return ctx;}
  replaceChildren(...items){this.items=items; this.value=items.length?items[0].value:""; this.textContent="";}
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
assert.equal(get("partial").hidden,false);
assert.equal(get("alternatives").innerHTML.split("<tr>").length-1,3);
const original=[get("p").title,get("e").title]; click("reverse");
assert.deepEqual([get("e").title,get("p").title],original);click("reverse");
click("translated");assert.equal(get("translated")["aria-pressed"],"true");
click("raw");assert.equal(get("raw")["aria-pressed"],"true");
const first=get("e").title;
get("matrix").onkeydown({key:"ArrowRight",preventDefault(){}}); assert.notEqual(first,get("e").title);
get("matrix").onkeydown({key:"ArrowLeft",preventDefault(){}});assert.equal(first,get("e").title);
get("matrix").onclick({clientX:600,clientY:384});
get("matrix").onpointermove({pointerType:"mouse",clientX:20,clientY:55});
assert(!get("tip").hidden);get("matrix").onpointerleave();assert(get("tip").hidden);
click("next");assert.notEqual(text("before"),"100.0%");
modes[1].onclick();assert.equal(count(),2295);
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
click("scope");assert.equal(count(),110224);
for (const [v,n] of [["18",23104],["21",19600],["28",23104],["11",110224]]){
  set("cell",v); assert.equal(count(),n); assert(get("failure").hidden);
}
set("source","only-anchor");set("target","anchor");assert.equal(text("mean"),"100.0%");
assert.equal(count(),720);assert(get("next").disabled);
modes[0].onclick();assert.equal(text("min"),"100.0%");
console.log("Controls passed. Both games, full and matched subsets, empty selection, four grids, keyboard, cell hit, reversal, calibrated example and protocol-only check.");
