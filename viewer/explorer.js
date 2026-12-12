"use strict";
const by = id => document.getElementById(id);
const fmt = x => (100*x).toFixed(1)+"%";
const number = n => n.toLocaleString("en-US");
const all = JSON.parse(by("data").textContent);
const options = (select, pairs, value) => {
  select.replaceChildren(...pairs.map(([v, text]) => new Option(text, v)));
  if (pairs.some(([v]) => v === value)) select.value = value;
};
const groups = [
  ["main","Focal teams"], ["panel","Unanchored partners"], ["anchor","Anchored partners"],
  ["gated","Gated partners"], ["product","Product partners"], ["script","Scripts"], ["all","All teams"]
];
const methods = {
  "ind-fixed":"Independent ES", "ind-rotate":"Rotating independent ES",
  "shared-fixed":"Shared ES", "shared-rotate":"Rotating shared ES", "project-fixed":"Projected ES",
  "population":"Population PG", "anchor":"Anchor PG", "terminal":"Terminal PG",
  "credit":"Credit PG", "masked":"Masked PG", "randomize":"Randomized channel"
};
const colors = ["#f0f1f2","#dadde0","#c5c8cb","#acb2b7","#93999e","#7d858b","#636d74","#455462","#293e50","#1d5fbf"];
const color = score => colors[score === 1 ? 9 : Math.floor(score * 9)];
let game = "schedule", tbl, members, grid, rows, cols, selected, mode = 0, k, l;
const titleFor = id => {
  if (!id.includes(".")) return id==="coding" ? "Coding agent" : "Literal protocol";
  const [split,family,method,seed,index] = id.split(".");
  return (split==="panel" ? (family==="gated"?"Gated":"Product")+" · " : "Focal · ")+
    methods[method]+" · "+seed+"."+index;
};
function showError() {
  by("content").hidden=true; by("failure").hidden=false;
}
function load(){
  [k,l] = Array.from(by("cell").value, Number);
  tbl = all[game+"-k"+k+"l"+l];
  members = Object.keys(tbl.teams).sort();
  let checksum = 2166136261;
  grid = members.map((a,i)=>members.map((b,j)=>{
    const r=scorePair(tbl,members,k,i,j);
    checksum=fold(checksum,r);
    return r;
  }));
  if (checksum !== tbl.check) {showError();return;}
  by("failure").hidden=true;by("content").hidden=false;
  const arms=Array.from(new Set(members.filter(x=>x.startsWith("main.")).map(x=>x.split(".")[2])));
  const filters=[...groups,...arms.map(m=>["only-"+m, "Focal · "+methods[m]])];
  for(const id of ["source","target"]) options(by(id),filters,by(id).value || (id==="source"?"main":"panel"));
  selected=null; filter();
}
function accepts(index,kind){
  const [split,family,method]=members[index].split(".");
  if(by("perfect").checked && grid[index][index][0]!==1)return false;
  if(kind==="all")return true;
  if(kind==="main")return split==="main";
  if(kind==="script")return !family;
  if(kind.startsWith("only-"))return split==="main" && method===kind.slice(5);
  if(kind==="anchor")return split==="panel" && method==="anchor";
  return split==="panel" && method!=="anchor" && (kind==="panel" || family===kind);
}
function indices(id){
  const rank=i=>tbl.teams[members[i]][0].join("")+members[i];
  return members.map((_,i)=>i).filter(i=>accepts(i,by(id).value)).sort((a,b)=>rank(a).localeCompare(rank(b)));
}
function filter(){
  rows=indices("source"); cols=indices("target");
  const n=rows.length*cols.length;
  let raw=0, cal=0, low=1, failures=0, example;
  for (const i of rows) for(const j of cols) {
    const [x,y] = grid[i][j];
    raw+=x;cal+=y;
    if(x<1){failures++;if (!example || x<low)example=[i,j];}
    low=Math.min(low,x);
  }
  by("count").textContent=number(n);
  for(const [id,v] of [["mean",raw/n],["cal",cal/n],["min",low]])by(id).textContent=n?fmt(v):"—";
  by("headline").textContent=n ?
    number(failures)+" of "+number(n)+" visible pairs miss a request before translation." :
    "No pairs meet these filters. Clear the native score filter or choose all teams.";
  by("rowaxis").textContent=rows.length+" planners ↓";
  by("colaxis").textContent=cols.length+" executors →";
  by("p").disabled=by("e").disabled=by("reverse").disabled=!n;
  by("next").disabled=!failures;
  by("tip").hidden=true;
  if(!n) {
    selected=null;
    by("partial").hidden=true;
    for(const id of ["events","bridge","meaning","es","ps","caseText","note","columns","p","e"])by(id).replaceChildren();
    by("before").textContent=by("after").textContent="—";
    paint();return;
  }
  if(!selected || !rows.includes(selected[0]) || !cols.includes(selected[1]))
    selected=example || [rows[0],cols[0]];
  for(const [id,ids] of [["p",rows],["e",cols]])
    options(by(id),ids.map(i=>[String(i),titleFor(members[i])]));
  update();
}
function update(){
  if(!selected)return;
  const [i,j] = selected, [p] = tbl.teams[members[i]], [q,e] = tbl.teams[members[j]];
  const [x,y,d] = grid[i][j], c=codes[d];
  for (const [id,index] of [["p",i],["e",j]]){
    by(id).value=String(index);
    by(id+"s").textContent=fmt(grid[index][index][0])+" native";
    by(id).title=members[index];
  }
  by("before").textContent=fmt(x);by("after").textContent=fmt(y);
  const X=i=>120+i*76;
  by("bridge").innerHTML=c.map((target,s)=>'<path class="rail '+(target===s?'':'changed')+'" d="M'+X(s)+
    ' 30 C'+X(s)+' 48 '+X(target)+' 44 '+X(target)+' 62"/>').join("")+
    ["Sent","Delivered"].map((label,r)=>'<text x="0" y="'+(22+56*r)+'">'+label+'</text>'+
    [0,1,2].map(s=>'<circle cx="'+X(s)+'" cy="'+(18+56*r)+'" r="13"/><text x="'+X(s)+
      '" y="'+(23+56*r)+'" text-anchor="middle">'+s+'</text>').join("")).join("");
  by("bridge").setAttribute("aria-label",c.map((v,n)=>n+" maps to "+v).join(", "));
  by("meaning").textContent="For labels 0, 1, 2 the planner sends "+p.join(", ")+
    ". The executor’s native partner sends "+q.join(", ")+".";
  by("partial").hidden=grid[i][i][0]!==1 || grid[j][j][0]!==1;
  if(!by("partial").hidden){
    const tests=oneExample(tbl,members[i],members[j]);
    const avg=key=>fmt(tests.reduce((sum,t)=>sum+t[key],0)/tests.length);
    by("alternatives").innerHTML=tests.map(t=>"<tr><td>"+t.label+"</td><td>"+t.sent+" → "+
      t.wanted+"</td><td>"+t.preferred.join("")+"</td><td>"+fmt(t.one)+"</td><td>"+
      t.other.join("")+"</td><td>"+fmt(t.alternative)+"</td><td>"+fmt(t.uniform)+"</td></tr>").join("");
    by("partialSummary").textContent="On unseen labels the chosen rule averages "+avg("one")+
      ". Choosing the two compatible maps equally often scores "+avg("uniform")+".";
  }
  const schedule=game==="schedule";
  const header=["Request",schedule?"Planner block":"Target lamp", schedule?"Executor block":"Wiring", "Sent","Delivered",
                schedule?"Raw slot":"Raw input",schedule?"New slot":"New input","Required"];
  by("columns").innerHTML="<tr>"+header.map(txt=>"<th>"+txt+"</th>").join("")+"</tr>";
  const act=(a,t)=>'<td class="'+(a===t?"good":"bad")+'">'+a+(a===t?" hit":" miss")+"</td>";
  by("events").innerHTML=tbl.rows.map(([x,state,a],r)=>{
    const y=schedule?state:codes[state].join(""),m=p[x],delivered=c[m];
    return "<tr><td>"+(r+1)+"</td><td>"+x+"</td><td>"+y+"</td><td>"+m+"</td><td>"+delivered+
      "</td>"+act(e[3*state+m],a)+act(e[3*state+delivered],a)+"<td>"+a+"</td></tr>";
  }).join("");
  by("caseText").textContent="For this pair, "+grid[i][j][3]+" of "+tbl.rows.length+" requests succeed before translation and "+
    grid[i][j][4]+" after. "+(k===2?"The episode score squares the one-request rate.":"Each episode contains one request.");
  by("note").textContent=(schedule?"The booked slot must be free for both roles.":"Wiring lists the lamp reached by inputs 0, 1 and 2 in order.")+
    (l===8?" Each displayed symbol repeats eight times.":"")+" A hit means the action is correct.";
  paint();
}
function paint(){
  const cvs=by("matrix"),{width:w,height:h}=cvs.getBoundingClientRect();
  if(w<1||h<1)return;
  const ratio=window.devicePixelRatio||1;
  cvs.width=Math.round(w*ratio);cvs.height=Math.round(h*ratio);
  const ctx=cvs.getContext("2d");ctx.scale(ratio,ratio);
  if(!selected){ctx.fillStyle="#656565";ctx.font="14px system-ui";ctx.fillText("No policies in this selection",12,28);return;}
  const dx=w/cols.length,dy=h/rows.length;
  rows.forEach((i,r)=>cols.forEach((j,s)=>{
    ctx.fillStyle=color(grid[i][j][mode]);
    ctx.fillRect(Math.floor(s*dx),Math.floor(r*dy),Math.ceil(dx)+1,Math.ceil(dy)+1);
  }));
  const code=i=>tbl.teams[members[i]][0].join("");
  ctx.strokeStyle="rgba(255,255,255,0.85)";ctx.lineWidth=1;ctx.beginPath();
  rows.forEach((id,r)=>{if(r&&code(id)!==code(rows[r-1])){ctx.moveTo(0,r*dy);ctx.lineTo(w,r*dy);}});
  cols.forEach((id,s)=>{if(s&&code(id)!==code(cols[s-1])){ctx.moveTo(s*dx,0);ctx.lineTo(s*dx,h);}});
  ctx.stroke();
  const x=cols.indexOf(selected[1])*dx,y=rows.indexOf(selected[0])*dy;
  for(const [ink,size] of [["white",4],["#101010",2]]){ctx.strokeStyle=ink;ctx.lineWidth=size;
    ctx.strokeRect(x-Math.max(0,(9-dx)/2),y-Math.max(0,(9-dy)/2),Math.max(9,dx),Math.max(9,dy));}
}
function locate(ev){
  const b=by("matrix").getBoundingClientRect();
  const index=(v,l,ids)=>ids[Math.max(0, Math.min(ids.length-1,Math.floor(v/l*ids.length)))];
  return [index(ev.clientY-b.top,b.height,rows),index(ev.clientX-b.left,b.width,cols)];
}
by("matrix").onclick=ev=>{if(selected){selected=locate(ev);update();}};
by("matrix").onpointermove=ev=>{
  if(!selected || ev.pointerType==="touch")return;
  const [i,j]=locate(ev),t=by("tip"),b=by("matrix").getBoundingClientRect();
  t.textContent=tbl.teams[members[i]][0].join("")+" → "+tbl.teams[members[j]][0].join("")+" · "+fmt(grid[i][j][mode]);
  t.hidden=false;t.style.left=Math.min(b.width-t.offsetWidth,ev.clientX-b.left+8)+"px";
  t.style.top=Math.max(0,ev.clientY-b.top-36)+"px";
};
by("matrix").onpointerleave=()=>by("tip").hidden=true;
by("matrix").onkeydown=ev=>{
  if(!selected||!ev.key.startsWith("Arrow"))return;
  ev.preventDefault();const vertical=["ArrowUp","ArrowDown"].includes(ev.key), ids=vertical?rows:cols;
  const i=vertical?0:1,step=["ArrowUp","ArrowLeft"].includes(ev.key)?-1:1;
  selected[i]=ids[(ids.indexOf(selected[i])+step+ids.length)%ids.length];update();
};
by("next").onclick=()=>{
  const n=cols.length*rows.length,start=rows.indexOf(selected[0])*cols.length+cols.indexOf(selected[1]);
  for(let s=1;s<=n;s++){
    const v=(s+start)%n,i=rows[Math.floor(v/cols.length)],j=cols[v%cols.length];
    if(grid[i][j][0]<1){selected=[i,j];update();break;}
  }
};
by("reverse").onclick=()=>{
  [by("source").value,by("target").value]=[by("target").value,by("source").value];
  selected=selected.slice().reverse();filter();
};
by("scope").onclick=()=>{by("perfect").checked=false;by("source").value=by("target").value="all";filter();};
for(const id of ["source","target","perfect"])by(id).onchange=filter;
for(const id of ["p","e"])by(id).onchange=()=>{selected=[+by("p").value,+by("e").value];update();};
for(const id of ["raw","translated"])by(id).onclick=()=>{
  mode=Number(id==="translated");
  for(const item of ["raw","translated"])by(item).setAttribute("aria-pressed",item===id);
  paint();
};
for(const button of document.querySelectorAll("[data-game]")) button.onclick=()=>{
  game=button.dataset.game;
  for(const item of document.querySelectorAll("[data-game]"))item.setAttribute("aria-pressed",item===button);
  load();
};
by("legend").innerHTML="<span>0%</span>"+colors.map(c=>'<i style="background:'+c+'"></i>').join("")+"<span>100%</span>";
by("cell").onchange=load;
new ResizeObserver(paint).observe(by("plot"));
try {load();} catch(error) {showError();throw error;}
