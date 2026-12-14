"use strict";
const by = id => document.getElementById(id);
const fmt = x => (100*x).toFixed(1)+"%";
const number = n => n.toLocaleString("en-US");
let all, viewRows=[], viewCols=[], zoomed=false;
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
function clearPair(){
  selected=null;
  by("partial").hidden=true;
  for(const id of ["events","bridge","meaning","es","ps","caseText","note","columns","p","e",
                    "pId","eId","partialSummary","alternatives","reversed"])by(id).replaceChildren();
  by("p").title=by("e").title="";
  by("bridge").setAttribute("aria-label","No selected dictionary");
  by("matrix").setAttribute("aria-label","No pairs match the filters.");
  by("selection").textContent="No pair selected.";
  by("before").textContent=by("after").textContent="—";
  by("tip").hidden=by("cursor").hidden=true;
  by("tip").textContent="";
}
function showError() {
  clearPair();
  rows=[];cols=[];viewRows=[];viewCols=[];
  for(const id of ["mean","cal","min","both","bothLabel","count","comparison","selection","rowaxis","colaxis"])
    by(id).textContent="";
  by("matrix").width=0;
  by("matrix").tabIndex=-1;
  by("matrix").setAttribute("aria-label","Unverified view");
  by("headline").textContent="This view could not be verified.";
  by("content").hidden=true;
  by("failure").hidden=false;
}

function load(worked=false){
  try {
    all ||= JSON.parse(by("data").textContent);
    [k,l] = Array.from(by("cell").value, Number);
    tbl = all[game+"-k"+k+"l"+l];
    members = Object.keys(tbl.teams).sort();
    let checksum = identity(tbl,members);
    grid = members.map((a,i)=>members.map((b,j)=>{
      const r=scorePair(tbl,members,k,i,j);
      checksum=fold(checksum,r);
      return r;
    }));
    if(checksum!==tbl.check){showError();return;}
    by("failure").hidden=true;
    by("content").hidden=false;
    const arms=Array.from(new Set(members.filter(x=>x.startsWith("main.")).map(x=>x.split(".")[2])));
    const filters=[...groups,...arms.map(m=>["only-"+m, "Focal · "+methods[m]])];
    for(const id of ["source","target"])
      options(by(id),filters,by(id).value || (id==="source"?"main":"panel"));
    selected=worked ? ["main.gated.credit.301.0","panel.product.credit.502.0"].map(id=>members.indexOf(id)) : null;
    filter();
  } catch(error) {
    showError();
  }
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
  const stats=directionStats(grid,rows,cols);
  const {n,misses,changed,example}=stats;
  by("count").textContent=number(n);
  for(const [id,v] of [["mean",stats.raw],["cal",stats.translated],["min",stats.low],["both",stats.both]])
    by(id).textContent=n?fmt(v):"—";
  by("headline").textContent=n ?
    number(misses)+" of "+number(n)+" filtered cells miss a request before translation." :
    "No pairs meet these filters. Clear the native score filter or choose all teams.";
  const paper=by("perfect").checked && k===1 && l===1 &&
    [by("source").value,by("target").value].sort().join("/")==="main/panel";
  by("bothLabel").textContent=paper?"Paper sample · raw in both directions":"Raw in both directions";
  by("comparison").textContent=n ?
    number(stats.directions)+" distinct ordered pairs. Reversing the matrix gives "+fmt(stats.reverse)+
    " raw. "+number(changed)+" of "+number(n)+" cells change score." :
    "Choose a different group to compare both directions.";
  by("gap").disabled=!changed;
  by("p").disabled=by("e").disabled=by("reverse").disabled=by("zoom").disabled=!n;
  by("matrix").tabIndex=n?0:-1;
  by("next").disabled=!misses;
  by("trace").hidden=!n;
  by("tip").hidden=true;
  if(!n) {
    clearPair();
    paint();return;
  }
  if(!selected || !rows.includes(selected[0]) || !cols.includes(selected[1]))
    selected=example || [rows[0],cols[0]];
  for(const [id,ids] of [["p",rows],["e",cols]])
    options(by(id),ids.map(i=>[String(i),titleFor(members[i])]));
  update(true);
}
function update(redraw=false){
  if(!selected)return;
  const [i,j] = selected, [p] = tbl.teams[members[i]], [q] = tbl.teams[members[j]];
  const [x,y,d] = grid[i][j], c=codes[d];
  for (const [id,index] of [["p",i],["e",j]]){
    by(id).value=String(index);
    by(id+"s").textContent=fmt(grid[index][index][0])+" native";
    by(id).title=by(id+"Id").textContent=members[index];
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
  by("events").innerHTML=tracePair(tbl,members[i],members[j],d).map((step,r)=>{
    const {x,state,required:a,sent:m,delivered,raw,translated}=step;
    const y=schedule?state:codes[state].join("");
    return "<tr><td>"+(r+1)+"</td><td>"+x+"</td><td>"+y+"</td><td>"+m+"</td><td>"+delivered+
      "</td>"+act(raw,a)+act(translated,a)+"<td>"+a+"</td></tr>";
  }).join("");
  by("caseText").textContent="For this pair, "+grid[i][j][3]+" of "+tbl.rows.length+" requests succeed before translation and "+
    grid[i][j][4]+" after. "+(k===2?"The episode score squares the one-request rate.":"Each episode contains one request.");
  by("note").textContent=(schedule?"The booked slot must be free for both roles.":"Wiring lists the lamp reached by inputs 0, 1 and 2 in order.")+
    (l===8?" Each displayed symbol repeats eight times.":"")+" A hit means the action is correct.";
  by("tip").hidden=true;
  by("reversed").textContent="Reversed · "+fmt(grid[j][i][0])+" raw · "+fmt(grid[j][i][1])+" translated";
  if(redraw || !viewRows.includes(i) || !viewCols.includes(j))paint();
  else highlight();
}

function highlight(){
  const [i,j]=selected, cursor=by("cursor");
  cursor.hidden=false;
  by("matrix").setAttribute("aria-label","Partner matrix. "+members[i]+" to "+members[j]+
    ". Use arrow keys to move or select each team below.");
  cursor.style.width=(100/viewCols.length)+"%";
  cursor.style.height=(100/viewRows.length)+"%";
  cursor.style.left=(100*(viewCols.indexOf(j)+.5)/viewCols.length)+"%";
  cursor.style.top=(100*(viewRows.indexOf(i)+.5)/viewRows.length)+"%";
  by("selection").textContent="Row "+(rows.indexOf(i)+1)+", column "+(cols.indexOf(j)+1)+
    " · "+(mode?"Translated ":"Raw ")+fmt(grid[i][j][mode])+" · Reverse "+fmt(grid[j][i][mode]);
}

function viewport(ids,selectedId,length){
  if(!zoomed)return ids;
  const count=Math.max(1,Math.floor(length/28));
  const start=Math.max(0,Math.min(ids.indexOf(selectedId)-Math.floor(count/2),ids.length-count));
  return ids.slice(start,start+count);
}

function paint(){
  const cvs=by("matrix"),{width:w,height:h}=cvs.getBoundingClientRect();
  if(w<1||h<1)return;
  const ratio=Math.min(2,window.devicePixelRatio||1);
  viewRows=viewport(rows,selected?.[0],h);viewCols=viewport(cols,selected?.[1],w);
  function span(ids,shown){
    const first=ids.indexOf(shown[0])+1;
    return ids.length===shown.length?ids.length:first+"–"+(first+shown.length-1)+" of "+ids.length;
  }
  by("rowaxis").textContent=span(rows,viewRows)+" planners ↓";
  by("colaxis").textContent=span(cols,viewCols)+" executors →";
  by("scale").textContent=zoomed&&selected?"Rounded percentages":"Score";
  cvs.width=Math.max(viewCols.length,Math.round(w*ratio));
  cvs.height=Math.max(viewRows.length,Math.round(h*ratio));
  const ctx=cvs.getContext("2d");
  if(!selected){
    by("cursor").hidden=true;
    ctx.scale(ratio,ratio);
    ctx.fillStyle="#595959";ctx.font="14px system-ui";
    ctx.fillText("No policies in this selection",12,28);
    return;
  }
  const x=i=>Math.round(i*cvs.width/viewCols.length), y=i=>Math.round(i*cvs.height/viewRows.length);
  if(zoomed){
    ctx.font="600 "+(12*ratio)+"px system-ui";
    ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.strokeStyle="rgba(16,36,72,.28)";ctx.lineWidth=ratio;
  }
  viewRows.forEach((i,r)=>viewCols.forEach((j,s)=>{
    const value=grid[i][j][mode],left=x(s),top=y(r),width=x(s+1)-left,height=y(r+1)-top;
    ctx.fillStyle=color(value);
    ctx.fillRect(left,top,width,height);
    if(zoomed){
      ctx.strokeRect(left,top,width,height);
      ctx.fillStyle=value>=6/9?"white":"black";
      ctx.fillText(String(Math.round(100*value)),left+width/2,top+height/2);
    }
  }));
  const code=i=>tbl.teams[members[i]][0].join("");
  ctx.strokeStyle="rgba(255,255,255,0.85)";ctx.lineWidth=ratio;ctx.beginPath();
  viewRows.forEach((id,r)=>{if(r&&code(id)!==code(viewRows[r-1])){ctx.moveTo(0,y(r));ctx.lineTo(cvs.width,y(r));}});
  viewCols.forEach((id,s)=>{if(s&&code(id)!==code(viewCols[s-1])){ctx.moveTo(x(s),0);ctx.lineTo(x(s),cvs.height);}});
  ctx.stroke();
  highlight();
}
function locate(ev){
  const b=by("matrix").getBoundingClientRect();
  const index=(v,l,ids)=>ids[Math.max(0, Math.min(ids.length-1,Math.floor(v/l*ids.length)))];
  return [index(ev.clientY-b.top,b.height,viewRows),index(ev.clientX-b.left,b.width,viewCols)];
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
  if(!selected)return;
  if(ev.key==="Home"||ev.key==="End"){
    ev.preventDefault();
    const at=ev.key==="Home"?0:-1;
    selected[1]=cols.at(at);
    if(ev.ctrlKey||ev.metaKey)selected[0]=rows.at(at);
  }else if(ev.key.startsWith("Arrow")){
    ev.preventDefault();
    const vertical=["ArrowUp","ArrowDown"].includes(ev.key), ids=vertical?rows:cols;
    const i=vertical?0:1,step=["ArrowUp","ArrowLeft"].includes(ev.key)?-1:1;
    selected[i]=ids[(ids.indexOf(selected[i])+step+ids.length)%ids.length];
  }else return;
  update();
};
function advance(eligible){
  if(mode)by("raw").onclick();
  const n=cols.length*rows.length,start=rows.indexOf(selected[0])*cols.length+cols.indexOf(selected[1]);
  for(let s=1;s<=n;s++){
    const v=(s+start)%n,i=rows[Math.floor(v/cols.length)],j=cols[v%cols.length];
    if(eligible(i,j)){selected=[i,j];update();break;}
  }
}
by("next").onclick=()=>advance((i,j)=>grid[i][j][0]<1);
by("gap").onclick=()=>{
  advance((i,j)=>grid[i][j][0]!==grid[j][i][0]);
  by("matrix").focus();
};
by("zoom").onclick=()=>{
  zoomed=!zoomed;
  by("zoom").setAttribute("aria-pressed",zoomed);
  paint();
  by("matrix").focus();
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
function choose(current,worked=false){
  game=current;
  for(const item of document.querySelectorAll("[data-game]"))item.setAttribute("aria-pressed",item.dataset.game===game);
  load(worked);
}
for(const button of document.querySelectorAll("[data-game]"))button.onclick=()=>choose(button.dataset.game);
function resetSample(worked){
  by("cell").value="11";
  by("source").value="main";by("target").value="panel";by("perfect").checked=true;
  zoomed=false;mode=0;
  for(const id of ["raw","translated","zoom"])by(id).setAttribute("aria-pressed",id==="raw");
  choose(worked?"circuit":game,worked);
  if(worked&&selected)by("pairTitle").focus();
}
by("worked").onclick=()=>resetSample(true);
by("matched").onclick=()=>resetSample(false);
by("legend").innerHTML="<span>0%</span>"+colors.map(c=>'<i style="background:'+c+'"></i>').join("")+"<span>100%</span>";
by("cell").onchange=()=>load();
new ResizeObserver(paint).observe(by("plot"));
load();
