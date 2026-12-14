"use strict";
// Optional local or hosted Chrome check. Only the open, standalone explorer runs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { chromium } = require("playwright-core");
const axe = require("axe-core");
const html = fs.readFileSync("explorer.html", "utf8");

async function verify(browser, width) {
  const page = await browser.newPage({viewport:{width,height:850},reducedMotion:"reduce"});
  const errors = [];
  const by = id=>page.locator("#"+id);
  const activate = id=>by(id).press("Enter");
  const read = id=>by(id).textContent();
  page.on("pageerror", error=>errors.push(error.message));
  const entry = "https://example.test/explorer.html";
  await page.route("**/*", route=>{
    if(route.request().url()===entry)
      return route.fulfill({contentType:"text/html; charset=utf-8",body:html});
    errors.push("Unexpected resource request");
    return route.abort();
  });
  async function inspect(state) {
    await page.screenshot({path:`work/screens/${state}-${width}.png`,fullPage:true});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    const violations=await page.evaluate(async()=>{
      const result=await window.axe.run({runOnly:{
        type:"tag",values:["wcag2a","wcag2aa","wcag21a","wcag21aa","wcag22aa"]
      }});
      return result.violations.map(v=>[v.id,v.nodes.map(n=>[n.target,n.failureSummary])]);
    });
    assert.deepEqual(violations,[]);
  }
  try {
    await page.goto(entry);
    await page.evaluate(axe.source);
    assert.equal(await read("both"),"37.1%");
    await activate("gap");
    await page.locator("#matrix:focus").waitFor();
    const before=await read("before");
    await activate("reverse");
    assert.notEqual(await read("before"),before);
    assert.equal(await read("both"),"37.1%");
    await inspect("matched");
    await activate("scope");
    assert.match(await read("comparison"),/^110,224 /);
    await activate("zoom");
    await page.locator("#matrix:focus").waitFor();
    await page.keyboard.press("Control+End");
    assert.match(await read("selection"),/^Row 332, column 332/);
    const ring=await by("cursor").boundingBox();
    assert.ok(ring.width>=27.9&&ring.height>=27.9);
    await page.keyboard.press("ArrowRight");
    assert.match(await read("selection"),/^Row 332, column 1/);
    await by("matrix").click({position:{x:5,y:5}});
    assert.match(await read("selection"),/column 1 /);
    await inspect("enlarged");
    await activate("worked");
    await page.locator("#pairTitle:focus").waitFor();
    assert.equal(await read("pId"),"main.gated.credit.301.0");
    assert.equal(await read("eId"),"panel.product.credit.502.0");
    assert.equal(await read("before"),"0.0%");
    assert.equal(await read("after"),"100.0%");
    assert.equal(await page.locator("#events tr").count(),18);
    await inspect("exchange");
    await by("source").selectOption("only-ind-fixed");
    assert.equal(await read("count"),"0");
    assert.equal(await read("pId"),"");
    assert.equal(await by("zoom").isDisabled(),true);
    await activate("matched");
    assert.equal(await read("count"),"2,295");
    assert.deepEqual(errors,[]);
  } finally {
    await page.close();
  }
}

(async()=>{
  fs.mkdirSync("work/screens",{recursive:true});
  const browser=await chromium.launch({channel:"chrome"});
  try {
    for(const width of [320,390,768,1440])await verify(browser,width);
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
