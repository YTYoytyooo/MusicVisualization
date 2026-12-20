"use strict";
// Called by browser_smoke.py with a fresh test project and no job manager.
const assert = require("node:assert/strict");
const path = require("node:path");
const {chromium} = require("playwright");
const [port, chrome, screenshots, primary, secondary, short] = process.argv.slice(2);
assert.match(port, /^\d+$/);
const origin = "http://127.0.0.1:" + port;
const shot = (page, name) => screenshots && page.screenshot({
  path: path.join(screenshots, name + ".png"), animations: "disabled"
});

async function ready(page, revision) {
  await page.waitForFunction(id => !document.querySelector("#editor")?.inert &&
    document.querySelector("#revision-select")?.value === id &&
    document.querySelector("#source-system")?.value === "b01", revision);
}

async function edit(page, value) {
  await page.bringToFront();
  for (const [id, number] of [["edit-start", 4.25], ["edit-value", value]]) {
    const input = page.locator("#" + id);
    await input.fill(String(number));
    await input.press("Enter");
    await page.waitForFunction(() => document.querySelector("#draft-state").textContent.includes("草稿已修改") &&
      !document.querySelector("#source-system").disabled);
  }
}

async function workflow(browser) {
  const ctx = await browser.newContext({viewport: {width: 1366, height: 800}, locale: "zh-CN"});
  ctx.setDefaultTimeout(12000);
  const errors = [], writes = [];
  let interruptRead = true, firstPage;
  await ctx.route("**/*", async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== origin) {
      errors.push("Unexpected origin: " + url.origin);
      return route.abort();
    }
    if (url.pathname.endsWith("/audio") && request.frame().page() === firstPage)
      return route.fulfill({status: 200, contentType: "audio/wav", body: "broken fixture"});
    if (url.pathname.endsWith("/revisions") && request.method() === "POST")
      writes.push(request.postDataJSON().base_revision);
    if (interruptRead && url.searchParams.get("revision") === "r000001" && request.method() === "GET") {
      interruptRead = false;
      return route.fulfill({status: 503, json: {error: "受控回读故障"}});
    }
    await route.continue();
  });
  async function open(revision, interruptAudio = false) {
    const page = await ctx.newPage();
    if (interruptAudio) firstPage = page;
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(origin, {waitUntil: "domcontentloaded"});
    await page.locator("#project-list .active").waitFor();
    if (await page.locator("#project-list .active").getAttribute("data-project-id") !== primary)
      await page.locator('[data-project-id="' + primary + '"]').click();
    await ready(page, revision);
    assert.equal(await page.locator("#project-list .active").getAttribute("data-project-id"), primary);
    return page;
  }
  const a = await open("r000000", true), b = await open("r000000");
  await a.bringToFront();
  await a.locator("#playhead").fill("1.5");
  await a.locator("#playhead").press("Tab");
  await a.waitForFunction(() => document.querySelector("#value-V").textContent === "V —");
  assert.equal(await a.locator("#value-A").textContent(), "A 0.200");
  await a.locator("#sample-previous").click();
  assert.equal(Number(await a.locator("#playhead").inputValue()),1);
  await a.locator("#sample-next").click();
  assert.equal(Number(await a.locator("#playhead").inputValue()),1.5);
  assert.match(await a.locator("#sample-position").textContent(),/4 \/ 24/);
  assert.equal(await a.locator("#value-V").textContent(),"V —");
  assert.equal(await a.locator("#value-A").textContent(),"A 0.200");
  await a.setViewportSize({width: 320, height: 780});
  const retry = a.locator("#retry-audio");
  await retry.waitFor({state: "visible"});
  const clock = await a.locator("#clock").boundingBox();
  const warning = await a.locator("#audio-error").boundingBox();
  assert.ok(clock.y + clock.height < warning.y);
  assert.equal(await a.evaluate(() => document.documentElement.scrollWidth), 320);
  await retry.scrollIntoViewIfNeeded();
  await shot(a, "audio-retry");
  firstPage = null;
  await retry.click();
  await a.waitForFunction(() => {
    const media = document.querySelector("#audio");
    return document.querySelector("#audio-error").hidden && media.readyState >= 1 &&
      media.paused && !media.seeking && Math.abs(media.currentTime - 1.5) < .001;
  });
  await a.setViewportSize({width: 1366, height: 800});
  await a.locator("#loop-a").fill("8.2");
  await a.locator("#loop-b").fill("8.3");
  await a.locator("#render-ab").click();
  assert.match(await a.locator("#render-estimate").innerText(), /片段 · 3 帧 · 30 FPS/);
  await shot(a, "range");
  await edit(a, .34);
  await edit(b, -.23);
  await a.bringToFront();
  await a.locator("#view-start").fill("4.1");
  await a.locator("#view-end").fill("4.7");
  await a.locator("#view-apply").click();
  await a.locator("#playhead").fill("4.25");
  await a.locator("#playhead").press("Tab");
  await a.locator("#save-revision").click();
  await a.locator("#save-recovery").waitFor({state: "visible"});
  assert.match(await a.locator("#save-recovery").innerText(), /r000001/);
  await a.locator("#save-recovery").scrollIntoViewIfNeeded();
  await shot(a, "read-retry");
  await a.locator("#recover-save").click();
  await ready(a, "r000001");
  assert.deepEqual(writes, ["r000000"]);
  assert.equal(await a.locator("#loop-a").inputValue(), "8.2");
  assert.equal(await a.locator("#loop-b").inputValue(), "8.3");
  assert.equal(await a.locator("#view-start").inputValue(), "4.100");
  assert.equal(await a.locator("#view-end").inputValue(), "4.700");
  assert.equal(await a.locator("#playhead").inputValue(), "4.250");
  assert.equal(await a.locator("#value-V").textContent(), "V 0.340");
  await b.bringToFront();
  await b.locator("#save-revision").click();
  await b.waitForFunction(() => document.querySelector("#notice").textContent.includes("版本已变化"));
  await a.close();
  await b.close();

  const restored = await open("r000001");
  await restored.setViewportSize({width: 390, height: 844});
  await restored.locator("#other-drafts button").click();
  await ready(restored, "r000000");
  const restore = restored.getByRole("button", {name: "恢复草稿", exact: true});
  await restore.scrollIntoViewIfNeeded();
  await shot(restored, "historical-draft");
  assert.equal(await restored.evaluate(() => document.documentElement.scrollWidth), 390);
  await restore.click();
  await restored.waitForFunction(() => document.querySelector("#notice").textContent.includes("已恢复并校验"));
  await restored.locator("#save-revision").click();
  await restored.locator("#action-accept").click();
  await ready(restored, "r000002");
  assert.deepEqual(writes, ["r000000", "r000000", "r000001"]);
  await restored.locator("#view-start").fill("5");
  await restored.locator("#view-end").fill("7");
  await restored.locator("#view-apply").click();
  for (const id of ["acoustic-timeline","legacy-reference"]) {
    const canvas=restored.locator("#"+id);
    await canvas.evaluate(el=>{el.closest("details").open=true;});
    await restored.locator("#"+id+'[data-ready="true"]').waitFor();
    // Tapping the labels or the right margin stays inside the visible 5–7 s window.
    await canvas.click({position:{x:10,y:35}});
    assert.equal(Number(await restored.locator("#playhead").inputValue()),5);
    const width=await canvas.evaluate(el=>el.clientWidth);
    await canvas.click({position:{x:width-1,y:35}});
    assert.equal(Number(await restored.locator("#playhead").inputValue()),7);
    assert.ok(await restored.locator("#"+id+"+.plot-marker").isVisible());
  }
  assert.match(await restored.locator("#legacy-reference-values").innerText(),/0\.350.*未独立验证.*-0\.150.*0\.600/);
  assert.match(await restored.locator("#acoustic-readout").innerText(),/-12\.0 dBFS.*800 Hz/);
  await shot(restored,"reference-tracks");
  await restored.locator("#playhead").fill("6.3");
  await restored.locator("#playhead").press("Tab");
  await restored.locator("#project-toggle").click();
  await restored.locator('[data-project-id="' + secondary + '"]').click();
  await ready(restored, "r000000");
  assert.equal(await restored.locator("#project-list .active").getAttribute("data-project-id"), secondary);
  assert.equal(Number(await restored.locator("#playhead").inputValue()), 0);
  assert.equal(Number(await restored.locator("#view-start").inputValue()), 0);
  assert.equal(Number(await restored.locator("#view-end").inputValue()), 12);
  for(const id of ["acoustic-timeline","legacy-reference"]){
    const canvas=restored.locator("#"+id);
    assert.ok(await restored.locator("#"+id+"+.plot-marker").isHidden());
    await canvas.click({position:{x:120,y:30}});
    assert.equal(Number(await restored.locator("#playhead").inputValue()),0);
  }
  await restored.locator("#view-start").fill("8");
  await restored.locator("#view-end").fill("11");
  await restored.locator("#view-apply").click();
  await restored.locator("#playhead").fill("10.2");
  await restored.locator("#playhead").press("Tab");
  await restored.locator("#project-toggle").click();
  await restored.locator('[data-project-id="' + short + '"]').click();
  await restored.waitForFunction(id => !document.querySelector("#editor").inert &&
    (document.querySelector("#project-list .active")?.dataset.projectId === id ||
     !document.querySelector("#notice").hidden), short);
  await shot(restored,"switch-to-short");
  assert.equal(await restored.locator("#project-title").textContent(),"Short project",
    await restored.locator("#notice").innerText());
  await restored.waitForFunction(()=>document.querySelector("#audio").duration===3);
  assert.equal(Number(await restored.locator("#playhead").inputValue()),0);
  assert.equal(Number(await restored.locator("#view-start").inputValue()),0);
  assert.equal(Number(await restored.locator("#view-end").inputValue()),3);
  assert.equal(Number(await restored.locator("#loop-b").inputValue()),3);
  assert.match(await restored.locator("#sample-position").innerText(),/1 \/ 6/);
  assert.deepEqual(errors, []);
  await ctx.close();
  console.log("PASS: independent gaps, A/B frames, read retry, conflicting edits and mobile draft recovery");
}

async function main() {
  const browser = await chromium.launch({
    headless: true, chromiumSandbox: true, executablePath: chrome || undefined,
    args: ["--disable-background-networking", "--mute-audio", "--disable-sync"]
  });
  try {
    console.log("Chromium", browser.version());
    await workflow(browser);
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
