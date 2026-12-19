"use strict";
// Exercise the actual application functions without importing any media.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const app = fs.readFileSync(path.resolve(__dirname, "../../workbench-web/app.js"), "utf8");
const start = app.indexOf("  async function refreshProjects(");
const end = app.indexOf("  function renderSystemControls(", start);
assert.ok(start >= 0 && end > start);
const controls = {};
function element(tag, text) {
  return {
    options: [], value: "", textContent: text, classList: {toggle() {}},
    append(option) { this.options.push(option); },
    replaceChildren() { this.options.length = 0; this.value = ""; }
  };
}
const $ = key => (controls[key] ??= element());
const panels = [1, 2].map(i => ({querySelector: k => $(i + k)}));
let open = false;
const requests = [], state = {};
const ctx = {
  document: {querySelectorAll: () => panels, querySelector: () => open},
  StudioWorkbenchState: require("../../workbench-web/workbench-state.js"),
  state, $, node: element, renderProjects() {},
  api(route) {
    if (route === "/api/bootstrap") return Promise.resolve({token:"local", projects:[{id:"p"}]});
    assert.equal(route, "/api/sources");
    return new Promise((resolve, reject) => requests.push({resolve, reject}));
  }
};
vm.createContext(ctx);
vm.runInContext(app.slice(start, end), ctx);
const catalog = {
  analyses: [{id:"a", systems:["b00", "b01"]}],
  library: [{name:"Song", path:"song.flac"}],
  v2_projects: [{id:"old", path:"old/"}]
};
async function check() {
  await ctx.refreshProjects();
  ctx.invalidateSources();
  assert.equal(state.projects[0].id, "p");
  assert.equal(requests.length, 0);
  open = true;
  const load = ctx.refreshSources();
  assert.equal(ctx.refreshSources(), load);
  assert.equal(requests.length, 1);
  requests[0].reject(new Error("offline"));
  await load;
  for (const p of panels) {
    assert.match(p.querySelector(".catalog-state").textContent, /offline/);
    assert.equal(p.querySelector(".catalog-retry").hidden, false);
  }
  const retry = ctx.refreshSources();
  requests[1].resolve(catalog);
  await retry;
  assert.equal(ctx.refreshSources(), null);
  assert.equal(requests.length, 2);
  $("analysis-source").value = "a";
  $("analysis-driver").value = "b01";
  $("library-select").value = "song.flac";
  $("v2-source").value = "old/";
  // A later explicit refresh must win, including selection preservation.
  ctx.invalidateSources();
  const update = ctx.refreshSources();
  ctx.invalidateSources();
  assert.equal(requests.length, 3);
  requests[2].resolve({analyses:[]});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 4);
  requests[3].resolve(catalog);
  await update;
  assert.equal($("analysis-source").value, "a");
  assert.equal($("analysis-driver").value, "b01");
  assert.equal($("v2-source").value, "old/");
  assert.equal($("library-select").value, "song.flac");
  for (const p of panels) assert.equal(p.querySelector(".catalog-retry").hidden, true);
  open = false;
  ctx.invalidateSources();
  assert.equal(requests.length, 4);
  open = true;
  const next = ctx.refreshSources();
  requests[4].resolve({analyses:[],library:[],v2_projects:[]});
  await next;
  assert.equal($("analysis-driver").value, "");
  assert.equal($("library-select").value, "");
  assert.equal($("v2-source").value, "");
  console.log("PASS lazy catalogs, overlapping loads, retry, refresh and valid selections");
}
check().catch(error => {console.error(error);process.exitCode = 1;});
