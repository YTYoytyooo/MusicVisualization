"use strict";
const assert = require("node:assert/strict");
const S = require("../../workbench-web/workbench-state.js");

async function test() {
  const updates = S.createJobUpdates();
  let target = {id:"a",serial:1};
  let projectReads = 0, outputReads = 0;
  const results = [];
  const load = async id => ({project_id:id, renders:[++outputReads]});
  const flush = (fetchOutputs=load, refresh=async () => { projectReads++; }) =>
    updates.flush(refresh, () => target, fetchOutputs, rows => results.push(rows));

  const historical = {kind:"render",id:"old"};
  updates.completed(historical, "a", true);
  updates.completed(historical, "a");
  updates.completed({kind:"plan",id:"planning"}, "a");
  await flush();
  assert.equal(outputReads, 0);
  assert.equal(projectReads, 0);
  // Save/commit may temporarily make the editor unavailable.
  target = null;
  const job = {kind:"preview",id:"clip"};
  updates.completed(job, "a");
  updates.completed({kind:"render",id:"other"}, "b");
  await flush();
  assert.equal(outputReads, 0);
  target = {id:"a",serial:2};
  await assert.rejects(flush(async () => { throw new Error("offline"); }), /offline/);
  await assert.rejects(flush(() => load("wrong")), /不匹配/);
  assert.deepEqual(results, []);
  // While fetching, the user switches to a different revision of this project.
  await flush(id => {
    target = {id:"a",serial:3};
    return load(id);
  });
  assert.deepEqual(results, []);
  await flush(id => {
    target = {id:"b",serial:4};
    return load(id);
  });
  assert.deepEqual(results, []);
  await flush();
  target = {id:"a",serial:5};
  await flush();
  updates.completed(job, "a");
  await flush();
  assert.deepEqual(results, [[4],[5]]);
  assert.equal(projectReads, 0);
  // Coalesce changes and retry a failed catalog refresh.
  updates.completed({kind:"analyze",id:"new"}, "c");
  updates.completed({kind:"import_v2",id:"import"}, "d");
  await assert.rejects(flush(load,async () => { throw new Error("catalog"); }), /catalog/);
  await flush();
  await flush();
  assert.equal(projectReads,1);
  assert.equal(outputReads,5);
  // A file may be restored while a previous response is in flight.
  updates.requestOutputs("a");
  await flush(id => {
    updates.requestOutputs(id);
    return load(id);
  });
  assert.deepEqual(results,[[4],[5]]);
  await flush();
  await flush();
  assert.deepEqual(results,[[4],[5],[7]]);
  assert.equal(projectReads,1);
  console.log("PASS completion during save, revision/project switches, retry and independent output refresh");
}
test().catch(error => { console.error(error); process.exitCode=1; });
