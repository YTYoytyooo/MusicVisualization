"use strict";
const assert = require("node:assert/strict");
const {sameRecording} = require("../../workbench-web/workbench-state.js");
const project = {id:"p-example", audio_sha256:"a".repeat(64), duration:11.345, duration_us:11345000};
assert(sameRecording(project, {...project, source_system:"b01", current_revision:"r000004"}));
for (const other of [undefined, null, {}, {id:"p-example"},
  {...project, id:"different-project"}, {...project, audio_sha256:"f".repeat(64)},
  {...project, duration:11.346}, {...project, duration_us:11345001}]) {
  assert.equal(sameRecording(project, other), false);
  assert.equal(sameRecording(other, project), false);
}
for (const invalid of [{audio_sha256:""}, {audio_sha256:"z".repeat(64)}, {duration_us:11345001},
  {duration:"11.345"}, {audio_sha256:[project.audio_sha256]}, {duration_us:null}]) {
  const bad = {...project, ...invalid};
  assert.equal(sameRecording(bad, bad), false);
}
console.log("PASS: only a verified matching project, audio identity and clock can retain the view");
