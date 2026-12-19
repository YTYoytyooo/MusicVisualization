"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const T = require("../../workbench-web/timeline-math.js");

// Independent integer-microsecond oracle, checking each pixel against every
// half-open source block. A -1 means no data, zero is a valid silent block.
function expected(times, peaks, from, to, width, duration) {
  return Array.from({length:width}, (_, x) => {
    const begin = from * width + x * (to - from);
    const end = begin + (to - from);
    let highest = -1;
    for (let i = 0; i < times.length; i++) {
      const stop = Math.min(duration, times[i] + 50000, times[i + 1] ?? duration);
      if (times[i] >= stop || times[i] * width >= end || stop * width <= begin) continue;
      const peak = peaks[i];
      if (Number.isFinite(peak) && peak >= 0) highest = Math.max(highest, Math.min(peak, 1));
    }
    return highest;
  });
}
let cases = 0, columns = 0;
function compare(times, peaks, from, to, duration) {
  const seconds = Object.freeze(times.map(t => t / 1e6));
  Object.freeze(peaks);
  for (const width of [1, 2, 3, 52, 213, 639, 1158]) {
    const actual = T.waveformPeaks(seconds, peaks, from / 1e6, to / 1e6, width, duration / 1e6);
    assert.deepEqual([...actual], expected(times, peaks, from, to, width, duration));
    cases++; columns += width;
  }
}
for (const origin of [0, 8200000, 317850000, 3600000000]) {
  for (const hop of [49977, 50000]) {
    const times = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11].map(i => origin + i * hop);
    const peaks = [.4, .3, 1.01, .005, 0, null, NaN, .3, .5, .375];
    for (const [from, to] of [[0, 600000], [13000, 113000], [hop, 2*hop], [2*hop, 3*hop],
                              [4*hop, 6*hop], [300000, 387000], [550000, 600000]]) {
      compare(times, peaks, origin + from, origin + to, origin + 579119);
    }
  }
}
compare([], [], 0, 100000, 100000);

// The actual cached draw function must still move the cursor and repaint on
// data, clock or screen-density changes.
const src = fs.readFileSync(path.resolve(__dirname, "../../workbench-web/app.js"), "utf8");
const begin = src.indexOf("  let paintedWaveform;"), end = src.indexOf("  function shadeImpact(", begin);
assert.ok(begin > 0 && end > begin);
let paints = 0, cursors = 0;
const ctx = {scale(){}, clearRect(){paints++;}, beginPath(){}, moveTo(){}, lineTo(){},
             stroke(){}, fillRect(){}, fillText(){}};
const canvas = {getContext: () => ctx, clientWidth: 500};
const data = {times:[0, .05], peaks:[.25, .75]}, range = {start:0, end:.1};
const state = {data:{timeline:{waveform:data}, project:{duration:.1}}};
const window = {devicePixelRatio: 1};
const draw = vm.runInNewContext(src.slice(begin, end) + "\ndrawWaveform",
  {window, state, StudioTimeline:T, $:()=>canvas, trackCursor:()=>{cursors++;}, viewRange:()=>range});
draw(); draw(); draw();
assert.equal(paints, 1); assert.equal(cursors, 3);
range.start = .025; draw();
state.data.timeline.waveform = {...data}; draw();
window.devicePixelRatio = 2; draw();
canvas.clientWidth = 700; draw();
state.data.project.duration = .09; draw();
state.data.timeline.waveform = null; draw();
state.data.timeline.waveform = data; draw();
assert.equal(paints, 8); assert.equal(cursors, 10);
console.log({cases, columns, paints, cursors});
