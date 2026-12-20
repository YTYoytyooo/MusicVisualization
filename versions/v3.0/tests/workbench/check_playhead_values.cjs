"use strict";
// Compare paused cursor values with the production rules, including times
// that are deliberately absent from the drawing grid.
const assert = require("node:assert/strict");
const T = require("../../workbench-web/timeline-math.js");
const near = (row, expected) => expected.forEach((v, i) => {
  if (v === null) assert.equal(row[i], null);
  else assert.ok(Number.isFinite(row[i]) && Math.abs(row[i] - v) < 1e-12, row[i] + " != " + v);
});

const times = [1000, 501000, 1001000, 1600000];
const raw = [[0, -.5], [null, .5], [1, .75], [-.25, null]];
const smoothing = {enabled: true, window_seconds: .1};
const edits = [
  {id:"point", layer:"emotion", field:"arousal", operation:"point_target", value:1,
    time_us:301000, transition_in_us:300000, transition_out_us:200000, interpolation:"smoothstep"},
  {id:"offset", layer:"emotion", field:"valence", operation:"interval_offset",
    start_us:500000, end_us:850000, value:.2},
  {id:"manual", layer:"emotion", field:"valence", operation:"interval_set",
    start_us:1510000, end_us:1550000, value:.7}
];
const preview = T.emotionPreview(raw, times, 2300000, edits, smoothing, 500000);
const before = JSON.stringify(preview);
const at = t => T.emotionAt(preview, t);
assert.ok(!preview.times_us.includes(119234));
const step = at(119234), fraction = 118234 / 300000;
const base = -.5 + 118234 / 500000, weight = fraction * fraction * (3 - 2 * fraction);
near(step.raw, [0, -.5]);
near(step.baseline, [0, base]);
near(step.effective, [0, base * (1 - weight) + weight]);
near(at(301000).effective, [0, 1]);
near(at(500000).baseline, [0, .498]);
const tailWeight = .005 * .005 * (3 - 2 * .005);
near(at(500000).effective, [.2, .498 * (1 - tailWeight) + tailWeight]);
near(at(701125).effective, [null, .5 + .25 * 200125 / 500000]);
near(at(0).raw, [null, null]);
near(at(1333333).baseline, [1, .75]);
near(at(1501000).raw, [1, .75]);
near(at(1501001).baseline, [null, null]);
near(at(1522345).raw, [null, null]);
near(at(1522345).effective, [.7, null]);
near(at(2300000).effective, [null, null]);
near(T.emotionAt(T.emotionPreview(raw,times,2300000,[],null,500000,true),2300000).raw,[-.25,null]);

// Native, legacy and all display points use the same evaluator.
const legacy = T.emotionPreview([[.2,.4],[null,.8]],100000,200000,[],smoothing);
near(T.emotionAt(legacy,75000).baseline,[.2,.7]);
near(T.emotionAt(legacy,140000).baseline,[null,.8]);
for (const p of [preview, legacy]) {
  p.times_us.forEach((t, i) => {
    const point = T.emotionAt(p,t);
    for (const field of ["raw","baseline","effective"]) near(point[field], p[field][i]);
  });
}
assert.equal(T.emotionAt(JSON.parse(before),119234), null);
assert.throws(() => at(-1));
assert.throws(() => at(2.4));
assert.throws(() => at(2300001));
step.effective[1] = 0;
step.raw[0] = .5;
edits[0].value = 0;
raw[0][0] = .5;
times[0] = 99999;
smoothing.enabled = false;
near(at(119234).raw, [0, -.5]);
near(at(119234).baseline, [0,base]);
near(at(301000).effective,[0,1]);
assert.equal(JSON.stringify(preview),before);
// The navigation clock is immutable too. Gaps and missing dimensions are
// still inspectable rows, but intervals without an observation stay empty.
const position=t=>T.nativePosition(preview,t);
assert.equal(position(0).next,1000);
assert.equal(position(0).previous,null);
assert.equal(position(0).gap,true);
assert.deepEqual(position(501000),{index:1,count:4,time:501000,exact:true,gap:false,previous:1000,next:1001000});
assert.equal(position(501001).previous,501000);
assert.equal(position(501001).next,1001000);
assert.equal(position(1501000).gap,false);
assert.equal(position(1501001).gap,true);
assert.equal(position(1501001).next,1600000);
assert.equal(position(1600000).next,null);
assert.equal(position(2300000).previous,1600000);
assert.equal(position(2300000).gap,true);
assert.equal(T.nativePosition(legacy,75000).next,100000);
assert.equal(T.nativePosition(legacy,100000).previous,0);
assert.equal(T.nativePosition(legacy,200000).next,null);
assert.equal(T.nativePosition(JSON.parse(before),100000),null);
const held=T.emotionPreview([[null,null],[.1,.2]],[0,187654],890123,[],null,100000,true);
assert.equal(T.nativePosition(held,0).next,187654);
assert.equal(T.nativePosition(held,890123).gap,false);
assert.throws(()=>position(-1));
assert.throws(()=>position(2300001));
assert.equal(JSON.stringify(preview),before);
console.log("PASS precise playhead, immutable preview, independent gaps, tails and edit transitions");
