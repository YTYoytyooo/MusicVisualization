"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const T = require("../../workbench-web/timeline-math.js");
const source = fs.readFileSync(path.resolve(__dirname, "../../workbench-web/app.js"), "utf8");
const start = source.indexOf("  function clock(");
assert.ok(start > 0);
const clock = vm.runInNewContext("(" + source.slice(start, source.indexOf("\n  }", start) + 4) + ")");
const width = text => text.length * 7;
const format = (a, b, w) => T.timeTicks(a, b, 52, w - 15, clock, width);
assert.deepEqual(format(8.2, 8.3, 768).map(t => t.text),
  ["00:08.200", "00:08.225", "00:08.250", "00:08.275", "00:08.300"]);
assert.equal(format(0, 120, 768).at(-1).text, "02:00");
assert.equal(format(0, 6012, 768).at(-1).text, "100:12");
let cases = 0;
for (const origin of [0, 8.2, 59.945, 101.123, 5999.987, 60000.5]) {
  for (const span of [.001, .1, .235, 1, 10, 45.75, 318, 6000]) {
    for (const w of [280, 320, 361, 705, 1480]) {
      const ticks = format(origin, origin + span, w);
      assert.ok(ticks.length >= 2 && ticks.length <= 5);
      assert.equal(new Set(ticks.map(t => t.text)).size, ticks.length);
      assert.equal(ticks[0].x, 52);
      assert.equal(ticks.at(-1).x, w - 15);
      let previous = -Infinity;
      for (const {x, text, labelX} of ticks) {
        const [minutes, seconds] = text.split(":").map(Number);
        const expected = origin + span * (x - 52) / (w - 67);
        assert.ok(Math.abs(60 * minutes + seconds - expected) <= .000500001);
        assert.ok(labelX >= 0 && labelX - previous >= 10);
        previous = labelX + width(text);
        assert.ok(previous < w);
      }
      cases++;
    }
  }
}
console.log("PASS:", cases, "clock range and tick layout checks");
