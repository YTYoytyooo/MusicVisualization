"use strict";
const assert = require("node:assert/strict");
const {outputFrames} = require("../../workbench-web/workbench-state.js");

let checked=0;
function check(start,end,duration,fps,first,stop) {
  const range=outputFrames(start,end,duration,fps);
  assert.deepEqual(range,{first,stop,count:stop-first,start:first/fps,end:stop/fps});
  checked++;
}
check(8.2,8.3,318,30,246,249);
check(280.13,286.74,318,30,8403,8603);
check(0,318,318,30,0,9540);
check(317.999,318.000001,318.000001,30,9539,9541);
check(0,.000001,.000001,24,0,1);
check(8.199999999999998,8.300000000000002,318,30,245,250);
for(const fps of [1,23,24,25,29,30,50,59,60]) {
  for(let n=1;n<318*fps;n+=7) {
    check(n/fps,(n+1)/fps,318,fps,n,n+1);
    check(n/fps-.000001,n/fps+.000001,318,fps,n-1,n+1);
  }
}
for(const args of [
  [-1,2,318,30],[0,319,318,30],[0,0,318,30],[2,1,318,30],[0,1,0,30],
  [null,5,318,30],["",5,318,30],[0,"",318,30],[0,Infinity,318,30],[0,5,NaN,30],
  [0,5,318,0],[0,5,318,61],[0,5,318,29.97],
]) {
  assert.equal(outputFrames(...args),null);
  checked++;
}
console.log(JSON.stringify({passed:true,checked}));
