"use strict";
// Self-contained visual-clock tests. No cached project or audio is needed.
const assert = require("node:assert/strict");
const T = require("../../workbench-web/timeline-math.js");
const frame = overrides => ({
  hue_base: 180, hue_range: 60, saturation: .8, brightness: .5, particle_count: 200,
  particle_speed: 2, field_turbulence: .3, trail_length: 20, ...overrides
});
const plan = {
  times_us: [0, 5500000, 6000000, 55500000, 56000000],
  states: [frame(), frame({trail_length: 29}), frame({trail_length: 39}),
           frame({particle_count: 312, hue_base:350}), frame({particle_count:362, hue_base:10})]
};
// Seconds arithmetic from the renderer puts these half-integer cases
// just above and below the tie. A ratio of integer ticks rounds differently.
const samples = T.visualAt(plan, [5575000, 55915000, 55750000]);
assert.equal(samples[0][7], 31);
assert.equal(samples[1][4], 353);
assert.equal(samples[2][0], 0);
const duration = 2000;
const narrow = {
  times_us:[0, 683, 891, 1373, duration],
  states:[frame(),frame({particle_count:491,trail_length:55,brightness:.9}),
    frame({particle_count:500,trail_length:60,brightness:.8}),
    frame({particle_count:497,trail_length:58,brightness:.6}),frame()]
};
const times=Array.from({length:duration+1},(_,i)=>i);
const base=T.visualAt(narrow,times);
const before=JSON.stringify(narrow);
const fullChecks=T.visualValidationTimes(narrow,duration,[]);
assert.ok(fullChecks.length>200,"exhaustive audit must retain unedited rounding probes");
let accepted=0,rejected=0;
for(const field of ["particle_count","trail_length","brightness","hue_base"]){
  for(const interpolation of ["linear","smoothstep","smootherstep"]){
    for(const start_us of [540,830,990,1157,1350]){
      for(const value of [0,.025,.08,.9,1.1,2.5,-.2,-1]){
        const edits=T.validateEdits([{id:"offset",layer:"visual",field,operation:"interval_offset",
          start_us,end_us:start_us+27,value,transition_in_us:270,transition_out_us:180,interpolation}],duration);
        let expected;
        try { expected=T.applyEdits(base,times,edits,"visual",T.fields); }
        catch(e){ assert.match(e.message,/越界/); }
        if(!expected){
          rejected++;assert.throws(()=>T.visualPreview(narrow,duration,edits),/越界/);
        }else{
          accepted++;
          const preview=T.visualPreview(narrow,duration,edits);
          const col=T.fields.indexOf(field);
          preview.times_us.forEach((t,i)=>{
            const value=expected[t][col];
            assert.equal(preview.effective[i][col],[4,7].includes(col)?T.roundEven(value):value);
          });
        }
      }
    }
  }
}
assert.ok(accepted>0 && rejected>0);
assert.equal(JSON.stringify(narrow),before);
assert.throws(()=>T.visualPreview({...narrow,states:[frame({brightness:2}),...narrow.states.slice(1)]},duration,[]),/非法/);
assert.throws(()=>T.visualPreview(narrow,duration,[{id:"bad",layer:"visual",field:"particle_count",
  operation:"interval_set",start_us:100,end_us:200,value:100.5}]),/整数/);
console.log(JSON.stringify({accepted,rejected,clockChecks:times.length,fullChecks:fullChecks.length}));
