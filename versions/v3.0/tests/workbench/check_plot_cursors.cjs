"use strict";
// Read-only plots have a wider unit label, and mobile CSS may shrink the
// canvas below its logical width. Check both pointer and overlay transforms.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const vm = require("node:vm");
const code = fs.readFileSync(path.join(__dirname,"../../workbench-web/app.js"),"utf8");
function extract(name) {
  const start=code.indexOf("  function "+name+"(");
  assert.ok(start>=0,name);
  return code.slice(start,code.indexOf("\n  }",start)+4);
}
const state={data:{project:{duration:318}},time:153,markers:new Map()};
const range={start:147,end:158,span:11};
const context=vm.createContext({state,viewRange:()=>range,
  viewX:(time,left,right)=>left+(time-range.start)/range.span*(right-left),
  seek:t=>{state.time=t;}});
for (const name of ["plotPoint","trackCursor","moveMarker","seekFromCanvas"])
  vm.runInContext(extract(name),context);
let checked=0;
for (const id of ["timeline","visual-timeline","motion-timeline","waveform","acoustic-timeline","legacy-reference"]){
  const reference=["acoustic-timeline","legacy-reference"].includes(id),left=reference?58:52;
  for(const clientWidth of [212,280,341,735]){
    const width=Math.max(280,clientWidth), marker={style:{},hidden:true};
    const canvas={id,clientWidth,clientLeft:0,clientTop:0,nextElementSibling:marker,
      getBoundingClientRect:()=>({width:clientWidth,left:15,top:60})};
    const click=x=>context.seekFromCanvas({currentTarget:canvas,clientX:15+x*clientWidth/width,clientY:120});
    state.time=153;
    context.trackCursor(canvas,width,true,reference?58:undefined);
    const track=state.markers.get(id);
    for(const fraction of [-.04,0,.12,.5,.97,1,1.02]){
      click(left+fraction*(width-15-left));
      const t=Math.max(0,Math.min(1,fraction));
      assert.ok(Math.abs(state.time-(range.start+t*range.span))<1e-9);
      context.moveMarker(track);
      assert.equal(marker.hidden,false);
      const px=Number(marker.style.transform.slice(11,-3));
      assert.ok(Math.abs(px-(left+(width-15-left)*t)*clientWidth/width)<1e-8);
      checked++;
    }
    state.time=100;
    context.moveMarker(track);
    assert.ok(marker.hidden);
    context.trackCursor(canvas,width,false);
    assert.ok(!state.markers.has(id));
    if(reference){click(160);assert.equal(state.time,100);}
  }
}
console.log("PASS",checked,"bounded viewport clicks and cursor offsets");
