"use strict";
const assert=require("node:assert/strict");
const {otherRevisionDrafts}=require("../../workbench-web/workbench-state.js");
const project={id:"p",analysis_id:"a",source_system:"b01"};
const known=[{id:"r0",edits:[]},{id:"r1",source_system:"v2"},{id:"r2",source_system:"b01"}];
const makeKey=(p,r,d)=>["app",p,r,d,"a"].join(":");
const defaultMotion=()=>({engine:"legacy"});
const values=new Map();
let reads=0;
const storage={get length(){return values.size;},key:i=>Array.from(values.keys())[i],
  getItem:k=>{reads++;return values.get(k);}};
function add(base,tab,body={},driver="b01"){
  const key=makeKey("p",base,driver)+(tab?":tab:"+tab:"");
  values.set(key,JSON.stringify({project_id:"p",analysis_id:"a",base_revision:base,
    source_system:driver,edits:[{value:.24}],...body}));
}
const groups=()=>otherRevisionDrafts(storage,known,project,"r2",makeKey,defaultMotion);
add("r9","unknown");
add("r2","active");
add("r1","wrong-key");
values.set("app:p:r0:b01:other","{}");
values.set("app:other:r0:b01:a","{}");
assert.deepEqual(groups(),[]);assert.equal(reads,0);
add("r0","old-data",{analysis_id:"other"});
add("r0","wrong-project",{project_id:"q"});
add("r0","wrong-base",{base_revision:"r7"});
add("r0","wrong-driver",{source_system:"v2"});
add("r0","broken",{edits:null});
values.set("app:p:r0:b01:a:tab:unreadable","{");
add("r0","identical",{edits:[],motion:defaultMotion(),smoothing:{enabled:false,window_seconds:.5}});
assert.deepEqual(groups(),[]);
add("r1","",{saved_at:"2026-12-19T03:14:00Z"},"v2");
add("r0","one",{edits:[],motion:{engine:"flow-v1"}});
add("r0","two",{edits:[],smoothing:{enabled:true,window_seconds:.5},saved_at:"2026-12-19T04:30:00Z"});
const before=[...values.entries()];
assert.deepEqual(groups().map(x=>[x.id,x.driver,x.count]),[["r0","b01",2],["r1","v2",1]]);
assert.deepEqual([...values.entries()],before);
assert.throws(()=>otherRevisionDrafts({get length(){throw Error("blocked");}},known,project,"r2",makeKey,defaultMotion),/blocked/);
console.log(JSON.stringify({passed:true,entries:values.size,matched:3,groups:2}));
