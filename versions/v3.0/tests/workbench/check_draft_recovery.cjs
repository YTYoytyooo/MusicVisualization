"use strict";
// Exercise the actual recovery/persistence/acceptance functions with isolated
// storage, DOM and service boundaries. Never touch real browser storage or files.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const source=fs.readFileSync(process.argv[2]||path.resolve(__dirname,"../../workbench-web/app.js"),"utf8");
const S=require("../../workbench-web/workbench-state.js"),plain=x=>JSON.parse(JSON.stringify(x)),checks=[];
function fn(name){
  const start=new RegExp("^  (?:async )?function "+name+"\\(","m").exec(source);assert.ok(start,name);
  const rest=source.slice(start.index+start[0].length),end=/^  (?:async )?function /m.exec(rest);
  return source.slice(start.index,start.index+start[0].length+(end?end.index:rest.length));
}
function declaration(name){const m=new RegExp("^  const "+name+" = [\\s\\S]*?;","m").exec(source);assert.ok(m,name);return m[0];}
const saved=[{id:"point",layer:"emotion",field:"valence",operation:"point_target",time_us:5e6,value:.4,
  transition_in_us:1e6,transition_out_us:1e6,interpolation:"smootherstep",enabled:true}];
const smoothing={enabled:false,window_seconds:.5},motion={engine:"flow-v1",sensitivity:1,min_hold_seconds:6,transition_seconds:2,
  overrides:[{id:"manual-orbit",enabled:true,mode:"orbit",start_us:1e6,end_us:3e6,params:{speed:.2,rotation:-1}}]};
function harness(values=new Map(),pageId="a",locks=null){
  const elements={},notices=[],requests=[],events={};
  const node=(tag,text)=>({tag,textContent:text,hidden:false,children:[],append(...children){this.children.push(...children);},
    replaceChildren(...children){this.children=children;},setAttribute(){}});
  const get=id=>(elements[id]??=node("div",""));
  const state={pageId,draftSession:1,data:{project:{id:"p",analysis_id:"a",current_revision:"r"},revision:{id:"r"}},sourceSystem:"b01",
    edits:plain(saved),saved:JSON.stringify(saved),smoothing:plain(smoothing),savedSmoothing:plain(smoothing),
    motion:plain(motion),savedMotion:plain(motion),busy:false,loading:false,loadSerial:1,
    undoStack:[],redoStack:[],editingId:null,localFrame:null,tx:null,confirmQueue:[],finalizing:null,motionTx:null,motionFinal:null,motionFrame:null,
    preview:{edits:plain(saved)},confirmedPreview:{edits:plain(saved)}};
  const storage={get length(){return values.size;},key:i=>[...values.keys()][i],
    getItem:k=>values.get(k)??null,setItem:(k,v)=>values.set(k,v),removeItem:k=>values.delete(k)};
  const c={state,StudioWorkbenchState:S,localStorage:storage,$:get,node,clone:plain,Date,JSON,HISTORY_LIMIT:50,
    crypto:{randomUUID:()=>"recovery-test"},defaultMotion:()=>({engine:"legacy",sensitivity:1,min_hold_seconds:6,transition_seconds:2,overrides:[]}),
    notice:(text,error=false)=>{notices.push({text,error});get("notice").replaceChildren(node("span",text));},
    candidatePlanFor:async()=>null,api:async(route,body)=>{requests.push({route,body:plain(body),motion:plain(state.motion),smoothing:plain(state.smoothing)});return route.endsWith("/revisions")?{id:"r000002"}:{};},
    localEmotion:edits=>({edits:plain(edits)}),emotionSignature:edits=>JSON.stringify(edits),scheduleMotionPlan:()=>{},adoptMotionPlan:()=>{},
    adoptVisualPlan:()=>{},invalidateVisualPlan:()=>{},updateDraft:()=>{},renderEdits:()=>{},renderMotionEdits:()=>{},fillMotionForm:()=>{},drawTimeline:()=>{},
    cancelEditing:()=>{state.editingId=null;},finishPending:async()=>{},loadProject:async()=>{},
    confirmAction:async()=>true,releaseTemporary:()=>{},clearTimeout,fieldLabels:{valence:"效价"},
    window:{navigator:{locks},addEventListener:(name,handler)=>{events[name]=handler;}}};
  vm.createContext(c);
  vm.runInContext(["dirty","projectId","revisionId","urlId","projectRoute","draftKey","pending"].map(declaration).join("\n")+"\n"+
    ["transactionContext","pushHistory","run","ownDraftKey","releaseDraftLock","draftStorageWarning",
      "persistDraft","draftDescription","offerOtherDrafts","offerSavedDraft","applyDraft","startConfirmationWorker",
      "draftSignature","submitRevision","readSavedRevision","retrySaveRead","saveCurrentRevision"].map(fn).join("\n")+
    "\nthis.getDraftKey=()=>draftKey(projectId(),revisionId());",c);
  const unload=source.match(/  window\.addEventListener\("beforeunload", event => \{[\s\S]*?\n  \}\);/);assert.ok(unload);vm.runInContext(unload[0],c);
  const payload=()=>({project_id:"p",base_revision:"r",source_system:"b01",analysis_id:"a",edits:[{...plain(saved[0]),value:.47}],
    smoothing:{enabled:true,window_seconds:1},motion:{...plain(motion),sensitivity:1.25}});
  const key=c.getDraftKey();
  const offer=(draft=payload())=>{values.set(key,typeof draft==="string"?draft:JSON.stringify(draft));c.offerSavedDraft();};
  const button=text=>get("draft-recovery").children.find(x=>x.tag==="button"&&x.textContent===text);
  return {c,state,values,key,storage,notices,requests,events,payload,offer,button,get};
}
async function test(name,run){try{await run();checks.push({name,passed:true});}catch(error){checks.push({name,passed:false,error:error.stack});}}
function editorLocks(){
  const owners=new Set();
  return {async request(key,options,fn){
    if(typeof options==="function")fn=options;
    if(owners.has(key)){assert.equal(options.ifAvailable,true);return fn(null);}
    owners.add(key);
    try{return await fn({name:key});}finally{owners.delete(key);}
  }};
}
function edit(h,value){
  h.state.edits=[{...saved[0],value}];
  assert.equal(h.c.persistDraft(),true);
  return h.c.ownDraftKey();
}
function acceptedState(h){
  return plain(Object.fromEntries(["edits","saved","smoothing","savedSmoothing","motion","savedMotion","undoStack","redoStack",
    "preview","confirmedPreview","editingId","sourceSystem","data"].map(key=>[key,h.state[key]])));
}
(async()=>{
  await test("accepted draft restores edits, smoothing and independent motion after server validation",async()=>{
    const h=harness(),draft=h.payload();h.offer(draft);await h.button("恢复草稿").onclick();
    assert.deepEqual(plain(h.state.edits),draft.edits);assert.deepEqual(plain(h.state.smoothing),draft.smoothing);assert.deepEqual(plain(h.state.motion),draft.motion);
    assert.equal(h.requests.length,1);assert.equal(h.requests[0].body.base_revision,"r");
    assert.deepEqual(h.requests[0].motion,draft.motion);assert.deepEqual(h.requests[0].smoothing,draft.smoothing);
    assert.equal(h.state.sourceSystem,"b01");assert.equal(h.state.data.revision.id,"r");assert.equal(h.state.undoStack.length,1);
    assert.deepEqual(plain(h.state.undoStack[0]),{edits:saved,smoothing,motion});
    assert.deepEqual(JSON.parse(h.values.get(h.key)).motion,draft.motion);assert.match(h.notices.at(-1).text,/已恢复并校验/);
  });
  for(const [field,value] of [["project_id","other"],["base_revision","other"],["source_system","v2"],["analysis_id","other"],["edits",null]]){
    await test("reject mismatched or invalid "+field+" without altering storage or saved state",async()=>{
      const h=harness(),draft={...h.payload(),[field]:value};h.offer(draft);
      assert.equal(h.button("恢复草稿"),undefined);assert.ok(h.button("丢弃损坏草稿"));
      assert.equal(h.values.get(h.key),JSON.stringify(draft));assert.deepEqual(plain(h.state.edits),saved);assert.equal(h.requests.length,0);
    });
  }
  await test("malformed JSON is retained until explicit discard",async()=>{
    const h=harness();h.offer("{broken");assert.equal(h.button("恢复草稿"),undefined);
    assert.equal(h.values.get(h.key),"{broken");await h.button("丢弃损坏草稿").onclick();assert.equal(h.values.has(h.key),false);
    assert.deepEqual(plain(h.state.edits),saved);assert.equal(h.requests.length,0);
  });
  await test("identical draft is removed without a false recovery prompt",()=>{
    const h=harness();h.offer({...h.payload(),edits:saved,smoothing,motion});
    assert.equal(h.values.has(h.key),false);assert.equal(h.button("恢复草稿"),undefined);assert.equal(h.requests.length,0);
  });
  await test("server rejection keeps draft, saved values and history intact",async()=>{
    const h=harness();h.offer();const before=h.values.get(h.key);h.c.api=async()=>{throw Error("server validation rejected");};
    await h.button("恢复草稿").onclick();assert.equal(h.values.get(h.key),before);
    assert.deepEqual(plain(h.state.edits),saved);assert.deepEqual(plain(h.state.smoothing),smoothing);assert.deepEqual(plain(h.state.motion),motion);
    assert.equal(h.state.undoStack.length,0);assert.equal(h.state.busy,false);assert.equal(h.notices.at(-1).error,true);
    assert.equal(h.notices.some(x=>x.text.includes("已恢复并校验")),false);
  });
  await test("local preview failure after server acceptance leaves the entire accepted draft and history intact",async()=>{
    const h=harness();h.offer();const before=acceptedState(h),stored=h.values.get(h.key),localEmotion=h.c.localEmotion;
    h.c.localEmotion=()=>{throw Error("local preview computation failed");};
    await h.button("恢复草稿").onclick();
    assert.equal(h.requests.length,1,"the failure must be after server acceptance");
    assert.deepEqual(acceptedState(h),before);assert.equal(h.values.get(h.key),stored);
    assert.equal(h.state.busy,false);assert.equal(h.notices.at(-1).error,true);
    assert.equal(h.notices.some(x=>x.text.includes("已恢复并校验")),false);
    // The failed attempt must not poison a subsequent recovery.
    h.c.localEmotion=localEmotion;h.c.offerSavedDraft();await h.button("恢复草稿").onclick();
    assert.deepEqual(plain(h.state.edits),h.payload().edits);assert.equal(h.state.undoStack.length,1);
  });
  for(const action of ["恢复草稿","丢弃本地草稿"]){
    await test("old "+action+" action cannot overwrite or remove a newer stored draft",async()=>{
      const h=harness();h.offer();const button=h.button(action),before=acceptedState(h);
      const newer=h.payload();newer.edits[0].value=.8;const stored=JSON.stringify(newer);h.values.set(h.key,stored);
      await button.onclick();
      assert.equal(h.values.get(h.key),stored);assert.deepEqual(acceptedState(h),before);assert.equal(h.requests.length,0);
      // The refreshed prompt can explicitly recover the newer version.
      assert.ok(h.button("恢复草稿"));await h.button("恢复草稿").onclick();
      assert.deepEqual(plain(h.state.edits),newer.edits);assert.equal(h.state.undoStack.length,1);
    });
  }
  await test("a newer stored draft arriving during server validation is never overwritten by recovery",async()=>{
    const h=harness();h.offer();const before=acceptedState(h);let respond,entered;
    const waiting=new Promise(resolve=>{respond=resolve;});
    const started=new Promise(resolve=>{entered=resolve;});
    h.c.api=async()=>{entered();await waiting;return {};};
    const restoring=h.button("恢复草稿").onclick();await started;
    const newer=h.payload();newer.edits[0].value=.8;const stored=JSON.stringify(newer);h.values.set(h.key,stored);
    respond();await restoring;
    assert.equal(h.values.get(h.key),stored);assert.deepEqual(acceptedState(h),before);
    assert.equal(h.state.busy,false);assert.equal(h.notices.at(-1).error,true);
    assert.equal(h.notices.some(x=>x.text.includes("已恢复并校验")),false);
  });
  await test("old recovery and discard actions cannot touch a newly loaded project",async()=>{
    const h=harness();h.offer();const restore=h.button("恢复草稿"),discard=h.button("丢弃本地草稿"),before=h.values.get(h.key);
    h.state.loadSerial++;h.state.data.project.id="q";await restore.onclick();discard.onclick();
    assert.equal(h.requests.length,0);assert.equal(h.values.get(h.key),before);assert.deepEqual(plain(h.state.edits),saved);
  });
  await test("busy, loading and pending adjustments block recovery and discard actions",async()=>{
    for(const flag of ["busy","loading","tx"]){
      const h=harness();h.offer();const restore=h.button("恢复草稿"),discard=h.button("丢弃本地草稿"),before=h.values.get(h.key);
      h.state[flag]=flag==="tx"?{changed:true}:true;await restore.onclick();discard.onclick();
      assert.equal(h.requests.length,0);assert.equal(h.values.get(h.key),before);
    }
  });
  await test("persistence keeps accepted values, excluding unconfirmed temporary edits",()=>{
    const h=harness();h.state.edits=h.payload().edits;h.state.tx={changed:true,edits:[{...saved[0],value:.9}]};
    const own=h.c.ownDraftKey();
    assert.equal(h.c.persistDraft(),true);const draft=JSON.parse(h.values.get(own));assert.deepEqual(draft.edits,h.payload().edits);
    assert.deepEqual(draft.motion,motion);assert.equal(draft.source_system,"b01");assert.equal(draft.analysis_id,"a");
    h.state.edits=plain(saved);h.state.tx=null;h.c.persistDraft();assert.equal(h.values.has(own),false);
  });
  await test("storage failure prevents keep-and-switch; cancellation never touches pending or storage",async()=>{
    const h=harness();h.state.edits=h.payload().edits;h.storage.setItem=()=>{throw Error("quota exceeded");};
    let finished=0;const actions={finishPending:async()=>{finished++;},persistDraft:h.c.persistDraft};
    await assert.rejects(S.prepareSwitch("keep",actions),/已阻止切换/);assert.equal(finished,1);assert.match(h.notices.at(-1).text,/无法保存本地草稿/);
    assert.equal(await S.prepareSwitch("cancel",actions),false);assert.equal(finished,1);assert.deepEqual(plain(h.state.edits),h.payload().edits);
  });
  await test("storage namespace separates project, revision, driver and fallback analysis checksum",()=>{
    const h=harness(),keys=[h.c.getDraftKey()];h.state.sourceSystem="v2";keys.push(h.c.getDraftKey());
    h.state.data.revision.id="r2";keys.push(h.c.getDraftKey());h.state.data.project.id="q";keys.push(h.c.getDraftKey());
    delete h.state.data.project.analysis_id;h.state.data.project.analysis_sha256="hash1";keys.push(h.c.getDraftKey());
    h.state.data.project.analysis_sha256="hash2";keys.push(h.c.getDraftKey());assert.equal(new Set(keys).size,keys.length);
  });
  await test("beforeunload warns for accepted or pending work, but not clean saved state",()=>{
    const h=harness(),attempt=()=>{const event={prevented:false,preventDefault(){this.prevented=true;}};h.events.beforeunload(event);return event;};
    assert.equal(attempt().prevented,false);h.state.edits=h.payload().edits;assert.equal(attempt().prevented,true);
    h.state.edits=plain(saved);h.state.motionTx={changed:true};const event=attempt();assert.equal(event.prevented,true);assert.equal(event.returnValue,"");
  });
  await test("parallel tabs, reset, save and re-opening a revision never erase another draft",async()=>{
    const values=new Map(),a=harness(values,"a"),b=harness(values,"b");
    const first=edit(a,.34),second=edit(b,-.23),other=values.get(second);
    assert.notEqual(first,second);assert.equal(values.size,2);
    edit(a,.5);assert.equal(values.get(second),other);
    edit(a,.4);assert.equal(values.has(first),false);assert.equal(values.get(second),other);
    edit(a,.34);await a.c.saveCurrentRevision();
    assert.equal(values.has(first),false);assert.equal(values.get(second),other);
    b.state.draftSession++;
    assert.notEqual(edit(b,-.65),second);assert.equal(values.get(second),other);
  });
  await test("saved on disk and failed read retries the exact GET, never resubmits",async()=>{
    const h=harness(),key=edit(h,.23),before=h.values.get(key),reads=[];
    h.c.loadProject=async(...args)=>{reads.push(args);throw Error("offline");};
    await assert.rejects(h.c.saveCurrentRevision(),/r000002/);
    await h.c.saveCurrentRevision();
    assert.equal(h.requests.length,1);assert.equal(h.values.get(key),before);
    await assert.rejects(h.c.retrySaveRead(),/r000002/);
    h.c.loadProject=async(...args)=>{reads.push(args);h.state.saveRecovery=null;};
    await h.c.retrySaveRead();
    assert.equal(h.requests.length,1);assert.equal(h.values.has(key),false);
    assert.deepEqual(reads,Array(3).fill(["p","r000002"]));
  });
  await test("a matching draft value is consumed only after reading; newer copies survive",async()=>{
    const h=harness(),key=edit(h,.25);
    h.c.loadProject=async()=>{assert(h.values.has(key));h.values.set(key,"newer");};
    await h.c.saveCurrentRevision();assert.equal(h.values.get(key),"newer");
  });
  await test("edits after a failed read survive; quota blocks navigation, not the local edit",async()=>{
    const h=harness(),key=edit(h,.55);
    let reads=0;
    h.c.loadProject=async()=>{if(++reads===1)throw Error("offline");};
    await assert.rejects(h.c.saveCurrentRevision(),/读取失败/);
    edit(h,.48);const write=h.storage.setItem;h.storage.setItem=()=>{throw Error("quota exceeded");};
    await assert.rejects(h.c.retrySaveRead(),/无法保留/);
    assert.equal(reads,1);assert.equal(h.state.edits[0].value,.48);
    h.storage.setItem=write;await h.c.retrySaveRead();
    assert.equal(JSON.parse(h.values.get(key)).edits[0].value,.48);
    assert.equal(reads,2);assert.equal(h.requests.length,1);
  });
  await test("stale writes preserve the draft and read the head only after explicit retry",async()=>{
    const h=harness(),key=edit(h,.31),reads=[];
    h.c.api=async()=>{throw Object.assign(Error("stale"),{code:"revision_conflict"});};
    h.c.loadProject=async(...args)=>reads.push(args);
    await assert.rejects(h.c.saveCurrentRevision(),/stale/);
    assert.equal(reads.length,0);
    await h.c.retrySaveRead();
    assert.deepEqual(reads,[["p",undefined]]);assert(h.values.has(key));
  });
  await test("ordinary save refusal has no successful save receipt",async()=>{
    const h=harness(),key=edit(h,.31);
    h.c.api=async()=>{throw Error("offline");};
    await assert.rejects(h.c.saveCurrentRevision(),/offline/);
    assert(!h.state.saveRecovery);assert(h.values.has(key));
  });
  await test("recovery copies a live draft, refuses to discard it, and leaves the original editable",async()=>{
    const values=new Map(),locks=editorLocks(),a=harness(values,"a",locks),b=harness(values,"b",locks);
    const first=edit(a,.34),before=values.get(first);
    b.c.offerSavedDraft();await b.button("丢弃本地草稿").onclick();
    assert.match(b.notices.at(-1).text,/正在编辑/);assert.equal(values.get(first),before);
    await b.button("恢复草稿").onclick();
    assert.equal(b.state.edits[0].value,.34);assert.equal(values.get(first),before);
    edit(b,-.21);assert.equal(values.get(first),before);
    a.c.releaseDraftLock();b.c.releaseDraftLock();
  });
  await test("select one of several drafts including a corrupt legacy value, consume only the chosen closed copy",async()=>{
    const values=new Map(),locks=editorLocks(),h=harness(values,"recover",locks),first=h.key+":tab:A",second=h.key+":tab:B";
    const old=JSON.stringify({...h.payload(),saved_at:"2026-01-01T00:00:00Z"});
    values.set(first,old);values.set(h.key,"{bad");
    values.set(second,JSON.stringify({...h.payload(),edits:[{...saved[0],value:-.23}],saved_at:"2026-01-02T00:00:00Z"}));
    values.set(h.key+"-different:tab:C",old);
    h.c.offerSavedDraft();
    const picker=h.get("draft-recovery").children.find(c=>c.tag==="select");
    assert.equal(picker.value,second);assert.equal(picker.children.length,3);
    assert.match(picker.children[0].textContent,/-0.23/);assert.match(picker.children[2].textContent,/无法读取/);
    h.c.offerSavedDraft(first);await h.button("恢复草稿").onclick();
    assert.equal(h.state.edits[0].value,.47);assert.equal(values.has(first),false);
    assert.equal(values.has(second),true);assert.equal(values.get(h.key),"{bad");
    assert.equal(JSON.parse(values.get(h.c.ownDraftKey())).edits[0].value,.47);
    h.c.releaseDraftLock();
  });
  await test("failed copy write leaves the recoverable source and an independent, persistent warning",async()=>{
    const h=harness(new Map(),"page",editorLocks());h.offer();
    const before=h.values.get(h.key);h.storage.setItem=()=>{throw Error("quota");};
    await h.button("恢复草稿").onclick();
    assert.equal(h.values.get(h.key),before);assert.equal(h.values.has(h.c.ownDraftKey()),false);
    assert.equal(h.state.edits[0].value,.47);
    h.c.notice("an unrelated message");assert.equal(h.get("draft-storage-warning").hidden,false);
    assert.match(h.get("draft-storage-warning").textContent,/正式修订/);
    h.c.releaseDraftLock();
  });
  await test("storage denied is never offered as a corrupt, discardable draft",()=>{
    const h=harness();h.storage.getItem=()=>{throw Error("blocked");};h.c.offerSavedDraft();
    assert.equal(h.get("draft-recovery").hidden,true);assert.equal(h.button("丢弃损坏草稿"),undefined);
    assert.match(h.get("draft-storage-warning").textContent,/无法读取/);
  });
  await test("stale buttons cannot overwrite already accepted local changes",async()=>{
    const h=harness();h.offer();const action=h.button("恢复草稿"),discard=h.button("丢弃本地草稿"),original=h.values.get(h.key);
    const own=edit(h,.22);await action.onclick();await discard.onclick();
    assert.equal(h.state.edits[0].value,.22);assert.equal(h.requests.length,0);assert.equal(h.values.get(h.key),original);
    assert.equal(JSON.parse(h.values.get(own)).edits[0].value,.22);
  });
  await test("discard reconfirms the exact snapshot even if another tab writes during confirmation",async()=>{
    const h=harness();h.offer();const original=h.values.get(h.key);
    h.c.confirmAction=async()=>false;await h.button("丢弃本地草稿").onclick();
    assert.equal(h.values.get(h.key),original);
    h.c.confirmAction=async()=>{h.values.set(h.key,"newer");return true;};
    await h.button("丢弃本地草稿").onclick();assert.equal(h.values.get(h.key),"newer");
  });
  function delayedVisual(){
    const h=harness(),c=h.c,state=h.state;
    const visual={id:"hue",layer:"visual",field:"hue_base",operation:"interval_set",value:188,
      start_us:3e6,end_us:5e6,transition_in_us:1e6,transition_out_us:1e6,enabled:true};
    const preview={key:"verified-plan"};
    let release;
    const plan=new Promise(resolve=>{release=()=>resolve(preview);});
    Object.assign(c,{getEdit:()=>plain(visual),durationUs:()=>10e6,finishMotion:async()=>{},DOMException,
      candidatePlanFor:()=>plan,StudioTimeline:{validateEdits:plain,visualPreview:()=>({effective:[188]})},
      setTimeout:()=>1,validateTemporary:()=>{throw Error("unexpected temporary retry");}});
    for(const id of ["edit-value","edit-start","edit-end","edit-in","edit-out"])h.get(id).value="1";
    state.confirmEpoch=1;state.requestSeq=0;state.localFrame=null;
    state.tx={base:plain(saved),loadSerial:1,project:"p",revision:"r",editId:"hue",smoothing};
    vm.runInContext(["evaluateInput","flushInput","queueCurrentTransaction","checkedVisualPreview","finishPending"].map(fn).join("\n"),c);
    c.evaluateInput();
    return {...h,release};
  }
  await test("Enter freezes a valid input even before its visual plan is available",async()=>{
    const h=delayedVisual();
    assert.equal(h.state.tx.remoteStatus,"planning");assert.equal(h.state.tx.valid,true);
    const confirming=h.c.finishPending();await Promise.resolve();
    assert.equal(h.state.undoStack.length,0);assert.equal(h.requests.length,0);
    h.release();await confirming;
    assert.equal(h.state.undoStack.length,1);assert.equal(h.state.edits.at(-1).value,188);
    assert.equal(h.requests.length,1);
  });
  for(const field of ["loadSerial","confirmEpoch"])await test("late visual plan cannot confirm after "+field+" changes",async()=>{
    const h=delayedVisual();const before=acceptedState(h);
    const confirming=h.c.finishPending();
    await new Promise(r=>setImmediate(r));assert.ok(h.state.finalizing);
    h.state[field]++;h.release();
    await assert.rejects(confirming,{name:"AbortError"});
    assert.deepEqual(acceptedState(h),before);assert.equal(h.requests.length,0);assert.equal(h.values.size,0);
  });
  await test("a local visual rejection precedes every mutation of history or accepted state",async()=>{
    const h=delayedVisual();const before=acceptedState(h);
    // A rejected temporary curve must revert to the last accepted preview.
    before.preview=before.confirmedPreview;
    h.c.StudioTimeline.visualPreview=()=>{throw Error("visual bound exceeded");};
    h.release();
    await assert.rejects(h.c.finishPending(),/visual bound exceeded/);
    assert.deepEqual(acceptedState(h),before);assert.equal(h.values.size,0);
  });
  await test("a failed local input preview never commits edits, history, storage or a successor",async()=>{
    const h=harness(),tx={edits:h.payload().edits,loadSerial:1,project:"p",revision:"r",smoothing};
    h.state.confirmQueue=[tx,{...tx}];h.state.redoStack.push({edits:[]});const before=acceptedState(h);
    h.c.localEmotion=()=>{throw Error("preview unavailable");};
    h.c.startConfirmationWorker();await h.state.confirmPromise;
    assert.equal(h.requests.length,1);assert.equal(h.state.confirmQueue.length,0);
    assert.equal(h.values.size,0);assert.deepEqual(acceptedState(h),before);
    assert.equal(h.state.tx.valid,false);assert.match(h.state.tx.error,/preview unavailable/);
  });
  console.log(JSON.stringify({checks,passed:checks.filter(x=>x.passed).length,total:checks.length},null,2));
  if(checks.some(x=>!x.passed))process.exitCode=1;
})();
