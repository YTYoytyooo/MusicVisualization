/* DOM-independent state boundaries used by the actual workbench and Node checks. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  if(root)root.StudioWorkbenchState=api;
})(typeof globalThis==='object'?globalThis:this,function(){
  'use strict';
  function writeDraft(storage,key,payload){
    try{
      if(payload===null)storage.removeItem(key);
      else storage.setItem(key,JSON.stringify(payload));
      return {ok:true};
    }catch(error){return {ok:false,error:error?.message||String(error)};}
  }
  // Each editing session owns a different key, including two views of the
  // same revision. Keep the old, unsuffixed key readable during migration.
  function draftCopies(storage,base){
    const keys=new Set([base]);
    for(let i=0;i<storage.length;i++){
      const key=storage.key(i);
      if(key?.startsWith(base+":tab:"))keys.add(key);
    }
    const copies=[];
    for(const key of keys){
      const value=storage.getItem(key);
      if(value===null)continue;
      let draft;
      try{draft=JSON.parse(value);}catch{draft=null;}
      const time=typeof draft?.saved_at==="string"?Date.parse(draft.saved_at):NaN;
      copies.push({key,value,draft,time:Number.isFinite(time)?time:0});
    }
    return copies.sort((a,b)=>b.time-a.time||a.key.localeCompare(b.key));
  }
  // Hold a lock only for the life of an open editor. A recovery in another
  // tab may copy that editor's work, but must not consume its safety copy.
  function holdDraft(locks,key){
    if(!locks)return null;
    let release;
    const held=new Promise(resolve=>{release=resolve;});
    locks.request(key,()=>held).catch(()=>{});
    return release;
  }
  async function removeDraftCopy(storage,locks,copy,stillCurrent,explicit=false){
    const remove=()=>{
      if(!stillCurrent()||storage.getItem(copy.key)!==copy.value)return "changed";
      storage.removeItem(copy.key);
      return "removed";
    };
    if(!locks)return explicit?remove():"retained";
    return locks.request(copy.key,{ifAvailable:true},lock=>lock?remove():"active");
  }
  function preserveSelection(values,previous){
    return values.includes(previous)?previous:(values[0]||'');
  }
  function shouldAutoSelectProject(startSerial,currentSerial,hasProject,loading){
    return startSerial===currentSerial&&!hasProject&&!loading;
  }
  // Observing a terminal job does not imply its output reached the editor.
  // A failed fetch, busy save or project switch leaves the update pending.
  function createJobUpdates(){
    const seen = new Set(), outputs = new Set();
    let projects = false;
    return {
      completed(job, owner, initial = false){
        if (seen.has(job.id)) return;
        seen.add(job.id);
        if (initial) return;
        if (job.kind === "render" || job.kind === "preview") {
          if (owner) outputs.add(owner);
        } else if (["analyze","import_v2","import_analysis","import-v2","import-analysis"].includes(job.kind)) {
          projects = true;
        }
      },
      async flush(refreshProjects, current, fetchOutputs, applyOutputs){
        if (projects) {
          await refreshProjects();
          projects = false;
        }
        const target = current();
        if (!target || !outputs.has(target.id)) return;
        const result = await fetchOutputs(target.id);
        const latest = current();
        if (!latest || latest.id !== target.id || latest.serial !== target.serial) return;
        if (result.project_id !== target.id || !Array.isArray(result.renders))
          throw new Error("返回的输出记录与当前作品不匹配");
        applyOutputs(result.renders);
        outputs.delete(target.id);
      }
    };
  }
  function createProjectRequestQueue(){
    const tails=new Map();
    return {
      run(path,method,send){
        // These routes can read the same exclusively locked motion cache.
        // Keep unrelated projects, asset reads and job polling independent.
        const route=path.match(/^\/api\/projects\/([^/?]+)(?:\/(preview|motion-plan|revisions))?(?:\?[^#]*)?$/);
        if(!route||(route[2]?method!=="POST":method!=="GET"))return send();
        const key=route[1],previous=tails.get(key)||Promise.resolve();
        const result=previous.then(send);
        const settled=result.then(()=>{},()=>{});
        tails.set(key,settled);
        settled.then(()=>{if(tails.get(key)===settled)tails.delete(key);});
        return result;
      }
    };
  }
  function createMediaSeeks(){
    const pending=new WeakMap();
    return {
      set(media,time){
        if(!Number.isFinite(media.duration)||!Number.isFinite(time))return;
        const target=Math.max(0,Math.min(media.duration,time));
        // A no-op does not create an acknowledgement that could hide a later user seek.
        // Leave an existing acknowledgement intact until its queued seeked event arrives.
        if(media.currentTime===target&&!media.seeking)return;
        pending.set(media,{src:media.src,time:target});
        if(media.currentTime!==target)media.currentTime=target;
      },
      consume(media){
        const expected=pending.get(media);pending.delete(media);
        // Native controls may supersede a queued programmatic seek. Only consume its
        // matching result, allowing millisecond media-clock rounding, never all seeks.
        return Boolean(expected&&expected.src===media.src&&Math.abs(expected.time-media.currentTime)<=.001);
      },
      clear(media){pending.delete(media);}
    };
  }
  function outputDownloads(systems,sourceSystem,render){
    const source=(systems||[]).find(item=>item.id===sourceSystem);
    return [["下载原始预测（"+sourceSystem+"）",source?.raw_csv_url],["下载当前视频",render?.video_url],
      ["下载逐帧数值",render?.csv_url],["下载生效情绪",render?.effective_csv_url],
      ["下载视觉计划",render?.visual_csv_url],["下载输出记录",render?.manifest_url||render?.render_json_url]];
  }
  async function prepareSwitch(choice,actions){
    if(choice==='cancel')return false;
    if(!['save','keep'].includes(choice))throw new Error('未知的草稿切换选项');
    await actions.finishPending();
    if(choice==='save')await actions.saveRevision();
    else if(actions.persistDraft()!==true)
      throw new Error('无法保存本地草稿，已阻止切换。请保存为正式修订，或修复浏览器存储后重试。');
    return true;
  }
  return {writeDraft,draftCopies,holdDraft,removeDraftCopy,preserveSelection,shouldAutoSelectProject,createJobUpdates,createProjectRequestQueue,createMediaSeeks,outputDownloads,prepareSwitch};
});
