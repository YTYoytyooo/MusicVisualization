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
  // Discover other revisions in one pass over this origin's keys. The index
  // can navigate to an existing revision, never restore or remove a value.
  function otherRevisionDrafts(storage,known,project,active,makeKey,defaultMotion){
    const noSmoothing={enabled:false,window_seconds:.5};
    const revisions=new Map();
    for(const row of known){
      if(row.id===active)continue;
      const driver=row.source_system||project.source_system||"B01";
      revisions.set(makeKey(project.id,row.id,driver),{row,driver});
    }
    const groups=new Map();
    if(!revisions.size)return [];
    for(let i=0;i<storage.length;i++){
      const key=storage.key(i);
      if(!key)continue;
      const entry=revisions.get(key.split(":tab:",1)[0]);
      if(!entry)continue;
      const {row,driver}=entry;
      const value=storage.getItem(key);
      let draft;
      try{draft=JSON.parse(value);}catch{continue;}
      if(!draft||draft.project_id!==project.id||draft.base_revision!==row.id||
         draft.source_system!==driver||draft.analysis_id!==(project.analysis_id||null)||
         !Array.isArray(draft.edits))continue;
      if(JSON.stringify(draft.edits)===JSON.stringify(row.edits||[])&&
         JSON.stringify(draft.smoothing||noSmoothing)===JSON.stringify(row.smoothing||noSmoothing)&&
         JSON.stringify(draft.motion||defaultMotion())===JSON.stringify(row.motion||defaultMotion()))continue;
      const group=groups.get(row.id)||{id:row.id,count:0,driver,time:0};
      group.count++;
      group.time=Math.max(group.time,typeof draft.saved_at==="string"&&Date.parse(draft.saved_at)||0);
      groups.set(row.id,group);
    }
    return [...groups.values()].sort((a,b)=>b.time-a.time||b.id.localeCompare(a.id));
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
    const seen = new Set(), outputs = new Map();
    // A later refresh request may arrive while a previous read is still in flight.
    function requestOutputs(owner){ if (owner) outputs.set(owner, Symbol()); }
    let projects = false;
    return {
      requestOutputs,
      completed(job, owner, initial = false){
        if (seen.has(job.id)) return;
        seen.add(job.id);
        if (initial) return;
        if (job.kind === "render" || job.kind === "preview") {
          requestOutputs(owner);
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
        const request = outputs.get(target.id);
        const result = await fetchOutputs(target.id);
        const latest = current();
        if (!latest || latest.id !== target.id || latest.serial !== target.serial ||
            outputs.get(target.id) !== request) return;
        if (result.project_id !== target.id || !Array.isArray(result.renders))
          throw new Error("返回的输出记录与当前作品不匹配");
        applyOutputs(result.renders);
        if (outputs.get(target.id) === request) outputs.delete(target.id);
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
  function sameRecording(previous,next){
    return Boolean(previous?.id&&previous.id===next?.id&&
      typeof previous.audio_sha256==="string"&&/^[a-f0-9]{64}$/i.test(previous.audio_sha256)&&
      previous.audio_sha256===next.audio_sha256&&
      Number.isSafeInteger(previous.duration_us)&&previous.duration_us>0&&
      previous.duration_us===next.duration_us&&Number.isFinite(next.duration)&&previous.duration===next.duration&&
      Math.round(next.duration*1e6)===next.duration_us);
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
  // Chromium can stall on a cold FLAC seek or lose the packet timestamp
  // on a repeat seek to the last sample. Never retry arbitrary media errors.
  function watchAudioSeek(media,context,onError,timer=setTimeout,cancel=clearTimeout){
    let pending=null,retried=false,attempt=null;
    const idle=1,metadata=1;
    function clear(){
      if(pending!==null)cancel(pending);
      pending=null;
    }
    function reload(owner,src,time){
      clear();
      retried=true;
      const resume=!media.paused,rate=media.playbackRate;
      media.load();
      media.currentTime=time;
      media.playbackRate=rate;
      if(resume)media.play().catch(error=>{
        if(error.name!=="AbortError"&&context()===owner&&media.src===src)onError(error);
      });
    }
    function schedule(){
      clear();
      if(!media.seeking||retried)return;
      const owner=context(),src=media.src,time=media.currentTime;
      if(owner==null)return;
      attempt={owner,src,time};
      pending=timer(()=>{
        pending=null;
        if(owner!==context()||src!==media.src||!media.seeking||media.currentTime!==time||
           media.error||media.networkState!==idle||media.readyState>metadata)return;
        media.preload="auto";
        reload(owner,src,time);
      },650);
    }
    function reset(){clear();retried=false;attempt=null;}
    for(const event of ["seeking","waiting","suspend"])media.addEventListener(event,schedule);
    media.addEventListener("error",()=>{
      if(!attempt||retried||!media.seeking||media.error?.code!==4||
         !media.error.message?.includes("FFmpegDemuxer: PTS is not defined"))return;
      const {owner,src,time}=attempt, remaining=media.duration-time;
      if(owner!==context()||!src||src!==media.src||time!==media.currentTime||
         !(remaining>=0&&remaining<=.01))return;
      reload(owner,src,time);
    });
    media.addEventListener("seeked",()=>{if(!media.seeking&&!media.error)reset();});
    return {reset,reloading:()=>retried};
  }
  // Match studio.pipeline.frame_span. Multiplication alone can add a frame
  // on either side (8.2 and 8.3 seconds at 30 fps, for example).
  function outputFrames(start,end,duration,fps){
    if(![start,end,duration].every(Number.isFinite) || start<0 || end<=start || end>duration ||
       !Number.isInteger(fps) || fps<1 || fps>60) return null;
    let first=Math.round(start*fps),stop=Math.round(end*fps);
    if(first/fps>start)first--;
    if(stop/fps<end)stop++;
    stop=Math.min(stop,Math.ceil(Math.round(duration*1e6)*fps/1e6));
    if(first>=stop)return null;
    return {first,stop,count:stop-first,start:first/fps,end:stop/fps};
  }
  function outputSource(project,systems,sourceSystem,render){
    if(!render)return {};
    const driver=render.source_system;
    const source=(systems||[]).find(item=>item.id===driver);
    const sameHash=(a,b)=>typeof a==="string"&&/^[0-9a-f]{64}$/i.test(a)&&a===b;
    if(!source?.raw_csv_url||!source.alignment||source.alignment!==render.source_alignment||
        !sameHash(project?.audio_sha256,render.audio_sha256)||
        !sameHash(source.raw_sha256,render.raw_sha256)||!sameHash(source.model_sha256,render.model_sha256))
      return {warning:"无法核对视频的原始预测来源。请检查输出记录，勿用当前预测替代。"};
    if(driver===sourceSystem)return {same:true};
    return {driver,url:source.raw_csv_url+"&render_id="+encodeURIComponent(render.id)};
  }
  function outputDownloads(systems,sourceSystem,render){
    const source=(systems||[]).find(item=>item.id===sourceSystem);
    return [["下载原始预测（"+sourceSystem+"）",source?.raw_csv_url],["下载当前视频",render?.video_url],
      ["下载逐帧数值",render?.csv_url],["下载生效情绪",render?.effective_csv_url],
      ["下载制作平滑基线",render?.baseline_csv_url],["下载视觉计划",render?.visual_csv_url],
      ["下载运动计划 CSV",render?.motion_csv_url],["下载运动计划 JSON",render?.motion_json_url],
      ["下载输出记录",render?.manifest_url||render?.render_json_url]];
  }
  function describeOutput(item,duration,clock){
    const settings=item.settings||{},preview=item.kind==="preview";
    const seconds=value=>typeof value==="number"&&Number.isFinite(value)&&value>=0?value:null;
    const start=seconds(item.actual_start),end=seconds(item.actual_end);
    const known=start!==null&&end!==null&&end>start;
    const from=seconds(item.start??settings.start),until=item.end??settings.end,to=seconds(until);
    const requested=from!==null&&(until===null||to>from)
      ? clock(from)+" – "+(to===null?"曲末":clock(to)) : "";
    const range=known?clock(start)+" – "+clock(end):"实际范围未记录";
    const whole=known&&start===0&&seconds(duration)>0&&end>=duration;
    const kind=preview?"局部快照":!known?"修订输出":whole?"整曲":"修订片段";
    const width=item.width??settings.width,height=item.height??settings.height,fps=item.fps??settings.fps;
    const dimensions=width&&height?width+" × "+height:"尺寸未知";
    const modeId=item.mode??settings.mode;
    const mode=modeId==="analysis"?"分析版":modeId==="presentation"?"展示版":"模式未记录";
    const origin=preview?"冻结草稿 · 基于 "+(item.revision||"未记录修订"):"修订 "+(item.revision||"未记录");
    const driver=item.source_system||settings.source_system||"未记录";
    const option=[kind,range,dimensions,item.revision||"—",driver,item.id].join(" · ");
    const format=mode+" · "+dimensions+(fps?" / "+fps+" FPS":"")+(item.approximate===true?" · 非标准参数，近似画面":"");
    const check=item.media_check;
    const decoded=item.status==="succeeded"&&check?.method==="ffmpeg-full-decode"&&
      Number.isInteger(item.frames)&&item.frames>0&&check.frames===item.frames&&check.audio_samples>0&&
      width>0&&height>0&&fps>0&&check.width===width&&check.height===height&&check.fps===fps;
    return {preview,kind,range,option,format,origin,driver,requested:requested===range?"":requested,
      verification:decoded?"生成时已完整解码核验 "+item.frames+" 帧及音轨":""};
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
  return {writeDraft,draftCopies,otherRevisionDrafts,holdDraft,removeDraftCopy,preserveSelection,shouldAutoSelectProject,createJobUpdates,createProjectRequestQueue,sameRecording,createMediaSeeks,watchAudioSeek,outputFrames,outputSource,outputDownloads,describeOutput,prepareSwitch};
});
