"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const state = {
    token: "", projects: [], data: null, edits: [], saved: "[]",
    sourceSystem:"", comparisons:new Set(), sources:{analyses:[],v2_projects:[],library:[]},
    drawCache:new WeakMap(),seriesCache:new WeakMap(),extentFor:StudioTimeline.createExtentCache(), overviewDrag:null,
    displayWindow:0,displayReference:null,
    markers:new Map(), playbackFrame:null, time: 0, preview: null, selectedRender: null, busy: false,
    jobUpdates: StudioWorkbenchState.createJobUpdates(), loadSerial: 0, polling: false, editingId: null,
    plotGeometry: [], handles: [], drag: null, loading: false,
    undoStack: [], redoStack: [], tx: null, confirmQueue: [], finalizing: null,
    confirmPromise: null, confirmEpoch: 0, requestSeq: 0, txCounter: 0, localFrame: null,
    debounceTimer: null, confirmedPreview: null, visualPlan: null, visualPreview: null,
    planSignature: null, planJob: null, planRequest: false, planSeq: 0,
    draftSession:0, releaseDraft:null, saveRecovery:null,
    candidatePlans: new Map(), pageId: crypto.randomUUID(), temporaryConsumers: new Set(),consumerSeq:0,
    smoothing: {enabled:false,window_seconds:.5}, savedSmoothing: {enabled:false,window_seconds:.5},
    viewport: {start:0,end:null}, axisLocked:false, axisCache:{}, showAB:false, submittingRender:false,
    compare:null, comparing:false, syncingMedia:false,jobsExpanded:false,
    mediaSeeks:StudioWorkbenchState.createMediaSeeks(),deferredVideoSeek:false,playback:null,
    lastPlayer:"audio",aboveEditor:false,
    motion:{engine:"legacy",sensitivity:1,min_hold_seconds:6,transition_seconds:2,overrides:[]},
    savedMotion:{engine:"legacy",sensitivity:1,min_hold_seconds:6,transition_seconds:2,overrides:[]},
    motionPlan:null,motionSignature:null,motionPreview:null,motionSeq:0,motionTimer:null,
    motionTx:null,motionFinal:null,motionEditingId:null,motionFrame:null,motionError:""
  };
  const fieldLabels = {
    valence: "Valence 效价", arousal: "Arousal 唤醒度",
    hue_base: "基础色相", hue_range: "色相范围", saturation: "饱和度",
    brightness: "画面亮度", particle_count: "粒子数量",
    particle_speed: "粒子速度", field_turbulence: "湍流强度",
    trail_length: "粒子拖尾长度（帧）"
  };
  const operations = { point_target: "单点目标", interval_set: "区间固定", interval_offset: "区间偏移" };
  const fieldRanges = {
    valence: [-1, 1], arousal: [-1, 1], hue_base: [0, 360],
    hue_range: [20, 120], saturation: [.3, 1], brightness: [.1, .9],
    particle_count: [50, 500], particle_speed: [.5, 8],
    field_turbulence: [0, 1], trail_length: [5, 60]
  };
  const terminalStates = ["success", "succeeded", "completed", "complete", "done", "diagnostic_only", "failed", "cancelled", "canceled", "interrupted"];
  const statusLabels = {queued:"排队中",running:"处理中",cancelling:"取消中",succeeded:"已完成",failed:"失败",cancelled:"已取消",interrupted:"已中断",diagnostic_only:"仅诊断输出"};
  const stageLabels = {queued:"等待执行",starting:"启动任务",loading:"读取音频",embedding:"提取 CLAP 特征",inference:"模型推理",saving:"保存分析",planning:"规划视觉参数","audio-motion-features":"提取音频运动特征",rendering:"生成画面",encoding:"合并音视频",verifying:"正在逐帧核验成片和音轨",succeeded:"已完成",analyzed:"分析完成"};
  const jobLabels = {analyze:"音频分析",plan:"视觉规划",preview:"片段预览",render:"视频生成",
    "import-analysis":"复用已有分析","import-v2":"导入 V2 作品",import_analysis:"复用已有分析",import_v2:"导入 V2 作品"};
  const clone = value => JSON.parse(JSON.stringify(value));
  const audioRecovery=StudioWorkbenchState.watchAudioSeek($("audio"),
    ()=>state.data&&!state.loading&&$("video").paused?state.loadSerial:null,
    error=>notice("原曲已重新加载，请重新播放。"+error.message,true));
  const defaultMotion=()=>({engine:"legacy",sensitivity:1,min_hold_seconds:6,transition_seconds:2,overrides:[]});
  const dirty = () => JSON.stringify(state.edits) !== state.saved ||
    JSON.stringify(state.smoothing) !== JSON.stringify(state.savedSmoothing)||
    JSON.stringify(state.motion)!==JSON.stringify(state.savedMotion);
  const projectId = () => state.data.project.id;
  const revisionId = () => state.data.revision.id;
  const urlId = value => encodeURIComponent(value);
  const projectRoute = () => "/api/projects/" + urlId(projectId());
  const videoOffset = () => Number(state.selectedRender?.actual_start ?? state.selectedRender?.start ?? state.selectedRender?.settings?.start ?? 0);
  const draftKey = (id, revision, driver=state.sourceSystem) => "musicvisualization-v3:draft:" + id + ":" + revision + ":" + driver + ":" + (state.data?.project?.analysis_id||state.data?.project?.analysis_sha256||"native");
  const HISTORY_LIMIT = 50;
  const pending = () => Boolean(state.localFrame !== null || state.tx?.changed ||
    state.confirmQueue.length || state.finalizing||state.motionTx?.changed||state.motionFinal||state.motionFrame!==null);
  const durationUs = () => Math.round(state.data.project.duration * 1e6);
  const visibleEdits = () => state.tx?.lastValidEdits || (state.tx?.valid ? state.tx.edits :
    state.confirmQueue.length ? state.confirmQueue[state.confirmQueue.length-1].edits :
    state.finalizing?.edits || state.edits);
  const emotionSignature = edits => JSON.stringify([state.sourceSystem,state.smoothing,edits.filter(e => e.layer === "emotion" && e.enabled !== false)
    .map(e => [e.id,e.field,e.operation,e.value,e.time_us ?? null,e.start_us ?? null,e.end_us ?? null,
      e.transition_in_us || 0,e.transition_out_us || 0,e.interpolation || "linear"])]);
  function pushHistory(stack, edits, smoothing = state.smoothing,motion=state.motion) {
    stack.push({edits:clone(edits),smoothing:clone(smoothing),motion:clone(motion)});
    if (stack.length > HISTORY_LIMIT) stack.splice(0, stack.length - HISTORY_LIMIT);
  }
  function localEmotion(edits) {
    const source = state.data?.timeline?.source_raw;
    const step = state.data?.timeline?.source_times_us || state.data?.timeline?.step_us;
    if (!Array.isArray(source) || !(Array.isArray(step)||Number.isFinite(step)))
      throw new Error("完整原始采样尚未加载，不能用显示用抽样数据代替。请刷新项目。");
    if (!window.StudioTimeline) throw new Error("本地曲线计算模块未加载，请刷新页面。");
    return StudioTimeline.emotionPreview(source, step, durationUs(), edits, state.smoothing,state.data.timeline.step_us||null,
      Boolean(state.data.timeline.source_hold_last_to_end||state.data.timeline.hold_last_to_end));
  }
  function transactionContext(tx) {
    return state.data && !state.loading && tx.loadSerial === state.loadSerial &&
      tx.project === projectId() && tx.revision === revisionId();
  }
  function adjustmentStatus() {
    const el = $("adjustment-state"), tx = state.tx;
    const status = tx?.error ? "error" : state.localFrame !== null || state.finalizing || state.confirmQueue.length ||
      (tx?.changed && tx.remoteStatus !== "valid") ? "pending" : "ready";
    el.dataset.state = status;
    el.textContent = tx?.error || (tx?.remoteStatus === "planning" || state.finalizing?.remoteStatus === "planning"
      ? "已有视觉修改：正在准备候选情绪的真实规划，完成后自动继续校验"
      : state.finalizing || state.confirmQueue.length
      ? "正在按顺序确认调整 · 未确认数据不会保存到草稿"
      : state.localFrame !== null ? "正在计算本地即时预览…"
      : tx?.changed ? (tx.remoteStatus === "valid"
        ? "后台校验通过 · 离开输入框 / Enter 确认这一步"
        : "本地即时预览 · 等待后台校验")
      : "就绪 · 输入即时预览，每个输入会话计为一步");
    $("cancel-adjustment").hidden = !pending();
    const edit = tx?.candidate || visibleEdits().find(e => e.id === state.editingId);
    if (edit) {
      const start = (edit.time_us ?? edit.start_us) - (edit.transition_in_us || 0);
      const end = (edit.time_us ?? edit.end_us) + (edit.transition_out_us || 0);
      $("impact-range").textContent = "影响范围 " + clock(Math.max(0,start)/1e6) + " — " +
        clock(Math.min(durationUs(),end)/1e6) + " · " + (edit.interpolation || "linear");
    } else $("impact-range").textContent = "黄色浅色区域标出本次调整的影响范围。";
  }
  function beginTransaction(field) {
    if (!state.data || state.loading || state.busy) return null;
    if(state.motionTx?.changed||state.motionFinal)throw new Error("请先确认或取消运动调整，再修改数值。");
    if (state.tx) {
      if (state.tx.field === field || !state.tx.valid) return state.tx;
      queueCurrentTransaction();
    }
    const prior = state.confirmQueue[state.confirmQueue.length-1] || state.finalizing;
    const base = clone(prior?.edits || state.edits);
    const editId = state.editingId || prior?.editId || "edit-" + crypto.randomUUID();
    state.tx = {
      id: ++state.txCounter, field, editId, base, edits: base,
      project: projectId(), revision: revisionId(), loadSerial: state.loadSerial,
      valid: true, changed: false, error: "", remoteStatus: "idle",
      lastAcceptedEdits: clone(state.edits), smoothing:clone(state.smoothing)
    };
    return state.tx;
  }
  function evaluateInput() {
    const tx = state.tx;
    if (!tx || !transactionContext(tx)) return;
    state.requestSeq++;
    clearTimeout(state.debounceTimer);
    try {
      for (const id of ["edit-start","edit-value","edit-in","edit-out",
        ...($("edit-operation").value === "point_target" ? [] : ["edit-end"])]) {
        if ($(id).value.trim() === "" || !Number.isFinite(Number($(id).value)))
          throw new Error("请输入完整且有限的数值；当前保留最后有效曲线。");
      }
      const candidate = getEdit();
      tx.candidate = candidate;
      const next = tx.base.some(e => e.id === tx.editId)
        ? tx.base.map(e => e.id === tx.editId ? candidate : e) : [...tx.base, candidate];
      const normalized = StudioTimeline.validateEdits(next, durationUs());
      const edits = Array.isArray(normalized) ? normalized : next;
      const nextSignature=emotionSignature(edits);
      if(tx.planSignature && tx.planSignature!==nextSignature) releaseTemporary(tx);
      tx.planSignature=nextSignature;
      const emotion = localEmotion(edits);
      let visual = null;
      // A pending baseline is not an invalid edit. Freeze the input now so
      // Enter/blur can confirm it using the real plan when it arrives.
      const needsPlan = candidate.layer === "visual" && candidate.enabled !== false;
      if (needsPlan && state.visualPlan && state.planSignature === nextSignature)
        visual = checkedVisualPreview(state.visualPlan, edits);
      tx.edits = edits; tx.valid = true; tx.error = "";
      tx.lastValidEdits = clone(edits);
      tx.changed = JSON.stringify(tx.base) !== JSON.stringify(edits);
      tx.remoteStatus = needsPlan && !visual ? "planning" : "pending";
      state.preview = emotion;
      scheduleMotionPlan(edits,state.motion);
      if (visual) state.visualPreview = visual;
      drawTimeline();
      state.debounceTimer = setTimeout(() => validateTemporary(tx), 200);
    } catch (error) {
      releaseTemporary(tx);
      tx.valid = false; tx.changed = true; tx.error = error.message; tx.remoteStatus = "error";
    }
    updateDraft();
  }
  function scheduleInput(field) {
    if (!state.data || state.loading || state.busy) return;
    try { beginTransaction(field); }
    catch (error) {
      if (state.tx) { state.tx.valid = false; state.tx.error = error.message; state.tx.changed = true; }
      updateDraft(); return;
    }
    if (state.localFrame !== null) cancelAnimationFrame(state.localFrame);
    state.localFrame = requestAnimationFrame(() => {
      state.localFrame = null;
      evaluateInput();
    });
    // A scheduled frame is already pending work. Do not expose the old "ready"
    // state to a blur/save action or an accessibility client before rAF executes.
    updateDraft();
  }
  function flushInput() {
    if (state.localFrame !== null) {
      cancelAnimationFrame(state.localFrame); state.localFrame = null; evaluateInput();
    }
  }
  async function validateTemporary(tx) {
    if (state.tx !== tx || !tx.valid || !tx.changed || !transactionContext(tx)) return;
    const seq = ++state.requestSeq, edits = clone(tx.edits), snapshot = JSON.stringify(edits);
    const current = () => state.tx === tx && seq === state.requestSeq && transactionContext(tx) &&
      snapshot === JSON.stringify(tx.edits);
    tx.remoteStatus = "validating"; updateDraft();
    try {
      const plan = await candidatePlanFor(edits, tx);
      if (!current()) return;
      tx.remoteStatus = "validating"; updateDraft();
      await api("/api/projects/" + urlId(tx.project) + "/preview",
        {base_revision:tx.revision, edits, smoothing:tx.smoothing}, current);
      if (!current()) return;
      if (plan) adoptVisualPlan(plan, edits);
      tx.remoteStatus = "valid"; tx.error = "";
      tx.lastAcceptedEdits = clone(edits);
    } catch (error) {
      if (!current()) return;
      tx.valid = false; tx.error = error.message; tx.remoteStatus = "error";
      // Rejection must not leave the rejected candidate displayed as accepted.
      // Keep the last server-accepted curve for this input session.
      tx.lastValidEdits = clone(tx.lastAcceptedEdits || state.edits);
      state.preview = localEmotion(tx.lastValidEdits);
      scheduleMotionPlan(tx.lastValidEdits,state.motion);
    }
    updateDraft(); drawTimeline();
  }
  function queueCurrentTransaction() {
    flushInput();
    const tx = state.tx;
    if (!tx) return;
    if (!tx.changed) { state.tx = null; updateDraft(); return; }
    if (!tx.valid) throw new Error(tx.error || "请先修正或取消当前调整。");
    state.requestSeq++; clearTimeout(state.debounceTimer);
    state.tx = null;
    state.confirmQueue.push(clone(tx));
    startConfirmationWorker();
    updateDraft();
  }
  function startConfirmationWorker() {
    if (state.confirmPromise || !state.confirmQueue.length) return;
    const serial = state.loadSerial, epoch = state.confirmEpoch;
    state.confirmPromise = (async () => {
      while (state.confirmQueue.length && serial === state.loadSerial && epoch === state.confirmEpoch) {
        const tx = state.confirmQueue.shift();
        state.finalizing = tx; updateDraft();
        try {
          const plan = await candidatePlanFor(tx.edits, tx, "confirmed");
          if (!transactionContext(tx) || epoch !== state.confirmEpoch) return;
          tx.remoteStatus = "validating"; updateDraft();
          await api("/api/projects/" + urlId(tx.project) + "/preview",
            {base_revision:tx.revision, edits:tx.edits, smoothing:tx.smoothing});
          if (!transactionContext(tx) || epoch !== state.confirmEpoch) return;
          // A local computation can fail even after the server accepted the
          // payload. Never push history or replace the baseline on failure.
          const acceptedEdits=clone(tx.edits);
          const acceptedPreview=localEmotion(acceptedEdits);
          const visual = plan && checkedVisualPreview(plan, acceptedEdits);
          const oldEmotion = emotionSignature(state.edits);
          if (JSON.stringify(state.edits) !== JSON.stringify(tx.edits)) {
            pushHistory(state.undoStack, state.edits); state.redoStack = [];
          }
          state.edits = acceptedEdits;
          state.confirmedPreview = acceptedPreview;
          if (!state.editingId) state.editingId = tx.editId;
          persistDraft(); renderEdits();
          if (plan) adoptVisualPlan(plan, state.edits, visual);
          else if (oldEmotion !== emotionSignature(state.edits)) invalidateVisualPlan();
          if (!state.tx?.changed && !state.confirmQueue.length) state.preview = state.confirmedPreview;
          scheduleMotionPlan(state.edits,state.motion);
        } catch (error) {
          if (!transactionContext(tx) || epoch !== state.confirmEpoch) return;
          state.confirmQueue = []; state.requestSeq++;
          if (state.localFrame !== null) cancelAnimationFrame(state.localFrame);
          state.localFrame = null; clearTimeout(state.debounceTimer);
          state.tx = {...tx, base:clone(state.edits), lastValidEdits:clone(state.edits),
            lastAcceptedEdits:clone(state.edits), valid:false, error:
            "调整未确认，后续待确认输入已取消：" + error.message, remoteStatus:"error"};
          state.preview = state.confirmedPreview;
          break;
        } finally {
          releaseTemporary(tx);
          if (serial === state.loadSerial && epoch === state.confirmEpoch) {
            state.finalizing = null; updateDraft(); drawTimeline();
          }
        }
      }
    })().finally(() => {
      if (serial !== state.loadSerial || epoch !== state.confirmEpoch) return;
      state.confirmPromise = null; updateDraft();
      if (state.confirmQueue.length) startConfirmationWorker();
    });
  }
  async function finishPending() {
    const serial=state.loadSerial, epoch=state.confirmEpoch;
    const check=()=>{
      if (serial!==state.loadSerial || epoch!==state.confirmEpoch)
        throw new DOMException("本次调整已取消。", "AbortError");
    };
    await finishMotion();
    check();
    queueCurrentTransaction();
    while (state.confirmPromise) { await state.confirmPromise; check(); }
    if (state.tx?.error) throw new Error(state.tx.error);
    if (state.tx?.changed || state.localFrame !== null)
      throw new DOMException("已开始新的调整，请确认后再继续。", "InvalidStateError");
  }
  function cancelAdjustment(all = false) {
    if(all)cancelMotion();
    const cancelQueued = all || (!state.tx && (state.confirmQueue.length || state.finalizing));
    state.requestSeq++; clearTimeout(state.debounceTimer);
    if (state.localFrame !== null) cancelAnimationFrame(state.localFrame);
    state.localFrame = null;
    if(state.tx)releaseTemporary(state.tx);
    state.tx = null;
    if (cancelQueued) {
      for(const tx of state.confirmQueue)releaseTemporary(tx);
      if(state.finalizing)releaseTemporary(state.finalizing);
      state.confirmEpoch++;
      state.confirmQueue = []; state.finalizing = null; state.confirmPromise = null;
    }
    const base = state.confirmQueue[state.confirmQueue.length-1]?.edits || state.finalizing?.edits || state.edits;
    if (state.data) {
      try { state.preview = localEmotion(base); } catch { state.preview = state.confirmedPreview; }
      const edit = base.find(e => e.id === state.editingId);
      if (edit) fillEditForm(edit);
    }
    updateDraft(); drawTimeline();
    if(state.data&&!state.loading)scheduleMotionPlan(base,state.motion);
  }
  function invalidateVisualPlan() {
    state.planSeq++; state.planRequest = false; state.planJob = null;
    state.visualPlan = null; state.visualPreview = null; state.planSignature = null;
    if (state.visualRequested) requestVisualPlan();
  }
  function checkedVisualPreview(plan, edits) {
    const signature = JSON.stringify([plan.key, state.sourceSystem, edits]);
    if (plan.key && state.visualPreview?.signature === signature) return state.visualPreview;
    const preview = StudioTimeline.visualPreview(plan, durationUs(), edits);
    preview.signature = signature;
    return preview;
  }
  function adoptVisualPlan(plan, edits, preview = checkedVisualPreview(plan, edits)) {
    state.planSeq++; state.planRequest = false; state.planJob = null;
    state.visualPlan = plan; state.planSignature = emotionSignature(edits);
    state.visualPreview = preview;
    $("visual-plan-state").textContent = "真实规划基线与后端校验已就绪 · " + (plan.key || "");
  }
  function planRecordCurrent(record) {
    return state.data && !state.loading && record.loadSerial === state.loadSerial &&
      record.project === projectId() && record.revision === revisionId();
  }
  function consumerId(context,purpose) {
    return state.pageId+":"+context.loadSerial+":"+context.project+":"+(context.id||"operation")+":"+purpose;
  }
  function releaseConsumer(id) {
    if(!id||!state.temporaryConsumers.delete(id))return;
    fetch("/api/plan-release",{method:"POST",keepalive:true,
      headers:{"Content-Type":"application/json","X-Studio-Token":state.token},
      body:JSON.stringify({consumer_id:id,consumer_seq:++state.consumerSeq})}).catch(()=>{});
  }
  function releaseTemporary(context) {
    releaseConsumer(consumerId(context,"temporary"));
  }
  function prunePlanCache() {
    const completed=[...state.candidatePlans.values()].filter(r=>r.finished&&r.plan)
      .sort((a,b)=>(a.lastUsed||0)-(b.lastUsed||0));
    let count=completed.length;
    for(const record of completed){
      if(count<=8)break;
      if(record.users||record.plan===state.visualPlan)continue;
      state.candidatePlans.delete(record.key);count--;
    }
  }
  function rejectCandidatePlan(record, error) {
    if (record.finished) return;
    record.finished = true;
    state.candidatePlans.delete(record.key);
    record.reject(error);
  }
  async function fetchCandidatePlan(record) {
    if (record.inFlight || record.finished) return;
    if (!planRecordCurrent(record)) {
      rejectCandidatePlan(record, new Error("项目已切换，旧候选规划已取消。")); return;
    }
    record.inFlight = true;
    try {
      const result = await api("/api/projects/" + urlId(record.project) + "/visual-plan",
        {base_revision:record.revision, edits:record.edits,smoothing:record.smoothing,
          consumer_id:record.consumerId,consumer_seq:record.consumerSeq,purpose:record.purpose});
      if (!planRecordCurrent(record)) {
        rejectCandidatePlan(record, new Error("项目已切换，旧候选规划已取消。")); return;
      }
      if(result.status==="superseded")throw new Error("旧候选已被新的输入替代。");
      if (result.status === "ready") {
        record.plan = result.plan; record.finished = true; record.jobId = null;
        record.resolve(result.plan);
      } else if (result.status === "queued" && result.job_id) record.jobId = result.job_id;
      else throw new Error("候选视觉规划返回了无法识别的状态。");
    } catch (error) { rejectCandidatePlan(record, error); }
    finally { record.inFlight = false; }
  }
  async function candidatePlanFor(edits, context, purpose="temporary") {
    // Ordinary emotion-only previews never wait for MCTS.
    if (!edits.some(e => e.layer === "visual" && e.enabled !== false)) return null;
    const signature = emotionSignature(edits);
    if (purpose==="temporary" && state.visualPlan && state.planSignature === signature) return state.visualPlan;
    if (!transactionContext(context)) throw new Error("候选调整的项目上下文已过期。");
    context.remoteStatus = "planning";
    $("visual-plan-state").textContent = "已有视觉修改：正在准备候选情绪的真实规划，完成后自动校验。";
    updateDraft();
    const consumer=consumerId(context,purpose);
    if(purpose==="temporary")state.temporaryConsumers.add(consumer);
    const key = context.loadSerial + ":" + context.project + ":" + context.revision + ":" + signature+":"+consumer;
    let record = state.candidatePlans.get(key);
    if (!record) {
      record = {key, project:context.project, revision:context.revision,
        loadSerial:context.loadSerial, signature, edits:clone(edits),
        smoothing:clone(context.smoothing||state.smoothing), consumerId:consumer,consumerSeq:++state.consumerSeq,purpose,
        plan:null, jobId:null, inFlight:false, finished:false,users:0,lastUsed:Date.now()};
      record.promise = new Promise((resolve,reject) => { record.resolve=resolve; record.reject=reject; });
      state.candidatePlans.set(key,record);
      fetchCandidatePlan(record);
    }
    record.users++;record.lastUsed=Date.now();
    try{return await record.promise;}
    finally{record.users--;record.lastUsed=Date.now();prunePlanCache();}
  }
  function discardCandidatePlans() {
    for(const id of [...state.temporaryConsumers])releaseConsumer(id);
    for (const record of state.candidatePlans.values())
      if (!record.finished) rejectCandidatePlan(record,new Error("项目已切换，旧候选规划已取消。"));
    state.candidatePlans.clear();
  }
  async function requestVisualPlan() {
    if (!state.data || state.loading || state.planRequest) return;
    state.visualRequested = true;
    const signature = emotionSignature(state.edits);
    if (state.visualPlan && state.planSignature === signature) { drawVisual(); return; }
    const serial = state.loadSerial, seq = ++state.planSeq, id = projectId(), rev = revisionId();
    state.planRequest = true;
    $("visual-plan-state").textContent = "正在准备真实 MCTS 规划基线…";
    try {
      const result = await api(projectRoute() + "/visual-plan", {base_revision:rev, edits:clone(state.edits),
        smoothing:clone(state.smoothing),consumer_id:state.pageId+":"+serial+":baseline",consumer_seq:++state.consumerSeq,purpose:"confirmed"});
      if (serial !== state.loadSerial || seq !== state.planSeq || id !== projectId() ||
          rev !== revisionId() || signature !== emotionSignature(state.edits)) return;
      if (result.status === "ready") {
        const preview = checkedVisualPreview(result.plan, state.edits);
        state.visualPlan = result.plan; state.planSignature = signature; state.planJob = null;
        state.visualPreview = preview;
        $("visual-plan-state").textContent = "真实规划基线已就绪 · " + (result.plan.key || "");
      } else {
        state.planJob = result.job_id;
        $("visual-plan-state").textContent = "真实规划排队 / 计算中，完成后自动读取。";
      }
    } catch (error) {
      if (serial === state.loadSerial && seq === state.planSeq)
        $("visual-plan-state").textContent = "规划暂不可用：" + error.message;
    } finally {
      if (serial === state.loadSerial && seq === state.planSeq) state.planRequest = false;
      drawVisual();
    }
  }
  function ownDraftKey() {
    // A project can be revisited after "keep local" within the same page.
    // Give the new editing session a fresh slot until recovery is explicit.
    return draftKey(projectId(),revisionId())+":tab:"+state.pageId+"-"+state.draftSession;
  }
  function releaseDraftLock(){
    state.releaseDraft?.();
    state.releaseDraft=null;
  }
  function draftStorageWarning(text=""){
    const warning=$("draft-storage-warning");
    warning.textContent=text;
    warning.hidden=!text;
    if(text)notice(text,true);
  }
  function persistDraft() {
    if (!state.data) return true;
    const key=ownDraftKey(),changed=dirty();
    let result;
    try {
      if(changed&&!state.releaseDraft)
        state.releaseDraft=StudioWorkbenchState.holdDraft(window.navigator?.locks,key);
      result=StudioWorkbenchState.writeDraft(localStorage,key,changed?{
        project_id: projectId(), base_revision: revisionId(), edits: state.edits,
        source_system:state.sourceSystem,analysis_id:state.data.project.analysis_id||null,
        smoothing:state.smoothing,motion:state.motion,saved_at: new Date().toISOString()
      }:null);
    } catch(error) {result={ok:false,error:error.message};}
    if(!result.ok){
      draftStorageWarning("浏览器无法保存本地草稿（存储已满或受限制）。请先保存为正式修订，关闭页面可能丢失修改。");
    } else {
      draftStorageWarning();
      if(!changed)releaseDraftLock();
    }
    if(changed){
      $("draft-recovery").hidden=true;
      $("other-drafts").hidden=true;
    }
    else offerSavedDraft();
    return result.ok;
  }
  function draftDescription(copy,index){
    const date=copy.time?new Date(copy.time).toLocaleString("zh-CN",{hour12:false}):"时间未知";
    const prefix=(index+1)+" · ";
    if(copy.invalid)return prefix+"无法读取 · "+date;
    const {edits,motion,smoothing}=copy.draft,last=edits.at(-1);
    const field=last&&Object.hasOwn(fieldLabels,last.field)?fieldLabels[last.field]:"";
    const time=last?.time_us??last?.start_us;
    const position=Number.isFinite(time)?" @ "+(time/1e6)+" 秒":"";
    const detail=field&&Number.isFinite(last.value)?field+" "+last.value+position+" · ":"";
    return prefix+detail+edits.length+" 项修改"+
      (Array.isArray(motion?.overrides)&&motion.overrides.length?" · "+motion.overrides.length+" 段运动":"")+
      (smoothing?.enabled?" · 平滑":"")+" · "+date;
  }
  function offerOtherDrafts(){
    const el=$("other-drafts");
    const preferred=$("draft-revision")?.value;
    el.hidden=true;
    el.replaceChildren();
    if(state.loading||!state.data||dirty())return;
    const groups=StudioWorkbenchState.otherRevisionDrafts(localStorage,state.data.revisions||[],
      state.data.project,revisionId(),draftKey,defaultMotion);
    if(!groups.length)return;
    const serial=state.loadSerial;
    const picker=node("select");
    picker.id="draft-revision";
    picker.setAttribute("aria-label","选择有草稿的其他修订");
    for(const group of groups){
      const option=node("option",group.id+" · "+group.driver+" · "+group.count+" 份草稿");
      option.value=group.id;
      picker.append(option);
    }
    if(groups.some(g=>g.id===preferred))picker.value=preferred;
    const open=node("button","查看该修订","quiet");
    open.onclick=run(async()=>{
      if(state.loading||state.busy||serial!==state.loadSerial||dirty()||pending()||state.drag||
          !groups.some(g=>g.id===picker.value))return;
      await loadProject(projectId(),picker.value);
      if($("draft-recovery").hidden)notice("已切换修订。此修订当前没有可恢复的本地草稿。");
      else {
        $("draft-choice")?.focus({preventScroll:true});
        $("draft-recovery").scrollIntoView({block:"center"});
      }
    });
    el.append(node("strong","其他修订有本地草稿"),picker,open,
      node("small","先查看对应修订，再选择要恢复的草稿。切换时保留已保存的版本。"));
    el.disabled=state.busy||pending();
    el.hidden=false;
  }
  function offerSavedDraft(preferredKey) {
    const el=$("draft-recovery");
    el.hidden=true;
    el.replaceChildren();
    $("other-drafts").hidden=true;
    if (state.loading || !state.data || dirty()) return;
    const id=projectId(),revision=revisionId(),base=draftKey(id,revision),serial=state.loadSerial;
    const sameProject=()=>!state.loading && state.data && state.loadSerial===serial &&
      draftKey(projectId(),revisionId())===base;
    const currentContext=()=>sameProject() && !state.busy && !pending() && !dirty();
    let copies;
    try{
      offerOtherDrafts();
      copies=StudioWorkbenchState.draftCopies(localStorage,base).filter(copy=>{
        const d=copy.draft;
        copy.invalid=!d || d.project_id!==id || d.base_revision!==revision || d.source_system!==state.sourceSystem ||
          d.analysis_id!==(state.data.project.analysis_id||null) || !Array.isArray(d.edits);
        const duplicate=!copy.invalid && JSON.stringify(d.edits)===state.saved &&
          JSON.stringify(d.smoothing||{enabled:false,window_seconds:.5})===JSON.stringify(state.savedSmoothing) &&
          JSON.stringify(d.motion||defaultMotion())===JSON.stringify(state.savedMotion);
        if(duplicate && copy.key===base && localStorage.getItem(base)===copy.value)localStorage.removeItem(base);
        return !duplicate;
      });
    }catch{
      draftStorageWarning("无法读取浏览器本地草稿。请允许本地存储，或直接保存为正式修订。");
      return;
    }
    if(!copies.length)return;
    const copy=copies.find(item=>item.key===preferredKey)||copies[0];
    const {key,value,draft,invalid}=copy;
    const picker=node("select");
    picker.id="draft-choice";
    picker.setAttribute("aria-label","选择要恢复的本地草稿");
    copies.forEach((item,index)=>{
      const option=node("option",draftDescription(item,index));
      option.value=item.key;
      picker.append(option);
    });
    picker.value=key;
    picker.onchange=()=>{if(currentContext()){offerSavedDraft(picker.value);$("draft-choice")?.focus();}};
    el.append(node("strong",copies.length+" 份本地草稿"),picker);
    const unchanged=()=>{
      if(!currentContext())return false;
      if(localStorage.getItem(key)===value)return true;
      notice("草稿已在另一页面更新或移除。请重新选择。");
      offerSavedDraft(key);
      return false;
    };
    if (!invalid) {
      const restore=node("button","恢复草稿","primary");
      restore.onclick=run(async()=>{
        if(!unchanged())return;
        const persisted=await applyDraft(draft.edits,"edit",draft.smoothing||{enabled:false,window_seconds:.5},draft.motion||defaultMotion(),copy);
        if(!sameProject()||!persisted)return;
        // Consume a closed session's snapshot only after a durable local
        // write. Other live tabs keep their own, independently editable copy.
        if(key!==ownDraftKey()){
          try{await StudioWorkbenchState.removeDraftCopy(localStorage,window.navigator?.locks,copy,sameProject);}
          catch{ /* The original snapshot remains recoverable. */ }
        }
        if(sameProject())notice("已恢复并校验本地草稿。请保存为新修订后生成视频。");
      });
      el.append(restore);
    }
    const discard=node("button",invalid?"丢弃损坏草稿":"丢弃本地草稿","quiet danger");
    discard.onclick=run(async()=>{
      if(!unchanged())return;
      if(!await confirmAction("丢弃选中的本地草稿？",draftDescription(copy,copies.indexOf(copy))+
        "。此操作无法撤销，其他草稿和正式修订均保留。","丢弃这份草稿")||!unchanged())return;
      const result=await StudioWorkbenchState.removeDraftCopy(localStorage,window.navigator?.locks,copy,currentContext,true);
      if(!sameProject())return;
      if(result==="active")notice("另一页面正在编辑这份草稿。请在该页面保存或撤销修改。",true);
      else if(result==="changed")notice("草稿状态已更改。请重新选择。");
      else notice("已丢弃选中的本地草稿，其他草稿和正式修订均保留。");
      offerSavedDraft(key);
    });
    el.append(discard,node("small",invalid?"这份草稿已损坏或与当前修订不符。可选择其他草稿。":
      "只显示当前修订的草稿。恢复前会先校验，其他页面的修改单独保留。",invalid?"invalid":""));
    el.disabled=state.busy||pending();
    el.hidden=false;
  }

  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function notice(message, error = false) {
    const el = $("notice");
    el.replaceChildren(node("span", message));
    const close = node("button", "×");
    close.setAttribute("aria-label", "关闭通知");
    close.onclick = () => { el.hidden = true; };
    el.append(close);
    el.className = error ? "error" : "";
    el.hidden = false;
  }
  const projectRequests=StudioWorkbenchState.createProjectRequestQueue();
  async function api(path, body, stillCurrent, previewView="validate") {
    if(body!==undefined && /\/(?:preview|previews|revisions|visual-plan|motion-plan)$/.test(path) && body.source_system===undefined)
      body={...body,source_system:state.sourceSystem};
    if(body!==undefined && /\/(?:preview|previews|revisions|visual-plan)$/.test(path) &&
        body.smoothing===undefined)body={...body,smoothing:clone(state.smoothing)};
    if(body!==undefined&&/\/(?:preview|previews|revisions|motion-plan)$/.test(path)&&body.motion===undefined)
      body={...body,motion:clone(state.motion)};
    // Freeze the full request before waiting; the user may switch drivers or
    // projects while an earlier cache reader is still running.
    const options = {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "Content-Type": "application/json", "X-Studio-Token": state.token },
      body: body === undefined ? undefined : JSON.stringify(body)
    };
    // Local previews use the native samples from the project. Only history
    // operations need a fresh authoritative motion track with validation.
    if (body !== undefined && path.endsWith("/preview")) options.headers["X-Studio-Preview"]=previewView;
    return projectRequests.run(path,options.method,async()=>{
      // Only opt-in temporary previews can expire while waiting for the cache.
      // Confirmation/save calls never opt in. An already sent request finishes
      // normally; its caller still checks identity before adopting the result.
      if(stillCurrent && options.method==="POST" && /\/(preview|motion-plan)$/.test(path) &&
          !stillCurrent())return null;
      const response = await fetch(path, options);
      let result;
      try { result = await response.json(); }
      catch { throw new Error("本地服务返回了无法识别的响应（" + response.status + "）。请检查服务日志。"); }
      if (!response.ok) {
        const msg = result.error || result.detail || result.message || ("请求失败（" + response.status + "）");
        const error=new Error(typeof msg==="string"?msg:JSON.stringify(msg));
        error.code=result.code;
        throw error;
      }
      return result;
    });
  }
  function run(fn) {
    return async event => {
      if (event) event.preventDefault();
      try { await fn(event); }
      catch (error) {
        if (error.name !== "AbortError") notice(error.message || String(error), true);
      }
    };
  }
  function clock(seconds) {
    const ms = Math.max(0, Math.round(Number(seconds || 0) * 1000));
    return String(Math.floor(ms / 60000)).padStart(2, "0") + ":" +
      String(Math.floor(ms / 1000) % 60).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
  }
  function motionAutoSignature(edits,motion){
    return emotionSignature(edits)+JSON.stringify([motion.engine,motion.sensitivity,motion.min_hold_seconds,motion.transition_seconds]);
  }
  const shownMotion=()=>state.motionTx?.valid?state.motionTx.config:state.motion;
  function adoptMotionPlan(plan,edits,motion){
    state.motionPlan=plan;state.motionSignature=motionAutoSignature(edits,motion);
    state.motionPreview=plan;state.motionError="";
  }
  function scheduleMotionPlan(edits=visibleEdits(),motion=shownMotion()){
    if(!state.data||state.loading)return;
    clearTimeout(state.motionTimer);state.motionSeq++;
    const signature=motionAutoSignature(edits,motion);
    if(motion.engine==="legacy"){
      state.motionPreview={times_us:[],auto:[],effective:[],segments:[]};drawMotion();return;
    }
    if(state.motionPlan&&signature===state.motionSignature){
      try{state.motionPreview=StudioMotion.applyOverrides(state.motionPlan,motion,durationUs());state.motionError="";}
      catch(error){state.motionError=error.message;}
      drawMotion();return;
    }
    state.motionPreview=null;state.motionError="";drawMotion();
    const snapshot=clone(edits),config=clone(motion),serial=state.loadSerial,seq=state.motionSeq;
    const id=projectId(),rev=revisionId();
    const current=()=>Boolean(state.data)&&seq===state.motionSeq&&serial===state.loadSerial&&!state.loading&&
      id===projectId()&&rev===revisionId()&&signature===motionAutoSignature(visibleEdits(),shownMotion());
    state.motionTimer=setTimeout(async()=>{
      try{
        const plan=await api("/api/projects/"+urlId(id)+"/motion-plan",
          {base_revision:rev,edits:snapshot,smoothing:clone(state.smoothing),motion:config}, current);
        if(!current())return;
        adoptMotionPlan(plan,snapshot,config);drawMotion();
      }catch(error){
        if(current()){state.motionError=error.message;drawMotion();}
      }
    },200);
  }
  function updateMotionStatus(){
    const tx=state.motionTx,el=$("motion-adjustment-state");
    el.dataset.state=tx?.error?"error":state.motionFinal||tx?.changed?"pending":"ready";
    el.textContent=tx?.error|| (state.motionFinal?"正在确认运动调整…":tx?.changed?
      "本地运动预览 · 离开输入框 / Enter 确认一步":"就绪 · 输入即时更新运动轨道");
  }
  function fillMotionForm(){
    const config=state.motion;
    $("motion-engine").value=config.engine;$("motion-sensitivity").value=config.sensitivity;
    $("motion-hold").value=config.min_hold_seconds;$("motion-transition").value=config.transition_seconds;
    const edit=config.overrides.find(e=>e.id===state.motionEditingId);
    $("motion-override-fields").hidden=!edit;$("motion-end-edit").hidden=!edit;
    if(!edit){state.motionEditingId=null;return;}
    $("motion-mode").value=edit.mode;
    for(const [id,key] of [["motion-start","start_us"],["motion-end","end_us"],["motion-in","transition_in_us"],["motion-out","transition_out_us"]])
      $(id).value=edit[key]/1e6;
    $("motion-interpolation").value=edit.interpolation||"smootherstep";$("motion-note").value=edit.note||"";
    for(const key of Object.keys(StudioMotion.bounds))$("motion-param-"+key).value=edit.params?.[key]??"";
  }
  function readMotionForm(){
    const number=id=>{
      const raw=$(id).value;if(raw.trim()===""||!Number.isFinite(Number(raw)))throw new Error("运动输入需为完整的有限数值。");
      return Number(raw);
    };
    const config=clone(state.motionTx?.base||state.motion);
    config.engine=$("motion-engine").value;config.sensitivity=number("motion-sensitivity");
    config.min_hold_seconds=number("motion-hold");config.transition_seconds=number("motion-transition");
    if(state.motionEditingId){
      const params={};
      for(const key of Object.keys(StudioMotion.bounds)){
        if($("motion-param-"+key).value.trim()!=="")params[key]=number("motion-param-"+key);
      }
      const previous=config.overrides.find(e=>e.id===state.motionEditingId);
      const edit={id:state.motionEditingId,mode:$("motion-mode").value,enabled:previous?.enabled!==false,
        start_us:Math.round(number("motion-start")*1e6),end_us:Math.round(number("motion-end")*1e6),
        transition_in_us:Math.round(number("motion-in")*1e6),transition_out_us:Math.round(number("motion-out")*1e6),
        interpolation:$("motion-interpolation").value,note:$("motion-note").value,params};
      config.overrides=previous?config.overrides.map(e=>e.id===edit.id?edit:e):[...config.overrides,edit];
    }
    return StudioMotion.validateConfig(config,durationUs());
  }
  function motionInput(){
    if(!state.data||state.loading||state.busy||state.motionFinal)return;
    if(state.tx?.changed||state.confirmQueue.length||state.finalizing){
      notice("请先确认或取消当前数值调整，再修改运动。",true);return;
    }
    if(!state.motionTx)state.motionTx={base:clone(state.motion),config:clone(state.motion),valid:true,changed:false,
      serial:state.loadSerial,id:projectId(),revision:revisionId()};
    if(state.motionFrame!==null)cancelAnimationFrame(state.motionFrame);
    state.motionFrame=requestAnimationFrame(()=>{state.motionFrame=null;evaluateMotion();});
  }
  function evaluateMotion(){
    const tx=state.motionTx;if(!tx)return;
    try{
      tx.config=readMotionForm();tx.valid=true;tx.error="";
      tx.changed=JSON.stringify(tx.base)!==JSON.stringify(tx.config);
      scheduleMotionPlan(state.edits,tx.config);
    }catch(error){tx.valid=false;tx.changed=true;tx.error=error.message;}
    updateDraft();
  }
  function cancelMotion(){
    state.motionSeq++;clearTimeout(state.motionTimer);
    if(state.motionFrame!==null)cancelAnimationFrame(state.motionFrame);
    state.motionFrame=null;state.motionTx=null;state.motionError="";
    if(state.data){fillMotionForm();scheduleMotionPlan(state.edits,state.motion);}
    updateDraft();drawMotion();
  }
  async function finishMotion(){
    if(state.motionFrame!==null){cancelAnimationFrame(state.motionFrame);state.motionFrame=null;evaluateMotion();}
    if(state.motionFinal){await state.motionFinal;return;}
    const tx=state.motionTx;
    if(!tx?.changed){state.motionTx=null;return;}
    if(!tx.valid)throw new Error(tx.error||"请先修正运动设置。");
    state.motionTx=null;
    state.motionFinal=(async()=>{
      try{
        await applyDraft(state.edits,"edit",state.smoothing,tx.config);
      }catch(error){
        if(tx.serial===state.loadSerial&&!state.loading){
          state.motionTx={...tx,valid:false,error:"运动调整未确认："+error.message,changed:true};
          scheduleMotionPlan(state.edits,state.motion);
        }
        throw error;
      }finally{state.motionFinal=null;updateDraft();}
    })();
    await state.motionFinal;
  }
  function renderMotionEdits(){
    const list=$("motion-overrides");list.replaceChildren();
    if(!state.motion.overrides.length){list.append(node("p","尚无人工运动覆盖。","hint"));return;}
    for(const edit of state.motion.overrides){
      const row=node("div",undefined,"edit-item"+(edit.enabled===false?" off":""));row.dataset.motionId=edit.id;
      const enabled=document.createElement("input");enabled.type="checkbox";enabled.checked=edit.enabled!==false;
      enabled.setAttribute("aria-label","启用运动 "+edit.id);
      enabled.onchange=run(async()=>{
        if(pending()){enabled.checked=!enabled.checked;throw new Error("请先确认或取消当前调整。");}
        const next=clone(state.motion);next.overrides.find(e=>e.id===edit.id).enabled=enabled.checked;
        try{await applyDraft(state.edits,"edit",state.smoothing,next);}
        catch(error){enabled.checked=!enabled.checked;throw error;}
      });row.append(enabled);
      const description=node("div",undefined,"edit-description");
      description.append(node("strong",StudioMotion.labels[edit.mode]),node("p",clock(edit.start_us/1e6)+" — "+clock(edit.end_us/1e6)+
        " · 进入 "+edit.transition_in_us/1e6+"s / 退出 "+edit.transition_out_us/1e6+"s"));
      if(edit.note)description.append(node("p",edit.note));row.append(description);
      const select=node("button","编辑","quiet");
      select.onclick=run(async()=>{await finishPending();activateInspector("motion");state.motionEditingId=edit.id;fillMotionForm();
        seek(edit.start_us/1e6);$("motion-mode").focus();});
      const remove=node("button","删除","quiet danger");
      remove.onclick=run(async()=>{
        if(pending())throw new Error("请先确认或取消当前调整。");
        const next=clone(state.motion);next.overrides=next.overrides.filter(e=>e.id!==edit.id);
        await applyDraft(state.edits,"edit",state.smoothing,next);
      });row.append(select,remove);list.append(row);
    }
  }
  function drawMotion(){
    const canvas=$("motion-timeline");if(!canvas)return;
    const ctx=canvas.getContext("2d"),w=Math.max(280,canvas.clientWidth),h=150,dpr=devicePixelRatio||1;
    canvas.width=Math.round(w*dpr);canvas.height=h*dpr;ctx.scale(dpr,dpr);
    const motion=shownMotion(),plan=state.motionPreview;
    const signature=state.data?motionAutoSignature(visibleEdits(),motion):null;
    const ready=motion.engine==="flow-v1"&&plan?.times_us?.length&&signature===state.motionSignature;
    canvas.dataset.ready=String(Boolean(ready));
    trackCursor(canvas,w,ready);
    const status=$("motion-plan-state");
    status.dataset.engine=motion.engine;
    status.dataset.sensitivity=ready?String(plan.config?.sensitivity??motion.sensitivity):"";
    status.textContent=state.motionError?"运动规划暂不可用："+state.motionError:motion.engine==="legacy"?
      "旧引擎 · 既有运动不变，人工运动覆盖保留但不生效。":!ready?
      plan?.status==="unavailable"?"运动规划不可用："+plan.reason:"自动运动规划待确认 · 不显示过期自动轨道。":"自动运动规划已就绪 · 人工覆盖独立于情绪与视觉数值修改。";
    ctx.font="11px sans-serif";ctx.fillStyle="#a3b2c9";
    if(!ready){ctx.fillText(motion.engine==="legacy"?"切换多模式引擎以开启独立运动轨道。":plan?.status==="unavailable"?"当前数据缺失，未生成虚构运动数据。":"正在等待匹配当前情绪与设置的运动规划…",12,62);
      $("motion-frame").textContent="暂无当前时间的已匹配运动数据。";return;}
    const colors={rise:"#69b7a6",fall:"#6d8da9",orbit:"#a293c2",spiral:"#b88cc4",expand:"#d3a968",
      gather:"#75a68e",meteor:"#d78978",wave:"#70abc1",turbulent:"#a38c78"};
    const range=viewRange(),left=52,right=w-15;
    for(const [key,top,label] of [["auto",25,"自动"],["effective",80,"生效"]]){
      ctx.fillStyle="#a3b2c9";ctx.fillText(label,4,top+19);
      ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,34);ctx.clip();
      const segments=[],opacity=key==="auto"?.65:.88;
      // Preblend to opaque colors: neighboring samples may overlap one pixel
      // after rounding, but must not accumulate alpha into visible seams.
      const background=getComputedStyle(canvas.closest(".card")).backgroundColor.match(/[\d.]+/g);
      const base=background?.length>=3?background.slice(0,3).map(Number):[20,29,43];
      const fills=Object.fromEntries(Object.entries(colors).map(([mode,color])=>{
        const rgb=[1,3,5].map((position,index)=>Math.round(
          parseInt(color.slice(position,position+2),16)*opacity+base[index]*(1-opacity)));
        return [mode,"rgb("+rgb.join(",")+")"];
      }));
      for(let i=0;i<plan.times_us.length;i++){
        const start=plan.times_us[i]/1e6,end=(plan.times_us[i+1]??durationUs())/1e6;
        if(end<=start||end<=range.start||start>=range.end)continue;
        const frame=plan[key][i],x=Math.floor(viewX(Math.max(start,range.start),left,right)),
          x2=Math.ceil(viewX(Math.min(end,range.end),left,right)),width=x2-x;
        const previous=segments[segments.length-1];
        if(previous&&previous.mode===frame.mode&&previous.end===start)previous.end=end;
        else segments.push({mode:frame.mode,start,end});
        let heightStart=top;
        for(const c of frame.components){
          ctx.fillStyle=fills[c.mode]||"#64748b";
          const nextHeight=heightStart+c.weight*34;
          ctx.fillRect(x,Math.floor(heightStart),width,Math.ceil(nextHeight)-Math.floor(heightStart));
          heightStart=nextHeight;
        }
      }
      // Paint text only after every band is complete. One intact label per
      // contiguous dominant-mode segment; omit labels that cannot fit.
      for(const segment of segments){
        const x1=Math.max(left,viewX(segment.start,left,right)),x2=Math.min(right,viewX(segment.end,left,right));
        const text=StudioMotion.labels[segment.mode]||segment.mode,textWidth=ctx.measureText(text).width;
        if(x2-x1<textWidth+12)continue;
        const textX=x1+(x2-x1-textWidth)/2;
        ctx.strokeStyle="#101826";ctx.lineWidth=3;ctx.lineJoin="round";
        ctx.strokeText(text,textX,top+21);
        ctx.fillStyle="#edf3fb";ctx.fillText(text,textX,top+21);
      }
      ctx.restore();
    }
    ctx.fillStyle="#a3b2c9";ctx.fillText(clock(range.start),left,140);ctx.fillText(clock(range.end),right-70,140);
    readMotion(plan);
  }
  function readMotion(plan) {
    const current=StudioMotion.sampleFrame(plan,Math.round(state.time*1e6));
    $("motion-frame").textContent=clock(state.time)+" · "+({auto:"自动",manual:"人工",transition:"过渡"}[current.source]||current.source)+
      " · "+current.components.map(c=>StudioMotion.labels[c.mode]+" "+Math.round(c.weight*100)+"% / 速度 "+c.params.speed.toFixed(3)+
        " / 一致性 "+c.params.coherence.toFixed(2)+" / 湍流 "+c.params.turbulence.toFixed(2)+
        " / 方向 "+c.params.direction_deg.toFixed(1)+"° / 中心 "+c.params.center_x.toFixed(2)+","+c.params.center_y.toFixed(2)+
        " / 半径 "+c.params.radius.toFixed(2)+" / 旋转 "+c.params.rotation+" / 径向 "+c.params.radial.toFixed(2)+
        " / 脉动 "+c.params.pulse.toFixed(2)+" / 拖尾 "+c.params.trail_seconds.toFixed(2)+"s").join(" ｜ ");
    $("motion-frame").dataset.mode=current.mode;$("motion-frame").dataset.source=current.source;
  }
  function updateDraft() {
    const changed = dirty();
    const historical = state.data && revisionId() !== state.data.project.current_revision;
    const blocked = state.loading || state.busy || !state.data;
    $("editor").classList.toggle("disabled", state.loading || !state.data);
    $("editor").inert = state.loading || !state.data;
    $("editor").setAttribute("aria-disabled", String(state.loading || !state.data));
    $("editor").setAttribute("aria-busy", String(state.loading || state.busy));
    $("revision-select").disabled = blocked;
    $("refresh-outputs").disabled = blocked;
    $("sample-controls").disabled = blocked;
    $("source-system").disabled = blocked || pending();
    $("project-list").querySelectorAll("button").forEach(button => { button.disabled = state.loading || state.busy; });
    $("draft-state").textContent = state.loading ? "正在载入项目…" : pending() ? "临时预览 · 尚待确认" :
      changed ? "草稿已修改 · 尚未保存" : state.data ? "已保存 · " + revisionId() : "尚未选择项目";
    $("draft-state").classList.toggle("dirty", changed);
    $("draft-recovery").disabled=blocked||changed||pending();
    $("other-drafts").disabled=blocked||changed||pending();
    $("save-revision").disabled = (!changed && !historical && !pending()) || blocked || Boolean(state.tx?.error||state.motionTx?.error);
    $("save-revision").textContent = pending() ? "确认当前调整并保存" : historical ? "以此草稿恢复为新版本" : "保存为新修订";
    updateSaveRecovery(blocked);
    updateOutputRange();
    $("edit-form").querySelector("button").disabled = blocked;
    $("edit-form").querySelectorAll("input,select,textarea").forEach(control => { control.disabled = blocked||Boolean(state.motionTx?.changed||state.motionFinal); });
    $("reset-draft").disabled = blocked;
    $("preview-edit").disabled=blocked || Boolean(state.tx?.error||state.motionTx?.error);
    $("motion-form").querySelectorAll("input,select,button").forEach(control=>{
      control.disabled=blocked||Boolean(state.tx?.changed||state.finalizing||state.confirmQueue.length);
    });
    $("motion-cancel").hidden=!state.motionTx?.changed;
    $("apply-smoothing").disabled=blocked;
    $("smoothing-enabled").disabled=blocked;
    $("smoothing-window").disabled=blocked;
    $("smoothing-state").textContent=(state.smoothing.enabled ? "已开启 · "+state.smoothing.window_seconds+" 秒窗口" : "未开启")+
      " · 原始预测只读；人工目标精确生效。";
    $("undo-draft").disabled = blocked || Boolean(state.drag) || (!state.undoStack.length && !pending());
    $("redo-draft").disabled = blocked || Boolean(state.drag) || pending() || !state.redoStack.length;
    $("history-state").textContent = "可撤销 " + state.undoStack.length + " 步 · 可重做 " +
      state.redoStack.length + " 步 · 最多 50 步；输入框保留原生撤销。";
    updateVideoLabel();
    adjustmentStatus();
    updateMotionStatus();
    updateTransport();
  }
  function outputDetails(item) {
    return StudioWorkbenchState.describeOutput(item,state.data.project.duration,clock);
  }
  function updateVideoLabel() {
    const r=state.selectedRender, label=$("video-version");
    if (!r) {
      label.textContent="选择已生成的视频即可播放。";
      return;
    }
    const info=outputDetails(r), notes=[];
    if(info.preview) notes.push("冻结草稿不属于正式修订输出");
    if(dirty()||pending()) notes.push(info.preview?"当前草稿可能与此快照不同":"数值已变化，此视频尚未更新");
    if(r.revision!==revisionId()) notes.push("与当前查看的修订不同");
    if(info.driver!==state.sourceSystem) notes.push("请核对视频驱动与当前模型");
    label.textContent=info.origin+" · 驱动 "+info.driver+" · "+(r.snapshot_id||r.id);
    if(notes.length)label.append(node("strong",notes.join("。"),"output-warning"));
  }
  function showOutputInfo() {
    const r=state.selectedRender, summary=$("video-details"), source=$("download-source");
    summary.replaceChildren();
    summary.hidden=!r;
    source.hidden=!r;
    if(!r)return;
    const info=outputDetails(r);
    summary.append(node("strong",info.kind+" · "+info.range),node("span",info.format));
    if(info.requested)summary.append(node("span","请求区间 "+info.requested));
    if(info.verification)summary.append(node("span",info.verification,"verified-output"));
    if(r.warning)summary.append(node("span",r.warning,"danger"));
    source.textContent="所选视频与配套文件 · "+info.kind+" · "+info.range+" · "+info.origin+
      " · 驱动 "+info.driver+" · "+r.id;
  }
  async function refreshProjects() {
    const result = await api("/api/bootstrap");
    state.token = result.token;
    state.projects = result.projects || [];
    renderProjects();
  }
  // Source discovery verifies local analysis records. Never hold the editor
  // or draft recovery open while a closed import panel scans those files.
  let catalogRequest = null, catalogReady = false, catalogVersion = 0;
  function catalogState(message, failed = false) {
    for (const panel of document.querySelectorAll(".new-project")) {
      const status = panel.querySelector(".catalog-state");
      status.textContent = message;
      status.hidden = !message;
      status.classList.toggle("danger", failed);
      panel.querySelector(".catalog-retry").hidden = !failed;
    }
  }
  function refreshSources() {
    if (catalogRequest || catalogReady) return catalogRequest;
    catalogState("正在读取已有素材和分析…");
    const version = catalogVersion;
    catalogRequest = api("/api/sources").then(result => {
      if (version !== catalogVersion) return;
      populateSources(result);
      catalogReady = true;
      catalogState("");
    }).catch(error => {
      if (version === catalogVersion)
        catalogState("素材列表读取失败。仍可手动填写路径。" + error.message, true);
    }).finally(() => {
      catalogRequest = null;
      if (version !== catalogVersion && document.querySelector(".new-project[open]"))
        return refreshSources();
    });
    return catalogRequest;
  }
  function invalidateSources() {
    catalogVersion++;
    catalogReady = false;
    if (document.querySelector(".new-project[open]")) refreshSources();
  }
  function populateSources(result) {
    state.sources=result;
    for(const [id,items,label,value] of [
      ["analysis-source",result.analyses||[],item=>item.name||item.id,item=>item.id],
      ["v2-source",result.v2_projects||[],item=>item.name||item.id,item=>item.path],
      ["library-select",result.library||[],item=>item.name||item.title||item.path||item.audio_path,item=>item.path||item.audio_path]]){
      const select=$(id),previous=select.value;select.replaceChildren();
      const empty=node("option",items.length?"请选择…":"暂无可用项目 / 素材");empty.value="";select.append(empty);
      for(const item of items){const option=node("option",label(item));option.value=value(item)||"";select.append(option);}
      if([...select.options].some(o=>o.value===previous))select.value=previous;
    }
    updateAnalysisDrivers();
  }
  function updateAnalysisDrivers(){
    const item=(state.sources.analyses||[]).find(item=>item.id===$("analysis-source").value);
    const raw=item?.systems||[],systems=Array.isArray(raw)?raw:Object.keys(raw);
    const select=$("analysis-driver"),previous=select.value;select.replaceChildren();
    for(const system of systems){const id=typeof system==="string"?system:system.id;
      const option=node("option",typeof system==="string"?system:system.label||id);option.value=id;select.append(option);}
    if(!systems.length){const option=node("option","请选择已有分析");option.value="";select.append(option);}
    select.value=StudioWorkbenchState.preserveSelection([...select.options].map(option=>option.value),previous);
  }
  function renderSystemControls(){
    const systems=state.data?.systems||Object.entries(state.data?.project?.systems||{}).map(([id,v])=>({id,...v}));
    const select=$("source-system"),container=$("comparison-systems");select.replaceChildren();container.replaceChildren();
    const colors=["#e7a4ff","#ffb577","#79b6ff"];
    for(const [index,system] of systems.entries()){
      const id=typeof system==="string"?system:system.id,label=system.label||id;
      const option=node("option",label);option.value=id;option.disabled=system.available===false;select.append(option);
      const wrapper=node("label",undefined,"check-label"),input=document.createElement("input");input.type="checkbox";input.value=id;
      input.checked=state.comparisons.has(id);input.disabled=!comparisonSources().some(item=>item.id===id);
      input.onchange=()=>{if(input.checked)state.comparisons.add(id);else state.comparisons.delete(id);drawTimeline();};
      wrapper.style.color=colors[index%colors.length];wrapper.append(input,node("span",label+(input.disabled?" · 原始数据不可用":"")));container.append(wrapper);
    }
    if(![...select.options].some(o=>o.value===state.sourceSystem)){
      const option=node("option",state.sourceSystem);option.value=state.sourceSystem;select.append(option);
    }
    select.value=state.sourceSystem;
    $("driver-state").textContent="当前驱动为 "+state.sourceSystem+"，跟随修订保存。下方勾选仅影响曲线显示。";
    const status=systems.find(system=>system.id===state.sourceSystem)?.prediction_status;
    const verified=status?.evidence==="verified_frozen_record";
    let title="预测状态未确认",detail="缺少或无法核对该模型的状态凭证；不表示已验证或已校准。";
    if(verified&&status.kind==="research"&&status.research==="not_promoted"&&status.calibration==="unavailable"){
      title=(state.sourceSystem==="b00"?"研究对照":"研究候选")+" · 未获准替换默认模型";
      detail=state.sourceSystem==="b00"?"当前为未校准的原始预测，仅供对照；不作为已验证的替换模型。":"当前为未校准的原始预测；尚未通过全部验证，不应视为已超过 V2。";
    }else if(status?.kind==="legacy"){
      title="历史模型 · 保留原有行为";
      detail=verified&&status.calibration==="not_applied"?"当前为历史原始预测，未应用校准；不表示已通过新模型验证。":"研究与校准状态未记录或无法核对；不表示已通过新模型验证。";
    }
    $("prediction-status-title").textContent=title;
    $("prediction-status-detail").textContent=detail;
  }
  function comparisonSources(){
    const values=state.data?.timeline?.comparison_systems||{};
    return Array.isArray(values)?values:Object.entries(values).map(([id,value])=>({id,...value}));
  }
  function comparisonCurves(){
    return comparisonSources().filter(item=>state.comparisons.has(item.id)).map(item=>{
      if(!item.preview){
        item.preview=StudioTimeline.sourcePreview(item,durationUs(),[],null);
      }
      return item;
    }).filter(Boolean);
  }
  function dialogChoice(id,message){
    const dialog=$(id);if(message&&$("switch-message"))$("switch-message").textContent=message;
    if(dialog.open)return Promise.resolve("cancel");
    return new Promise(resolve=>{dialog.returnValue="cancel";dialog.addEventListener("close",()=>resolve(dialog.returnValue||"cancel"),{once:true});dialog.showModal();});
  }
  async function confirmAction(title,message,acceptLabel){
    if(!state.data||state.loading||state.busy||$("action-dialog").open)return false;
    const serial=state.loadSerial,id=projectId(),revision=revisionId(),driver=state.sourceSystem;
    $("action-title").textContent=title;$("action-message").textContent=message;
    $("action-accept").textContent=acceptLabel;
    const choice=await dialogChoice("action-dialog");
    return choice==="accept"&&!state.loading&&!state.busy&&state.loadSerial===serial&&
      projectId()===id&&revisionId()===revision&&state.sourceSystem===driver;
  }
  function draftSignature(){
    return JSON.stringify([state.edits,state.motion,state.smoothing,state.sourceSystem]);
  }
  function updateSaveRecovery(blocked){
    const saved=state.saveRecovery;
    $("save-recovery").hidden=!saved;
    if(!saved)return;
    const same=saved.signature===draftSignature()&&!pending();
    const keep=Boolean((!same||!saved.key)&&(dirty()||pending()));
    const status=saved.revision?
      "已保存 "+saved.revision+"，但读取失败。当前仍显示 "+revisionId()+"。":
      "另一页面已保存新版。当前仍显示 "+revisionId()+"，本次提交没有覆盖它。";
    const label=keep?"保留草稿并查看"+(saved.revision?"已存版本":"最新版"):
      saved.revision?"重新读取 "+saved.revision:"查看最新修订";
    $("save-recovery-message").textContent=status+(keep?
      "将先保留当前修改。可从对应修订恢复草稿，不会自动合并。":"重新读取不会再次提交。");
    $("recover-save").textContent=label;
    $("recover-save").disabled=blocked||Boolean(state.drag);
    $("save-revision").textContent=keep?"先处理上方保存提示":label;
    $("save-revision").disabled=blocked||keep;
    if(!keep&&saved.revision)$("draft-state").textContent="已保存 "+saved.revision+" · 待读取";
    $("source-system").disabled=true;
  }
  async function readSavedRevision(saved){
    const matched=saved.key&&saved.signature===draftSignature();
    try{
      await loadProject(saved.id,saved.revision);
    }catch(error){
      state.saveRecovery=saved;
      if(saved.revision)throw new Error("已保存 "+saved.revision+"，读取失败。"+error.message);
      throw error;
    }
    if(matched){
      try{
        if(localStorage.getItem(saved.key)===saved.copy)localStorage.removeItem(saved.key);
      }catch{ /* Retain a safety copy if storage is unavailable. */ }
      offerSavedDraft();
    }
  }
  async function retrySaveRead(){
    const saved=state.saveRecovery;
    if(!saved||state.busy||state.loading||state.drag||projectId()!==saved.id)return;
    await finishPending();
    if(saved!==state.saveRecovery||state.busy||state.loading)return;
    if(dirty()&&(!saved.key||saved.signature!==draftSignature())&&!persistDraft())
      throw new Error("无法保留本地草稿，未切换修订。请检查浏览器存储。");
    state.busy=true;updateDraft();
    try{
      await readSavedRevision(saved);
      notice("已读取 "+revisionId()+"。请核对作品和草稿。");
    }finally{state.busy=false;updateDraft();}
  }
  async function submitRevision(body,consumeDraft){
    const saved={id:projectId(),signature:draftSignature(),key:consumeDraft?ownDraftKey():null};
    if(saved.key){
      try{saved.copy=localStorage.getItem(saved.key);}catch{ /* Saving works without storage. */ }
    }
    let result;
    try{result=await api(projectRoute()+"/revisions",body);}
    catch(error){
      if(error.code==="revision_conflict")state.saveRecovery={id:saved.id};
      throw error;
    }
    saved.revision=result.id||result.revision?.id;
    if(!saved.revision)throw new Error("未收到新修订编号，请先查看最新修订。");
    await readSavedRevision(saved);
  }
  async function saveCurrentRevision(){
    if(state.saveRecovery||state.loading||state.busy)return;
    await finishPending();
    if(state.saveRecovery||state.loading||state.busy)return;
    if(!dirty()&&revisionId()===state.data.project.current_revision)return;
    state.busy=true;updateDraft();
    try{
      await submitRevision({base_revision:state.data.project.current_revision,edits:clone(state.edits)},true);
      notice("已保存新修订，驱动模型及全部制作配置已锁定。");
    }finally{state.busy=false;updateDraft();}
  }
  async function guardSwitch(){
    if(!state.data||(!dirty()&&!pending()))return true;
    if(state.saveRecovery){
      if(!await confirmAction("保留草稿后切换","将保留当前修改，切换时不会再次提交。","保留并切换"))return false;
      return StudioWorkbenchState.prepareSwitch("keep",{finishPending,persistDraft});
    }
    const choice=await dialogChoice("switch-dialog",revisionId()===state.data.project.current_revision?
      "先处理草稿，再切换项目或修订。":
      "你正在编辑历史修订 "+revisionId()+"。保存会创建新的当前版本。原有版本全部保留，"+
      state.data.project.current_revision+" 的其他修改不会自动合并。");
    // Invalid temporary edits must be corrected/cancelled explicitly, never silently lost.
    return StudioWorkbenchState.prepareSwitch(choice,{finishPending,saveRevision:saveCurrentRevision,persistDraft});
  }
  async function switchDriver(next){
    $("source-system").value=state.sourceSystem;
    if(!state.data||next===state.sourceSystem||state.loading||state.busy||state.saveRecovery)return;
    if(!await guardSwitch())return;
    const choice=await dialogChoice("driver-dialog");if(choice==="cancel")return;
    await finishPending();
    const previous=state.sourceSystem,edits=choice==="retain"?clone(state.edits):[];
    const smoothing=choice==="retain"?clone(state.smoothing):{enabled:false,window_seconds:.5};
    const motion=choice==="retain"?clone(state.motion):defaultMotion();
    state.busy=true;updateDraft();
    try{
      // Use immutable selected-model samples already in the project payload.
      // GET with a source override would evaluate the *saved old edits* first,
      // preventing a reset when those edits are invalid for the new model.
      const alternate=comparisonSources().find(source=>source.id===next);
      StudioTimeline.sourcePreview(alternate,durationUs(),edits,smoothing);
      if(edits.some(e=>e.enabled!==false&&e.layer==="visual")){
        const consumer=state.pageId+":driver-switch:"+crypto.randomUUID(),deadline=Date.now()+30*60*1000;
        while(true){
          const result=await api(projectRoute()+"/visual-plan",{base_revision:revisionId(),edits,smoothing,
            source_system:next,consumer_id:consumer,consumer_seq:++state.consumerSeq,purpose:"confirmed"});
          if(result.status==="ready")break;
          if(result.status!=="queued"||!result.job_id)throw new Error("新驱动模型的视觉规划未能启动。");
          $("driver-state").textContent="正在为 "+next+" 准备真实视觉规划，完成后重新校验保留的修改…";
          const jobs=await api("/api/jobs"),job=(jobs.jobs||jobs).find(item=>item.id===result.job_id);
          if(job&&["failed","cancelled","interrupted"].includes(job.status))throw new Error("新驱动模型视觉规划失败："+(job.error||job.status));
          if(Date.now()>deadline)throw new Error("规划仍在后台处理，请稍后重试切换。当前修订未变更。");
          await new Promise(resolve=>setTimeout(resolve,1500));
        }
      }
      await api(projectRoute()+"/preview",{base_revision:revisionId(),edits,smoothing,motion,source_system:next});
      await submitRevision({base_revision:state.data.project.current_revision,
        edits,smoothing,motion,source_system:next},false);
      notice("驱动已从 "+previous+" 切换为 "+next+"，已创建新修订。原模型结果和历史保留。");
    }finally{state.busy=false;renderSystemControls();updateDraft();}
  }
  function renderProjects() {
    const list = $("project-list");
    list.replaceChildren();
    if (!state.projects.length) list.append(node("p", "还没有项目。从下方添加音乐开始。", "muted"));
    const query=$("project-search").value.trim().toLocaleLowerCase();
    const projects=state.projects.filter(p=>(p.name||p.id).toLocaleLowerCase().includes(query));
    if(state.projects.length&&!projects.length)list.append(node("p","没有匹配的项目。清空搜索可查看全部项目。","muted"));
    for (const p of projects) {
      const b = node("button", p.name || p.id, "project-button" + (state.data && p.id === projectId() ? " active" : ""));
      b.dataset.projectId = p.id;
      b.disabled = state.loading || state.busy;
      b.append(node("small", (p.duration ? clock(p.duration) : "待分析") + " · " + (p.current_revision || "分析中")));
      b.onclick = run(async () => {
        if (state.loading || state.busy || state.drag) return;
        if (!await guardSwitch()) return;
        await loadProject(p.id);
      });
      list.append(b);
    }
  }
  async function loadProject(id, revision) {
    // A short output may end far from the current edit. The entire song owns
    // the cursor, unless a player was actively advancing it at the handoff.
    const owner=state.playback;
    const position=owner&&!owner.media.paused&&!owner.media.seeking&&owner.media.src===owner.src
      ?owner.media.currentTime+(owner.id==="video"?videoOffset():0):state.time;
    const serial = ++state.loadSerial;
    state.loading = true;
    state.motionSeq++;clearTimeout(state.motionTimer);
    discardCandidatePlans();
    cancelAdjustment(true);
    state.planSeq++; state.planRequest = false; state.planJob = null;
    state.visualPlan = null; state.visualPreview = null; state.planSignature = null;
    state.visualRequested = false;
    // Remove old restore/discard actions immediately, before any awaited request.
    $("draft-recovery").hidden=true;
    $("draft-recovery").replaceChildren();
    $("other-drafts").hidden=true;
    $("other-drafts").replaceChildren();
    $("notice").replaceChildren();
    $("notice").hidden = true;
    state.playback = null;
    $("audio").pause();
    $("video").pause();
    updateDraft();
    try {
      const data = await api("/api/projects/" + urlId(id) + (revision ? "?revision=" + urlId(revision) : ""));
      if (serial !== state.loadSerial) return;
      if(data?.project?.id!==id||!data.revision?.id||(revision&&data.revision.id!==revision))
        throw new Error("服务返回的项目或修订编号不符，保留当前内容。");
      state.saveRecovery=null;
      releaseDraftLock();
      state.draftSession++;
      draftStorageWarning();
      const sameRecording=StudioWorkbenchState.sameRecording(state.data?.project,data.project);
      state.data = data;
      // Install the new clock before any view reads it. The old playhead
      // may lie beyond a shorter song or the padded final video frame.
      state.time=sameRecording?Math.max(0,Math.min(position,data.project.duration)):0;
      if(!sameRecording)state.viewport={start:0,end:data.project.duration};
      // Reveal the editor before measuring canvas widths on the first load.
      document.body.classList.add("has-project");
      if (!document.activeElement?.closest("#project-library form")) setLibraryOpen(false);
      state.sourceSystem=data.revision.source_system||data.project.source_system||data.systems?.[0]?.id||"B01";
      state.displayReference=null;state.displayWindow=0;
      try{const saved=Number(localStorage.getItem("musicvisualization-v3:view:"+id));if([0,.5,1,2].includes(saved))state.displayWindow=saved;}catch{}
      $("display-smoothing").value=String(state.displayWindow);
      state.comparisons.clear();state.drawCache=new WeakMap();state.extentFor=StudioTimeline.createExtentCache();
      renderSystemControls();
      state.jobsExpanded=false;
      state.edits = clone(data.revision.edits || []);
      state.smoothing=clone(data.revision.smoothing||{enabled:false,window_seconds:.5});
      state.savedSmoothing=clone(state.smoothing);
      state.motion=clone(data.revision.motion||defaultMotion());
      state.savedMotion=clone(state.motion);
      state.motionPlan=data.timeline.motion||null;state.motionPreview=state.motionPlan;
      state.motionSignature=state.motionPlan?motionAutoSignature(state.edits,state.motion):null;
      state.motionError="";state.motionEditingId=null;
      fillMotionForm();renderMotionEdits();
      $("smoothing-enabled").checked=state.smoothing.enabled;
      $("smoothing-window").value=state.smoothing.window_seconds;
      state.saved = JSON.stringify(state.edits);
      state.preview = data.timeline;
      state.confirmedPreview = data.timeline;
      try { state.preview = state.confirmedPreview = localEmotion(state.edits); } catch { /* Read-only view remains available. */ }
      state.undoStack = []; state.redoStack = [];
      cancelEditing(false);
      $("loop-enabled").checked=false;
      if(!sameRecording){
        state.selectedRender=null;
        state.showAB=false;
        $("loop-a").value=0;$("loop-b").value=Math.min(10,data.project.duration);
        $("render-form").elements.start.value="0";$("render-form").elements.end.value="";
      }
      for(const input of [$("loop-a"),$("loop-b"),$("render-form").elements.start,$("render-form").elements.end])
        input.max=data.project.duration;
      updateAudition();
      state.axisCache={};
      updateViewportLabel();
      state.compare=null;
      $("compare-video").pause();$("compare-video").removeAttribute("src");
      $("compare-enabled").checked=false;
      updateComparison();
      $("playhead").value = state.time.toFixed(3);
      $("clock").textContent = clock(state.time);
      state.lastPlayer="audio";
      $("transport-total").textContent=" / "+clock(data.project.duration);
      $("project-title").textContent = data.project.name || id;
      $("project-meta").textContent = clock(data.project.duration) + " · 项目 " + id + " · 原始预测只读";
      const select = $("revision-select");
      select.replaceChildren();
      for (const r of data.revisions || [data.revision]) {
        const o = node("option", r.id + (r.parent ? " ← " + r.parent : " · 原始"));
        o.value = r.id;
        select.append(o);
      }
      select.value = data.revision.id;
      state.editingTime=false;
      const audio=$("audio"), src="/media/" + urlId(id) + "/audio";
      if(!sameRecording||audio.error||audio.getAttribute("src")!==src){
        state.mediaSeeks.clear(audio);
        audioRecovery.reset();
        audio.preload="metadata";
        audio.src=src;
      }
      $("playhead").max = data.project.duration;
      renderEdits();
      renderOutputs(sameRecording);
      if(sameRecording)seek(state.time,undefined,true);
      else drawTimeline();
      // The response includes the project head even when viewing an old
      // revision. Keep the sidebar current without a second bootstrap.
      const summary=state.projects.find(p=>p.id===id);
      if (summary) summary.current_revision=data.project.current_revision;
      renderProjects();
    } finally {
      if (serial === state.loadSerial) {
        state.loading = false;
        if (state.data) $("revision-select").value = revisionId();
        updateDraft();
      }
    }
    if (serial === state.loadSerial) offerSavedDraft();
    if(serial===state.loadSerial)pollJobs();
  }
  function safeMediaUrl(value) {
    if (!value) return null;
    try {
      const u = new URL(value, location.origin);
      return u.origin === location.origin && ["http:", "https:"].includes(u.protocol) ? u.href : null;
    } catch { return null; }
  }
  function renderOutputs(preservePosition = false) {
    const select = $("render-select");
    const completed = (state.data.renders || []).filter(r =>
      safeMediaUrl(r.video_url) && ["success", "succeeded", "completed", "complete", "done"].includes(String(r.status).toLowerCase()));
    const issues = state.data.renders.filter(r => r.status==="unavailable"||r.warning).length;
    $("outputs-status").textContent="共 "+state.data.renders.length+" 条记录 · "+completed.length+" 个可播放视频"+
      (issues?" · "+issues+" 条记录或文件需要检查":"")+" · 运行进度请查看后台任务。";
    if(state.compare){
      const updated=completed.find(r=>r.id===state.compare.id);
      if(!updated||updated.video_url!==state.compare.video_url){
        state.compare=null;
        const ref=$("compare-video");
        ref.pause();state.mediaSeeks.clear(ref);ref.removeAttribute("src");ref.load();
      }else state.compare=updated;
    }
    $("video-panel").hidden=!completed.length;
    $("video-empty").hidden=Boolean(completed.length);
    select.replaceChildren(node("option", completed.length ? "选择生成结果" : "尚无生成视频"));
    select.firstChild.value = "";
    for (const r of completed) {
      const o = node("option",outputDetails(r).option);
      o.value = r.id;
      select.append(o);
    }
    const matching = completed.filter(r => r.revision === revisionId());
    const r = completed.find(r=>r.id===state.selectedRender?.id) || matching[matching.length - 1] || completed[completed.length - 1];
    select.value = r ? r.id : "";
    if(!r||state.selectedRender?.id!==r.id||$("video").src!==safeMediaUrl(r.video_url))
      selectRender(select.value, preservePosition);
    else {
      state.selectedRender=r;
      renderDownloadLinks();
      updateVideoLabel();
      updateComparison();
    }
    const references=$("compare-render");
    references.replaceChildren(node("option","选择已有原版 / 参考视频"));references.firstChild.value="";
    for(const render of completed) {
      const option=node("option",outputDetails(render).option);
      option.value=render.id;references.append(option);
    }
    references.value=state.compare?.id||"";
    const history=$("output-history"),playable=new Set(completed);
    history.replaceChildren();
    if(!state.data.renders?.length)history.append(node("p","尚未生成视频。每次生成会固定其模型、修订和制作配置。","muted"));
    for(const output of [...(state.data.renders||[])].reverse()){
      const item=node("div",undefined,"output-row");
      if(output.status==="unavailable"){
        item.append(node("strong","记录不可用 · "+output.id),node("small",output.error,"danger"));
        history.append(item);
        continue;
      }
      const info=outputDetails(output);
      item.append(node("strong",info.kind+" · "+info.range),node("span",info.format),
        node("span",statusLabels[output.status]||output.status||"状态未知"));
      const stamp=output.created_at||output.created_utc, created=Date.parse(stamp);
      const local=Number.isFinite(created)&&/(?:Z|[+-]\d\d:\d\d)$/.test(stamp)
        ? new Date(created).toLocaleString("zh-CN",{hour12:false}) : stamp;
      item.append(node("small",[info.origin,"驱动 "+info.driver,output.id,local,
        info.requested?"请求区间 "+info.requested:null].filter(Boolean).join(" · ")));
      if(info.verification)item.append(node("small",info.verification,"verified-output"));
      if(playable.has(output)){
        const button=node("button","打开画面","quiet");
        button.setAttribute("aria-label","打开画面 · "+info.option);
        button.onclick=()=>{
          select.value=output.id;
          if(state.selectedRender?.id!==output.id)selectRender(output.id);
          $("video-panel").focus({preventScroll:true});
          $("video-panel").scrollIntoView({block:"start"});
        };
        item.append(button);
      }
      if(output.warning)item.append(node("small",output.warning,"danger"));
      if(output.error)item.append(node("small",String(output.error),"danger"));
      history.append(item);
    }
  }
  function selectRender(id, preservePosition = false) {
    state.selectedRender = (state.data.renders || []).find(r => r.id === id) || null;
    const r = state.selectedRender;
    const video = $("video");
    if (state.playback?.media === video) state.playback = null;
    state.lastPlayer="audio";
    video.pause();
    state.mediaSeeks.clear(video);
    // The first background result can arrive mid-edit. Its start is not
    // the user's requested song position, even if this is a short clip.
    state.deferredVideoSeek=Boolean(r && preservePosition);
    const src = r && safeMediaUrl(r.video_url);
    video.hidden = !src;
    $("video-stage").hidden = !src;
    if (src) video.src = src;
    else { video.removeAttribute("src"); video.load(); }
    renderDownloadLinks();
    updateVideoLabel();
    updateComparison();
  }
  // A disk check applies only to this visit to the selected output. Switching
  // away and back or refreshing the list invalidates any in-flight result.
  let verificationVisit=0;
  function resetVerification(render) {
    verificationVisit++;
    const button=$("verify-output"), status=$("file-integrity");
    button.hidden=status.hidden=!render||render.video_file!=="output.mp4";
    button.disabled=false;
    status.className="hint";
    status.textContent=button.hidden?"":"按需读取本机文件，与生成时记录的 SHA256 比对。大文件可能需要几秒。";
  }
  async function verifyFiles() {
    const render=state.selectedRender, button=$("verify-output"), status=$("file-integrity");
    if(!render||state.loading||button.disabled||button.hidden)return;
    const project=projectId(),visit=verificationVisit;
    const current=()=>visit===verificationVisit && render===state.selectedRender;
    button.disabled=true;
    status.className="hint";
    status.textContent="正在核对本机文件，可继续编辑…";
    try {
      const result=await api("/api/projects/"+urlId(project)+"/verify-output",{
        render_id:render.id, video_sha256:render.video_sha256, csv_sha256:render.csv_sha256
      });
      if(!current())return;
      const labels={match:"一致", mismatch:"与生成时不符", unrecorded:"缺少有效记录",
        changed:"核对期间发生变化", unavailable:"缺失、为空或无法读取"};
      if(result.project_id!==project||result.render_id!==render.id||
         ![result.video,result.csv].every(key=>Object.hasOwn(labels,key)))
        throw new Error("无法确认核对结果，请刷新输出列表后重试。");
      const matched=result.video==="match"&&result.csv==="match";
      status.className=matched?"hint verified-output":"hint danger";
      status.textContent="本次核对 · 视频"+labels[result.video]+"，逐帧 CSV "+labels[result.csv]+"。"+
        (matched?"两份文件的 SHA256 均与记录相同。":"请检查输出文件和生成记录，恢复后可重新核对。");
    } catch (error) {
      if(!current())return;
      status.className="hint danger";
      status.textContent="未能完成核对。"+error.message;
    } finally {
      if(current())button.disabled=false;
    }
  }
  function renderDownloadLinks() {
    const r=state.selectedRender;
    resetVerification(r);
    showOutputInfo();
    const links = $("download-links");
    links.replaceChildren();
    $("download-raw").replaceChildren();
    const origin=$("download-origin"),scope=$("download-scope");
    origin.hidden=scope.hidden=!r;
    origin.replaceChildren();
    scope.replaceChildren();
    if(r){
      const source=StudioWorkbenchState.outputSource(state.data.project,state.data.systems,state.sourceSystem,r);
      origin.classList.toggle("danger",Boolean(source.warning));
      if(source.warning)origin.textContent=source.warning;
      else if(source.same)origin.textContent="此视频与当前编辑器使用同一份原始预测。";
      else{
        const href=safeMediaUrl(source.url);
        if(href){
          const a=node("a","下载此视频的整曲原始预测（"+source.driver+"）");
          a.href=href;a.download="";
          origin.append(a);
        }
      }
      const frames=Number.isInteger(r.frames)&&r.frames>0?"（"+r.frames+" 帧）":"";
      scope.textContent="逐帧数值只覆盖所选视频"+frames+"。生效情绪和制作计划按整曲导出。"+
        (r.baseline_csv_url?"制作平滑基线保留人工修改前的数值。":"");
    }
    const downloads=StudioWorkbenchState.outputDownloads(state.data.systems,state.sourceSystem,r);
    for (const [index,[label, value]] of downloads.entries()) {
      const href = safeMediaUrl(value);
      if (href) {
        const a = node("a", label);
        a.href = href;
        a.setAttribute("download", "");
        (index===0?$("download-raw"):links).append(a);
      }
    }
  }
  function renderBounds(render,media) {
    const start=Number(render?.actual_start??render?.start??render?.settings?.start??0);
    const declared=render?.actual_end??render?.end??render?.settings?.end;
    const end=declared==null ? start+(Number.isFinite(media.duration)?media.duration:0) : Number(declared);
    return {start,end};
  }
  function comparisonRange() {
    if(!state.selectedRender||!state.compare)return null;
    const a=renderBounds(state.selectedRender,$("video")),b=renderBounds(state.compare,$("compare-video"));
    return {start:Math.max(a.start,b.start),end:Math.min(a.end,b.end),a,b};
  }
  function loopFitsComparison(media,start,end) {
    if(media!==$("video")||!state.comparing)return true;
    const range=comparisonRange();
    return range&&start>=range.start&&end<=range.end+1e-3;
  }
  function updateComparison() {
    const requested=$("compare-enabled").checked, main=$("video"), ref=$("compare-video");
    const range=comparisonRange();
    let reason="";
    if(!range) reason="请选择主视频和参考视频。";
    else if(state.selectedRender.id===state.compare.id) reason="两侧是同一视频，请更换参考视频。";
    else if(main.error||ref.error) reason="视频加载失败，请检查输出文件或更换视频。";
    else if(main.readyState<1||ref.readyState<1) reason="等两侧视频载入后即可确认重叠区间。";
    else if(!(range.end>range.start)) reason="两段视频没有重叠区间，请更换参考视频。";
    const active=requested&&!reason;
    $("comparison-panel").hidden=!requested;
    $("compare-status").textContent=reason||
      "共同歌曲时间 "+clock(range.start)+" – "+clock(range.end)+" · 同步播放时仅一侧有声";
    $("compare-play").disabled=!active;
    $("compare-sound").disabled=!active;
    if(!active)ref.pause();
    // A pending or invalid comparison must not mute the only playable stream.
    if(active&&!state.comparing)state.originalMuted=main.muted;
    if(active)main.muted=$("compare-sound").value==="reference";
    else if(state.comparing)main.muted=state.originalMuted;
    ref.muted=!active||$("compare-sound").value!=="reference";
    state.comparing=active;
    if(active)syncComparison(main.currentTime+videoOffset(),!main.paused);
    updateTransport();
  }
  function syncComparison(absolute,play=false) {
    if(!state.comparing||state.syncingMedia)return;
    const range=comparisonRange();if(!range||range.end<=range.start)return;
    state.syncingMedia=true;
    try {
      const time=Math.max(range.start,Math.min(range.end,absolute));
      const main=$("video"),ref=$("compare-video");
      // Paused scrubbing keeps the primary timeline free even when the
      // reference covers only a few seconds of a much longer song.
      const stop=play&&absolute>=range.end;
      if(play&&(time!==absolute||stop)){
        state.mediaSeeks.set(main,time-range.a.start);
        if(stop)main.pause();
        seek(time,"video");
      }
      const position=time-range.b.start;
      const drift=Math.abs(ref.currentTime-position);
      if(!play||stop) {
        ref.pause();
        if(drift>.0005)state.mediaSeeks.set(ref,position);
        return;
      }
      if(ref.playbackRate!==main.playbackRate)ref.playbackRate=main.playbackRate;
      if(ref.paused||(!ref.seeking&&drift>.09))state.mediaSeeks.set(ref,position);
      if(ref.paused){
        const clip=state.compare,primary=state.selectedRender;
        ref.play().catch(error=>{
          if(error.name==="AbortError"||!state.comparing||clip!==state.compare||primary!==state.selectedRender)return;
          $("compare-enabled").checked=false;
          updateComparison();
          notice("参考视频未能播放，已退出对照。请检查生成结果。",true);
        });
      }
    } finally {state.syncingMedia=false;}
  }
  function viewRange() {
    const duration=state.data?.project.duration||1;
    const start=Math.max(0,Math.min(duration,state.viewport.start||0));
    const end=Math.max(start+.001,Math.min(duration,state.viewport.end??duration));
    return {start,end,span:end-start};
  }
  const viewX=(time,left,right)=>{const range=viewRange();return left+(time-range.start)/range.span*(right-left);};
  function updateViewportLabel() {
    const range=viewRange();
    $("view-start").value=range.start.toFixed(3);$("view-end").value=range.end.toFixed(3);
    $("viewport-state").textContent=clock(range.start)+" — "+clock(range.end);
    $("timeline").dataset.viewStart=range.start;$("timeline").dataset.viewEnd=range.end;
  }
  function setViewport(start,end,redraw = true) {
    if(!state.data||state.drag)return;
    const duration=state.data.project.duration;
    if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start)throw new Error("视图终点必须大于起点。");
    const span=Math.min(duration,Math.max(Math.min(.1,duration),end-start));
    start=Math.max(0,Math.min(duration-span,start));
    state.viewport={start,end:start+span};updateViewportLabel();
    if(redraw)drawTimeline();
  }
  function zoomViewport(factor) {
    const range=viewRange(),center=state.time>=range.start&&state.time<=range.end?state.time:(range.start+range.end)/2;
    setViewport(center-range.span/factor/2,center+range.span/factor/2);
  }
  function locateEdit() {
    const edit=visibleEdits().find(e=>e.id===state.editingId);
    if(!edit)throw new Error("请先在修改记录中选择一条修改，再定位它的影响范围。");
    const start=((edit.time_us??edit.start_us)-(edit.transition_in_us||0))/1e6;
    const end=((edit.time_us??edit.end_us)+(edit.transition_out_us||0))/1e6;
    // A viewport change needs both the chart and the playhead in one paint.
    const margin=Math.max(.2,(end-start)*.15);setViewport(start-margin,end+margin,false);
    seek((edit.time_us??edit.start_us)/1e6, null, true);
  }
  function populateFields() {
    const emotion = $("edit-layer").value === "emotion";
    $("edit-field").replaceChildren();
    for (const field of Object.keys(fieldLabels).filter(f =>
      emotion ? ["valence", "arousal"].includes(f) : !["valence", "arousal"].includes(f))) {
      const o = node("option", fieldLabels[field]);
      o.value = field;
      $("edit-field").append(o);
    }
    updateFieldHint();
  }
  function updateFieldHint() {
    const field = $("edit-field").value, range = fieldRanges[field];
    $("field-hint").textContent = "目标值范围 " + range[0] + "～" + range[1] +
      "；偏移不得使结果越界。" + (field === "trail_length" ? "单位为帧，30 帧约 1 秒。" : "");
  }
  function updateOperation() {
    const point = $("edit-operation").value === "point_target";
    $("end-label").hidden = point; $("edit-end").required = !point;
    $("start-label").textContent = point ? "目标时间（秒）" : "开始时间（秒）";
  }
  function cancelEditing(redraw=true) {
    if (state.tx) cancelAdjustment();
    state.editingId = null;
    $("edit-interpolation").value = "smootherstep";
    $("apply-edit").textContent = "添加修改";
    $("cancel-edit").hidden = true;
    if(redraw)drawTimeline();
  }
  function fillEditForm(edit) {
    $("edit-layer").value = edit.layer; populateFields();
    $("edit-field").value = edit.field; updateFieldHint();
    $("edit-operation").value = edit.operation; updateOperation();
    $("edit-start").value = (edit.time_us ?? edit.start_us) / 1e6;
    $("edit-end").value = (edit.end_us ?? edit.time_us) / 1e6;
    $("edit-value").value = edit.value;
    $("edit-in").value = (edit.transition_in_us || 0) / 1e6;
    $("edit-out").value = (edit.transition_out_us || 0) / 1e6;
    $("edit-note").value = edit.note || "";
    $("edit-interpolation").value = edit.interpolation || "linear";
  }
  function editRecord(edit, focus = true) {
    activateInspector(edit.layer);
    state.editingId = edit.id;
    fillEditForm(edit);
    $("apply-edit").textContent = "确认调整";
    $("cancel-edit").hidden = false;
    if (focus) $("edit-value").focus();
    drawTimeline();
  }
  function renderEdits() {
    const list = $("edits-list");
    list.replaceChildren();
    if (!state.edits.length) list.append(node("p", "没有人工修改，保留模型原始预测。", "muted"));
    for (const edit of state.edits) {
      const row = node("div", undefined, "edit-item" + (edit.enabled === false ? " off" : ""));
      const enabled = document.createElement("input");
      enabled.type = "checkbox";
      enabled.checked = edit.enabled !== false;
      enabled.setAttribute("aria-label", "启用修改 " + edit.id);
      enabled.onchange = run(async () => {
        if (pending()) {
          enabled.checked = !enabled.checked;
          throw new Error("请先确认或取消当前调整，再启用 / 禁用记录。");
        }
        const next = clone(state.edits);
        next.find(e => e.id === edit.id).enabled = enabled.checked;
        try { await applyDraft(next); }
        catch (e) { enabled.checked = !enabled.checked; throw e; }
      });
      row.append(enabled);
      const description = node("div", undefined, "edit-description");
      description.append(node("strong", (fieldLabels[edit.field] || edit.field) + " · " +
        (operations[edit.operation] || edit.operation) + " → " + edit.value));
      const start = (edit.time_us ?? edit.start_us) / 1e6;
      const end = edit.operation === "point_target" ? null : edit.end_us / 1e6;
      description.append(node("p", clock(start) + (end === null ? "" : " — " + clock(end)) +
        " · 进入 " + (edit.transition_in_us || 0) / 1e6 + "s / 退出 " + (edit.transition_out_us || 0) / 1e6 + "s"));
      if (edit.note) description.append(node("p", edit.note));
      row.append(description);
      const modify = node("button", "编辑", "quiet");
      modify.onclick = run(async () => {
        if (state.loading || state.busy) return;
        await finishPending(); editRecord(edit);
        if (edit.layer === "visual") requestVisualPlan();
      });
      row.append(modify);
      const remove = node("button", "删除", "quiet danger");
      remove.onclick = run(async () => {
        if (pending()) throw new Error("请先确认或取消当前调整，再删除记录。");
        await applyDraft(state.edits.filter(e => e.id !== edit.id));
        if (state.editingId === edit.id) cancelEditing();
      });
      row.append(remove);
      list.append(row);
    }
  }
  async function applyDraft(edits, historyAction = "edit", smoothing = state.smoothing,motion=state.motion,expectedStorage=null) {
    if (!state.data) throw new Error("请先选择项目。");
    if (state.loading || state.busy) throw new Error("正在载入或校验，请稍后重试。");
    const previous = clone(state.edits), next = clone(edits), serial = state.loadSerial;
    const previousSmoothing=clone(state.smoothing);
    const previousMotion=clone(state.motion);
    let accepted=false;
    state.smoothing=clone(smoothing);
    state.motion=clone(motion);
    state.busy = true;
    updateDraft();
    try {
      const context = {project:projectId(),revision:revisionId(),loadSerial:serial,
        id:"history-"+crypto.randomUUID(),smoothing:clone(state.smoothing)};
      const unchangedNumeric=JSON.stringify(previous)===JSON.stringify(next)&&JSON.stringify(previousSmoothing)===JSON.stringify(state.smoothing);
      const plan = unchangedNumeric?null:await candidatePlanFor(next, context,"confirmed");
      if (!transactionContext(context)) throw new Error("项目已切换，此次草稿操作未应用。");
      const preview = await api(projectRoute() + "/preview", { base_revision: revisionId(), edits: next },
        undefined, "motion");
      if (state.loading || serial !== state.loadSerial) throw new Error("项目已切换，此次草稿操作未应用。");
      if(expectedStorage&&localStorage.getItem(expectedStorage.key)!==expectedStorage.value)
        throw new Error("本地草稿已由其他页面更新，本次恢复未应用。请重新打开此项目后恢复最新草稿。");
      // Compute before committing history or accepted edits: a failed preview
      // must leave the previous accepted draft intact.
      const nextPreview=localEmotion(next);
      const visual = plan && checkedVisualPreview(plan, next);
      if (JSON.stringify(previous) !== JSON.stringify(next) ||
          JSON.stringify(previousSmoothing)!==JSON.stringify(state.smoothing)||
          JSON.stringify(previousMotion)!==JSON.stringify(state.motion)) {
        if (historyAction === "undo") {
          state.undoStack.pop();
          pushHistory(state.redoStack, previous,previousSmoothing,previousMotion);
        } else if (historyAction === "redo") {
          state.redoStack.pop();
          pushHistory(state.undoStack, previous,previousSmoothing,previousMotion);
        } else {
          pushHistory(state.undoStack, previous,previousSmoothing,previousMotion);
          state.redoStack = [];
        }
      }
      const oldEmotion = emotionSignature(state.edits);
      state.edits = next;
      state.preview = state.confirmedPreview = nextPreview;
      if(preview.motion)adoptMotionPlan(preview.motion,next,state.motion);
      else scheduleMotionPlan(next,state.motion);
      if (plan) adoptVisualPlan(plan, next, visual);
      else if (oldEmotion !== emotionSignature(next) ||
        JSON.stringify(previousSmoothing)!==JSON.stringify(state.smoothing)) invalidateVisualPlan();
      accepted=true;
      if (state.editingId && !state.edits.some(e => e.id === state.editingId)) cancelEditing();
      const persisted=persistDraft();
      renderEdits();
      renderMotionEdits();fillMotionForm();
      drawTimeline();
      return persisted;
    } finally {
      if(!accepted){state.smoothing=previousSmoothing;state.motion=previousMotion;}
      $("smoothing-enabled").checked=state.smoothing.enabled;
      $("smoothing-window").value=state.smoothing.window_seconds;
      state.busy = false;
      updateDraft();
    }
  }
  async function stepHistory(direction) {
    if (!state.data || state.loading || state.busy || state.drag) return;
    if (state.tx?.error) cancelAdjustment();
    if(state.motionTx?.error)cancelMotion();
    await finishPending();
    const stack = direction === "undo" ? state.undoStack : state.redoStack;
    if (!stack.length) return;
    const snapshot=stack[stack.length-1];
    await applyDraft(snapshot.edits,direction,snapshot.smoothing,snapshot.motion||defaultMotion());
    // Keep an existing selection tied to the accepted history state. Leaving the
    // old form in "add" mode could turn the next adjustment into a duplicate edit.
    const selected=state.edits.find(edit=>edit.id===state.editingId);
    if(selected)fillEditForm(selected);
    else cancelEditing();
    notice(direction === "undo" ? "已撤销上一步草稿修改。" : "已重做草稿修改。");
  }
  function getEdit() {
    const operation = $("edit-operation").value;
    const seconds = id => Math.round(Number($(id).value) * 1e6);
    const edit = {
      id: state.tx?.editId || state.editingId || ("edit-" + crypto.randomUUID()),
      layer: $("edit-layer").value, field: $("edit-field").value, operation,
      value: Number($("edit-value").value),
      transition_in_us: seconds("edit-in"), transition_out_us: seconds("edit-out"),
      enabled: (state.tx?.base || state.edits).find(e => e.id === (state.tx?.editId || state.editingId))?.enabled !== false,
      note: $("edit-note").value.trim(), interpolation: $("edit-interpolation").value
    };
    if (operation === "point_target") edit.time_us = seconds("edit-start");
    else { edit.start_us = seconds("edit-start"); edit.end_us = seconds("edit-end"); }
    return edit;
  }
  function trackCursor(canvas,width,ready,inset=52) {
    const marker=canvas.nextElementSibling;
    if (!ready) {
      marker.hidden=true;
      state.markers.delete(canvas.id);
      return;
    }
    const whole=canvas.id==="overview", left=whole?10:inset, right=width-(whole?10:15);
    const track={marker,whole,left,right,scale:canvas.clientWidth/width};
    state.markers.set(canvas.id,track);
    moveMarker(track);
  }
  function moveMarker({marker,whole,left,right,scale}) {
    const x=whole ? left+state.time/(state.data.project.duration||1)*(right-left) :
      viewX(state.time,left,right);
    marker.hidden=x<left||x>right;
    if (!marker.hidden) marker.style.transform="translateX("+(x*scale)+"px)";
  }
  function drawPosition() {
    updateTransport();
    for (const track of state.markers.values()) moveMarker(track);
    if (state.preview?.times?.length) readEmotion(state.preview);
    if (state.markers.has("motion-timeline")) readMotion(state.motionPreview);
    drawAcoustic(true);
    drawLegacyReference(true);
  }
  function seek(time, source, repaint=false) {
    const duration = state.data ? state.data.project.duration : 0;
    state.time = Math.min(duration, Math.max(0, Number(time) || 0));
    if(!source || !state.editingTime) $("playhead").value = state.time.toFixed(3);
    $("clock").textContent = clock(state.time);
    if (!source) {
      // A pause event may still be queued when a new editor command arrives.
      if (state.playback?.media.paused) state.playback = null;
      // Metadata may arrive after an explicit whole-song seek. Keep that request
      // authoritative instead of adopting the newly loaded clip's start time.
      state.deferredVideoSeek=Boolean(state.selectedRender&&$("video").readyState<1);
      const video=$("video");
      if(!video.paused && state.selectedRender && Number.isFinite(video.duration) &&
         (state.time<videoOffset() || state.time>videoOffset()+video.duration)){
        state.playback=null;
        video.pause();$("compare-video").pause();
      }
    }
    // Both native play buttons should start at the editor position. Align the
    // idle side at an explicit seek or stop, never on every playback frame.
    if (!source || $(source).paused) {
      if(source!=="audio"){
        const audio=$("audio");
        if(Number.isFinite(audio.duration))state.mediaSeeks.set(audio,state.time);
        else if(audioRecovery.reloading()&&!audio.error){
          // A second seek can arrive before a recovered decoder has metadata.
          // Replace its pending start rather than returning to the failed spot.
          state.mediaSeeks.clear(audio);
          audio.currentTime=state.time;
        }
      }
      if(source!=="video" && state.selectedRender) {
        if($("video").readyState<1) state.deferredVideoSeek=true;
        else state.mediaSeeks.set($("video"),state.time-videoOffset());
      }
    }
    if(state.comparing&&source!=="audio")syncComparison(state.time,!$("video").paused);
    if (repaint) drawTimeline(); else drawPosition();
  }
  function sampleAt(times,target){
    let lo=0,hi=times.length;while(lo<hi){const mid=(lo+hi)>>1;if(times[mid]<=target)lo=mid+1;else hi=mid;}
    return Math.max(0,lo-1);
  }
  function channelValues(object,key,channel){
    let cache=state.seriesCache.get(object);if(!cache){cache=new Map();state.seriesCache.set(object,cache);}
    const id=key+":"+channel;if(!cache.has(id))cache.set(id,(object[key]||[]).map(row=>row[channel]));
    return cache.get(id);
  }
  function fitPlot(id,height){
    const canvas=$(id),ctx=canvas.getContext("2d"),width=Math.max(280,canvas.clientWidth),dpr=window.devicePixelRatio||1;
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
    ctx.font="11px sans-serif";return {canvas,ctx,width,height};
  }
  function drawOverview(){
    const {canvas,ctx,width}=fitPlot("overview",58),t=state.preview;
    trackCursor(canvas,width,state.data&&t?.times?.length);
    if(!state.data||!t?.times?.length)return;
    const total=state.data.project.duration||1,left=10,right=width-10;
    for(const [channel,color] of [[0,"#78e0ca"],[1,"#82b8ff"]]){
      const values=channelValues(t,"effective",channel);
      let cache=state.drawCache.get(t.times);if(!cache){cache=new Map();state.drawCache.set(t.times,cache);}
      const key="overview:"+channel+":"+width;
      if(!cache.has(key))cache.set(key,StudioTimeline.plotIndices(t.times,values,right-left));
      const indices=cache.get(key);
      ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();let started=false;
      for(const i of indices){const value=values[i];if(!Number.isFinite(value)){started=false;continue;}
        const x=left+t.times[i]/total*(right-left),y=29-value*19;
        if(!started){ctx.moveTo(x,y);started=true;}else ctx.lineTo(x,y);}
      ctx.stroke();
    }
    const range=viewRange(),a=left+range.start/total*(right-left),b=left+range.end/total*(right-left);
    ctx.fillStyle="#78e0ca20";ctx.fillRect(a,2,b-a,54);ctx.strokeStyle="#78e0ca";ctx.strokeRect(a,2,b-a,54);
    const ab=state.showAB&&auditionRange();
    if(ab){
      const from=left+ab.start/total*(right-left),to=left+ab.end/total*(right-left);
      ctx.fillStyle="#ffd393";ctx.fillRect(from,4,Math.max(1,to-from),3);
      ctx.fillRect(from,4,1,12);ctx.fillRect(to,4,1,12);
    }
    ctx.fillStyle="#a3b2c9";ctx.fillText("整曲概览 · 拖动选择范围",14,54);
  }
  function acousticTimes(acoustic){
    if(acoustic?.times_seconds)return acoustic.times_seconds;
    const native=acoustic?.times_us;if(!native)return native;
    // Raw measurements are immutable; a newly loaded array gets a new cache.
    let cache=state.seriesCache.get(native);if(!cache){cache=new Map();state.seriesCache.set(native,cache);}
    if(!cache.has("acoustic-seconds"))cache.set("acoustic-seconds",native.map(t=>t/1e6));
    return cache.get("acoustic-seconds");
  }
  function acousticExtent(values){
    let cache=state.seriesCache.get(values);if(!cache){cache=new Map();state.seriesCache.set(values,cache);}
    if(!cache.has("acoustic-extent")){
      let low=Infinity,high=-Infinity;
      for(const value of values)if(Number.isFinite(value)){low=Math.min(low,value);high=Math.max(high,value);}
      cache.set("acoustic-extent",{low,high});
    }
    return cache.get("acoustic-extent");
  }
  function drawAcoustic(readOnly=false){
    const acoustic=state.data?.timeline?.acoustic,times=acousticTimes(acoustic);
    if(!times?.length){$("acoustic-readout").textContent="当前项目没有独立声学测量；不从情绪数值推算。";
      if(readOnly===true||!$("acoustic-timeline").closest("details").open)return;
      const {ctx}=fitPlot("acoustic-timeline",180);
      ctx.fillStyle="#a3b2c9";ctx.fillText("暂无独立声学数据",12,40);return;}
    const index=sampleAt(times,state.time),fmt=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):"—";
    $("acoustic-readout").textContent="声学测量：RMS "+fmt(acoustic.rms_amplitude?.[index],4)+
      " · "+fmt(acoustic.rms_dbfs?.[index],1)+" dBFS · 频谱重心 "+fmt(acoustic.spectral_centroid_hz?.[index],0)+" Hz";
    if(readOnly===true||!$("acoustic-timeline").closest("details").open)return;
    const {ctx,width}=fitPlot("acoustic-timeline",180);
    for(const [row,key,label,color] of [[0,"rms_dbfs","声学强度 · dBFS","#e8bc7d"],[1,"spectral_centroid_hz","频谱重心 · Hz","#7aa8de"]]){
      const values=acoustic[key];if(!Array.isArray(values)||values.length!==times.length)continue;
      let {low,high}=acousticExtent(values);if(!Number.isFinite(low))continue;
      if(high-low<1e-6)high=low+1;
      const top=22+row*88,bottom=top+55,left=58,right=width-15;
      ctx.fillStyle="#a3b2c9";ctx.fillText(label,left,top-7);ctx.fillText(high.toFixed(0),3,top+4);ctx.fillText(low.toFixed(0),3,bottom);
      ctx.strokeStyle=color;ctx.lineWidth=1.2;ctx.beginPath();let started=false;
      for(const i of drawingIndices(times,values,values,right-left,"acoustic",key)){
        const v=values[i];if(!Number.isFinite(v)){started=false;continue;}
        const x=viewX(times[i],left,right),y=bottom-(v-low)/(high-low)*(bottom-top);
        if(x<left||x>right)continue;if(!started){ctx.moveTo(x,y);started=true;}else ctx.lineTo(x,y);}
      ctx.stroke();
    }
  }
  function drawLegacyReference(readOnly=false){
    if(!$("legacy-reference-details").open)return;
    const data=state.data?.timeline?.legacy_reference;
    const {ctx,width}=readOnly===true ? {} : fitPlot("legacy-reference",255);
    if(ctx)ctx.fillStyle="#a3b2c9";
    if(!data?.times_us?.length||!data.values?.length){
      if(ctx)ctx.fillText("本作品没有旧模型附加维度记录。",12,40);
      $("legacy-reference-values").textContent="暂无历史参考；不填充或推算。";return;}
    const times=acousticTimes(data),index=sampleAt(times,state.time),fields=data.fields||[];
    const names={energy:"旧模型能量估计",tension:"旧模型紧张度估计（未独立验证）",brightness:"旧模型明亮度估计"};
    if(ctx)$("legacy-reference-note").textContent=(data.source_note||"保留原 V2 模型估计。")+" 仅为历史参考，不作为新 V3 情绪真值或声学测量；紧张度未独立验证，不参与当前作品控制。";
    const readout=[];
    ["energy","tension","brightness"].forEach((field,row)=>{
      const column=fields.indexOf(field);if(column<0)return;
      const value=data.values[index]?.[column];
      readout.push(names[field]+" "+(Number.isFinite(value)?value.toFixed(3):"—"));
      if(!ctx)return;
      const values=channelValues(data,"values",column),top=22+row*82,bottom=top+52,left=58,right=width-15;
      ctx.fillStyle="#a3b2c9";ctx.fillText(names[field],left,top-7);ctx.fillText("1",10,top+4);ctx.fillText("−1",4,bottom);
      ctx.strokeStyle=["#e8bc7d","#bc9bd9","#7aa8de"][row];ctx.lineWidth=1;ctx.beginPath();let started=false,priorY=0;
      for(const i of drawingIndices(times,values,values,right-left,"legacy-reference",field)){
        const value=values[i];if(!Number.isFinite(value)){started=false;continue;}
        const x=viewX(times[i],left,right),y=bottom-(value+1)/2*(bottom-top);if(x<left||x>right)continue;
        if(!started){ctx.moveTo(x,y);started=true;}else{ctx.lineTo(x,priorY);ctx.lineTo(x,y);}priorY=y;
      }
      ctx.stroke();
    });
    $("legacy-reference-values").textContent=clock(state.time)+" · "+readout.join(" · ");
  }
  function drawReferencePlots(){
    drawAcoustic();
    drawLegacyReference();
    const timeline=state.data?.timeline, acoustic=timeline?.acoustic, legacy=timeline?.legacy_reference;
    const count=acousticTimes(acoustic)?.length;
    const charts=[
      ["acoustic-timeline",count&&(acoustic.rms_dbfs?.length===count||acoustic.spectral_centroid_hz?.length===count)],
      ["legacy-reference",legacy?.times_us?.length&&legacy.values?.length===legacy.times_us.length]
    ];
    for(const [id,available] of charts){
      const canvas=$(id),ready=Boolean(available&&canvas.closest("details").open);
      canvas.dataset.ready=String(ready);
      trackCursor(canvas,Math.max(280,canvas.clientWidth),ready,58);
    }
  }
  function auditionRange(){
    const a=$("loop-a").value,b=$("loop-b").value;
    const start=Number(a),end=Number(b);
    return a!==""&&b!==""&&Number.isFinite(start)&&Number.isFinite(end)&&
      start>=0&&start<end&&end<=state.data.project.duration?{start,end}:null;
  }
  function enforceLoop(media,offset=0){
    if(!$("loop-enabled").checked||media.paused)return false;
    const range=auditionRange();
    if(!range){
      $("loop-enabled").checked=false;notice("循环区间必须位于歌曲内且 B 点晚于 A 点。",true);return false;}
    const {start,end}=range;
    if(!loopFitsComparison(media,start,end)){
      $("loop-enabled").checked=false;notice("A/B 区间超出了两个视频的共同范围，已停止循环。",true);return false;}
    if(start<offset||end>offset+media.duration+1e-3){$("loop-enabled").checked=false;notice("当前视频片段不覆盖整个 A/B 区间，请切换至音频或更长视频。",true);return false;}
    if(media.currentTime+offset>=end){state.mediaSeeks.set(media,start-offset);seek(start,media===$("audio")?"audio":"video");return true;}
    return false;
  }
  function drawTimeline() {
    updateTransport();
    drawMotion();
    drawWaveform();
    drawVisual();
    drawOverview();
    drawReferencePlots();
    const canvas = $("timeline"), ctx = canvas.getContext("2d");
    const w = Math.max(280, canvas.clientWidth), h = 310, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr); canvas.height = h * dpr;
    ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);
    const t = state.preview;
    $("baseline-legend").hidden=!state.smoothing.enabled||!t?.baseline;
    state.plotGeometry = []; state.handles = [];
    trackCursor(canvas,w,t?.times?.length);
    if (!t || !t.times || !t.times.length) {
      ctx.fillStyle = "#a3b2c9"; ctx.font = "13px sans-serif";
      ctx.fillText("分析完成后，这里将显示真实预测曲线。", 20, 70);
      return;
    }
    const duration = state.data.project.duration || t.times[t.times.length - 1] || 1;
    const left = 52, right = w - 15, plotWidth = right - left;
    const range = viewRange();
    ctx.font = "11px sans-serif";
    const ticks = StudioTimeline.timeTicks(range.start, range.end, left, right, clock,
      text => ctx.measureText(text).width);
    const comparisons=comparisonCurves();
    $("display-legend").hidden=!state.displayWindow;
    if(state.displayWindow&&!state.displayReference){
      const source=state.data.timeline;
      state.displayReference=StudioTimeline.emotionPreview(source.source_raw,source.source_times_us||source.step_us,durationUs(),[],
        {enabled:true,window_seconds:state.displayWindow},source.step_us||null,Boolean(source.source_hold_last_to_end||source.hold_last_to_end));
    }
    for (let channel = 0; channel < 2; channel++) {
      const top = 22 + channel * 145, bottom = top + 105;
      let low = Infinity, high = -Infinity;
      for (const series of [t.raw, t.effective,...(state.smoothing.enabled&&t.baseline?[t.baseline]:[]),
        ...comparisons.map(item=>item.preview.raw)]) {
        if (!series) continue;
        const extent = state.extentFor(series, channel);
        low = Math.min(low, extent.low); high = Math.max(high, extent.high);
      }
      for (const edit of visibleEdits().filter(e => e.enabled !== false && e.layer === "emotion" &&
        e.operation === "point_target" && e.field === (channel === 0 ? "valence" : "arousal"))) {
        low = Math.min(low, edit.value); high = Math.max(high, edit.value);
      }
      if (!Number.isFinite(low)) { low = -1; high = 1; }
      const span = Math.max(.1, high - low), mid = (low + high) / 2;
      low = Math.max(-1, mid - span * .65); high = Math.min(1, mid + span * .65);
      if (high - low < .01) high = low + .1;
      if(state.axisLocked&&state.axisCache[channel])({low,high}=state.axisCache[channel]);
      else state.axisCache[channel]={low,high};
      if (state.drag && state.drag.channel === channel) {
        low = state.drag.geometry.low; high = state.drag.geometry.high;
      }
      const y = v => bottom - (v - low) / (high - low) * (bottom - top);
      state.plotGeometry[channel] = {left, right, top, bottom, low, high, duration,view:viewRange()};
      shadeImpact(ctx, "emotion", channel === 0 ? "valence" : "arousal", left, right, top, bottom, duration);
      ctx.font = "11px sans-serif"; ctx.fillStyle = "#d9e4f6";
      ctx.fillText(channel === 0 ? "Valence · 效价" : "Arousal · 唤醒度", left, top - 8);
      ctx.lineWidth = 1;
      for (let n = 0; n < 3; n++) {
        const value = low + (high - low) * n / 2, py = y(value);
        ctx.strokeStyle = "#2b3a50"; ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(right, py); ctx.stroke();
        ctx.fillStyle = "#a3b2c9"; ctx.fillText(value.toFixed(2), 4, py + 4);
      }
      const indices = drawingIndices(t.times, channelValues(t,"raw",channel),
        channelValues(t,"effective",channel), plotWidth, "emotion",
        channel === 0 ? "valence" : "arousal",
        state.smoothing.enabled&&t.baseline?channelValues(t,"baseline",channel):null);
      ctx.save();ctx.beginPath();ctx.rect(left,top,plotWidth,bottom-top);ctx.clip();
      const seriesStyles=[["raw","#90a3bf",1.5]];
      if(state.smoothing.enabled&&t.baseline)seriesStyles.push(["baseline","#b39ccd",1]);
      seriesStyles.push(["effective","#78e0ca",2]);
      for (const [key, color, width] of seriesStyles) {
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(key === "raw" ? [4, 3] : key==="baseline"?[2,5]:[]);
        ctx.beginPath(); let started = false;
        for (const i of indices) {
          const value = t[key]?.[i]?.[channel];
          if (!Number.isFinite(value)) {started=false;continue;}
          const px = viewX(t.times[i],left,right);
          if (!started) { ctx.moveTo(px, y(value)); started = true; }
          else ctx.lineTo(px, y(value));
        }
        ctx.stroke(); ctx.setLineDash([]);
      }
      const comparisonColors=["#e7a4ff","#ffb577","#79b6ff"];
      comparisons.forEach((item,index)=>{
        const p=item.preview,values=channelValues(p,"raw",channel);
        const points=drawingIndices(p.times,values,values,plotWidth,"comparison",item.id+":"+channel);
        ctx.strokeStyle=comparisonColors[index%comparisonColors.length];ctx.lineWidth=1.1;ctx.setLineDash([2,4]);ctx.beginPath();let started=false;
        for(const i of points){const value=values[i];if(!Number.isFinite(value)){started=false;continue;}
          const x=viewX(p.times[i],left,right);if(!started){ctx.moveTo(x,y(value));started=true;}else ctx.lineTo(x,y(value));}
        ctx.stroke();ctx.setLineDash([]);
      });
      if(state.displayWindow&&state.displayReference){
        const p=state.displayReference,values=channelValues(p,"baseline",channel);
        const points=drawingIndices(p.times,values,values,plotWidth,"display-reference",String(channel));
        ctx.strokeStyle="#f0c77c";ctx.lineWidth=1;ctx.setLineDash([6,3,1,3]);ctx.beginPath();let started=false;
        for(const i of points){const value=values[i];if(!Number.isFinite(value)){started=false;continue;}
          const x=viewX(p.times[i],left,right);if(!started){ctx.moveTo(x,y(value));started=true;}else ctx.lineTo(x,y(value));}
        ctx.stroke();ctx.setLineDash([]);
      }
      for (let edit of visibleEdits().filter(e => e.enabled !== false && e.layer === "emotion" &&
        e.field === (channel === 0 ? "valence" : "arousal"))) {
        const x = viewX((edit.time_us ?? edit.start_us)/1e6,left,right);
        if(x<left||x>right)continue;
        if (edit.operation === "point_target") {
          const py = y(edit.value), selected = edit.id === state.editingId;
          ctx.fillStyle = selected ? "#ffffff" : "#ffd393"; ctx.strokeStyle = "#c79745"; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(x, py, selected ? 7 : 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          if(py>=top&&py<=bottom)state.handles.push({editId:edit.id, x, y:py, channel});
        } else {
          ctx.fillStyle = "#ffd393"; ctx.beginPath(); ctx.arc(x, top + 3, 3, 0, Math.PI * 2); ctx.fill();
        }
      }
      ctx.restore();
      ctx.fillStyle = "#a3b2c9";
      for (const tick of ticks) {
        ctx.fillRect(Math.round(tick.x), bottom + 1, 1, 4);
        ctx.fillText(tick.text, tick.labelX, bottom + 17);
      }
    }
    readEmotion(t);
  }
  function readEmotion(t) {
    // Use the native song clock, not the preceding point of a decimated plot.
    const timeUs=Math.round(state.time*1e6);
    const point = StudioTimeline.emotionAt(t, timeUs);
    showSamplePosition(StudioTimeline.nativePosition(t,timeUs));
    const sample = point ? -1 : sampleAt(t.times, state.time);
    const raw = point?.raw ?? t.raw?.[sample], effective = point?.effective ?? t.effective?.[sample];
    const baseline = point?.baseline ?? t.baseline?.[sample];
    const fmt = v => Number.isFinite(v) ? v.toFixed(3) : "—";
    const position = point ? clock(state.time) : "只读采样 " + clock(t.times[sample]);
    $("value-time").textContent = position;
    for (const [c,name] of ["V","A"].entries()) {
      $("value-"+name).textContent = name + " " + fmt(effective?.[c]);
      $("source-"+name).textContent = "原始 " + fmt(raw?.[c]) +
        (t.smoothing?.enabled && baseline ? " · 制作基线 " + fmt(baseline[c]) : "");
    }
  }
  function showSamplePosition(position){
    const prev=$("sample-previous"),next=$("sample-next"),label=$("sample-position");
    prev.disabled=position?.previous==null;
    next.disabled=position?.next==null;
    let text="原始时钟不可用";
    if(position){
      const {index,count,time,gap,exact}=position;
      if(gap)text=time===null?"首个采样点之前":"原始采样间断";
      else {
        const seconds=(time/1e6).toFixed(time%1000?6:3);
        text=(exact?"原始采样点 ":"沿用采样点 ")+(index+1)+" / "+count+" · "+seconds+" 秒";
      }
    }
    if(label.textContent!==text)label.textContent=text;
  }
  function stepSample(direction){
    if(!state.data||state.loading||state.busy||state.drag)return;
    const position=StudioTimeline.nativePosition(state.preview,Math.round(state.time*1e6));
    const target=direction<0?position?.previous:position?.next;
    if(target==null)return;
    state.playback=null;
    stopPlaybackFrame();
    for(const id of ["audio","video","compare-video"])$(id).pause();
    const time=target/1e6, range=viewRange();
    const outside=time<range.start||time>range.end;
    if(outside)setViewport(time-range.span/2,time+range.span/2,false);
    seek(time,undefined,outside);
  }
  let paintedWaveform;
  function drawWaveform() {
    const canvas = $("waveform"), ctx = canvas.getContext("2d");
    const w = Math.max(280, canvas.clientWidth), h = 76, dpr = window.devicePixelRatio || 1;
    const data = state.data?.timeline?.waveform || state.preview?.waveform;
    const {start,end}=viewRange(), duration=state.data?.project.duration;
    trackCursor(canvas,w,data?.times?.length&&data.peaks?.length);
    // The project replaces this read-only waveform on reload. Edits and
    // display smoothing affect the other canvases, never the original PCM.
    const last=paintedWaveform;
    if(last&&last.data===data&&last.w===w&&last.dpr===dpr&&last.duration===duration&&
        last.start===start&&last.end===end)return;
    paintedWaveform=null;
    canvas.width = Math.round(w*dpr); canvas.height = h*dpr;
    ctx.scale(dpr,dpr); ctx.clearRect(0,0,w,h);
    ctx.font = "11px sans-serif"; ctx.fillStyle = "#a3b2c9";
    if (!data || !data.times?.length || !data.peaks?.length) {
      ctx.fillText("暂无音频波形数据，仍可使用音频播放器和下方曲线。", 12, 40);
      return;
    }
    const left = 52, right = w-15;
    ctx.strokeStyle = "#2b3a50"; ctx.beginPath(); ctx.moveTo(left,38); ctx.lineTo(right,38); ctx.stroke();
    const peaks=StudioTimeline.waveformPeaks(data.times,data.peaks,start,end,right-left,duration);
    ctx.fillStyle="#6389a2";
    for(let x=0; x<peaks.length;){
      const value=peaks[x],first=x++;
      while(x<peaks.length&&peaks[x]===value)x++;
      if(value>0)ctx.fillRect(left+first,38-value*29,x-first,value*58);
    }
    ctx.fillStyle="#a3b2c9"; ctx.fillText("峰值",4,42);
    paintedWaveform={data,w,dpr,duration,start,end};
  }
  function shadeImpact(ctx, layer, field, left, right, top, bottom, duration) {
    const edit = state.tx?.candidate || visibleEdits().find(e => e.id === state.editingId);
    if (!edit || edit.layer !== layer || edit.field !== field || edit.enabled === false) return;
    const start = Math.max(0, (edit.time_us ?? edit.start_us) - (edit.transition_in_us || 0))/1e6;
    const end = Math.min(durationUs(), (edit.time_us ?? edit.end_us) + (edit.transition_out_us || 0))/1e6;
    if (!Number.isFinite(start) || !Number.isFinite(end)) return;
    ctx.fillStyle = "rgba(255, 211, 147, 0.10)";
    const x1=Math.max(left,viewX(start,left,right)),x2=Math.min(right,viewX(end,left,right));
    if(x2>=x1)ctx.fillRect(x1,top,Math.max(1,x2-x1),bottom-top);
  }
  function drawingIndices(times, raw, effective, width, layer, field, baseline=null) {
    const cacheKey=[width,layer,field,state.viewport.start,state.viewport.end].join(":");
    let cache=state.drawCache.get(times);if(!cache){cache=new Map();state.drawCache.set(times,cache);}
    if(cache.has(cacheKey))return cache.get(cacheKey);
    const mandatory = [];
    for (const edit of visibleEdits()) {
      if (edit.enabled === false || edit.layer !== layer || edit.field !== field) continue;
      const start = edit.time_us ?? edit.start_us, end = edit.time_us ?? edit.end_us;
      mandatory.push(start/1e6, end/1e6,
        (start-(edit.transition_in_us||0))/1e6, (end+(edit.transition_out_us||0))/1e6);
    }
    const range=viewRange();
    const first=sampleAt(times,range.start),last=Math.min(times.length-1,sampleAt(times,range.end)+1);
    mandatory.push(range.start,range.end);
    if (typeof StudioTimeline.plotIndices === "function"){
      const indices=StudioTimeline.plotIndices(times.slice(first,last+1),
        [raw.slice(first,last+1),effective.slice(first,last+1),...(baseline?[baseline.slice(first,last+1)]:[])],
        Math.max(1,Math.floor(width)), mandatory).map(index=>index+first);
      if(cache.size>32)cache.clear();cache.set(cacheKey,indices);return indices;
    }
    // Older math assets may still be cached; preserve the full curve until refreshed.
    return Array.from({length:times.length},(_,i)=>i);
  }
  function drawVisual() {
    const canvas = $("visual-timeline");
    if (!canvas) return;
    trackCursor(canvas,0,false);
    const ctx=canvas.getContext("2d"), w=Math.max(280,canvas.clientWidth), h=190, dpr=window.devicePixelRatio||1;
    canvas.width=Math.round(w*dpr); canvas.height=h*dpr; ctx.scale(dpr,dpr);
    ctx.font="11px sans-serif"; ctx.fillStyle="#a3b2c9";
    const edits=visibleEdits();
    if (!state.data || !state.visualPlan || state.planSignature !== emotionSignature(edits)) {
      ctx.fillText(state.tx?.candidate?.layer === "emotion"
        ? "情绪临时调整中：确认后更新真实规划，不伪造视觉基线。"
        : "等待真实视觉规划基线。请选择字段以开始准备。", 15,85);
      canvas.dataset.ready="false"; return;
    }
    try {
      const signature=JSON.stringify([state.visualPlan.key,state.sourceSystem,edits]);
      if(!state.visualPreview||state.visualPreview.signature!==signature){
        state.visualPreview=StudioTimeline.visualPreview(state.visualPlan,durationUs(),edits);
        state.visualPreview.signature=signature;
      }
    } catch (error) {
      ctx.fillText("视觉曲线暂不可用："+error.message,15,85); canvas.dataset.ready="false"; return;
    }
    const p=state.visualPreview, field=$("visual-field").value, index=p.fields.indexOf(field);
    if(index<0){ctx.fillText("此规划不含所选字段。",15,85);canvas.dataset.ready="false";return;}
    canvas.dataset.ready="true"; canvas.dataset.planKey=state.visualPlan.key||"";
    const left=52,right=w-15,top=20,bottom=155,duration=state.data.project.duration||1;
    let low=Infinity,high=-Infinity;
    // Validated visual snapshots are immutable, just like the emotion rows.
    for(const rows of [p.raw,p.effective]) {
      const extent=state.extentFor(rows,index);
      low=Math.min(low,extent.low);high=Math.max(high,extent.high);
    }
    const span=Math.max((fieldRanges[field][1]-fieldRanges[field][0])*.04,high-low),mid=(low+high)/2;
    low=mid-span*.65;high=mid+span*.65;
    const axisKey="visual:"+field;
    if(state.axisLocked&&state.axisCache[axisKey])({low,high}=state.axisCache[axisKey]);
    else state.axisCache[axisKey]={low,high};
    const y=value=>bottom-(value-low)/(high-low)*(bottom-top);
    shadeImpact(ctx,"visual",field,left,right,top,bottom,duration);
    for(let i=0;i<3;i++){
      const value=low+(high-low)*i/2,py=y(value);
      ctx.fillStyle="#a3b2c9";ctx.fillText(value.toFixed(2),3,py+4);
      ctx.strokeStyle="#2b3a50";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();
    }
    const indices=drawingIndices(p.times,channelValues(p,"raw",index),channelValues(p,"effective",index),
      right-left,"visual",field);
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    for(const [key,color] of [["raw","#90a3bf"],["effective","#78e0ca"]]){
      ctx.strokeStyle=color;ctx.lineWidth=key==="raw"?1.5:2;ctx.setLineDash(key==="raw"?[4,3]:[]);
      ctx.beginPath();
      indices.forEach((i,position)=>{const x=viewX(p.times[i],left,right);
        if(position===0)ctx.moveTo(x,y(p[key][i][index]));else ctx.lineTo(x,y(p[key][i][index]));});
      ctx.stroke();ctx.setLineDash([]);
    }
    ctx.restore();
    trackCursor(canvas,w,true);
    const range=viewRange();
    ctx.fillStyle="#a3b2c9";ctx.fillText(clock(range.start),left,bottom+20);ctx.fillText(clock(range.end),right-70,bottom+20);
  }
  function jobActions(job, status, terminal) {
    const actions=node("div",undefined,"job-actions");
    if (!terminal) {
      const cancel = node("button",status==="cancelling"?"取消中…":"取消","quiet");
      cancel.disabled=status==="cancelling";
      cancel.onclick = run(async () => {
        cancel.disabled=true;cancel.textContent="取消中…";
        try{await api("/api/jobs/" + urlId(job.id) + "/cancel", {});}
        catch(error){cancel.disabled=false;cancel.textContent="取消";throw error;}
      });
      actions.append(cancel);
    }
    const log=node("button","日志","quiet");
    log.dataset.action="log";
    log.onclick=run(async()=>{
      const result=await api("/api/jobs/"+urlId(job.id)+"/log?limit=16384");
      $("job-log").textContent=(result.truncated?"（仅显示最近日志）\n":"")+(result.text||"此任务暂无日志。");
      $("job-log-dialog").showModal();
    });actions.append(log);
    if(["failed","cancelled","canceled","interrupted"].includes(status)){
      const retry=node("button","重试","quiet");
      retry.onclick=run(async()=>{
        retry.disabled=true;
        try{await api("/api/jobs/"+urlId(job.id)+"/retry",{});
          notice("已按原任务的冻结参数创建重试任务。");}
        finally{retry.disabled=false;}
      });actions.append(retry);
    }
    return actions;
  }
  function updateJobRow(row, job, status, terminal) {
    const info = node("div");
    info.append(node("strong", job.name || jobLabels[job.kind] || job.kind || job.type || job.id));
    info.append(node("p", job.error || job.message || stageLabels[job.stage] || job.stage || job.id));
    const progressBox = node("div"), p = node("progress"); p.max = 1;
    const value = job.ratio ?? job.progress?.ratio ?? job.progress;
    if (job.stage==="verifying"&&!terminal) p.setAttribute("aria-label","正在核验音视频");
    else if (typeof value === "number") p.value = value > 1 ? value / 100 : value;
    else if (terminal) p.value = 1;
    progressBox.append(p); progressBox.append(node("p", statusLabels[status] || status, "job-state"));
    if(job.details?.total){
      const unit=job.details.unit||({embedding:"音频片段",inference:"情绪采样",planning:"节点",rendering:"帧"}[job.stage])||"项";
      const done=status==="succeeded" ? job.details.total : job.details.done;
      progressBox.append(node("p","已完成 "+done+" / "+job.details.total+" "+unit,"hint"));
    }
    // Preserve the action elements through progress updates, including
    // keyboard focus, modal return targets and pending button actions.
    if (row.dataset.status !== status) {
      const returnFocus = row.contains(document.activeElement);
      row.dataset.status = status;
      row.replaceChildren(info, progressBox, jobActions(job, status, terminal));
      if (returnFocus) row.querySelector('[data-action="log"]').focus({preventScroll:true});
    } else {
      row.children[0].replaceWith(info);
      row.children[1].replaceWith(progressBox);
    }
  }
  function renderJobRows(visible, owner, scope) {
    const list = $("jobs-list");
    if (!visible.length) {
      const message = scope === "current" ? "当前项目暂无任务。可切换“所有项目”查看其他任务。" : "尚无任务。";
      if (list.textContent !== message) list.replaceChildren(node("p",message,"muted"));
      return;
    }
    const ids = new Set(visible.map(job=>job.id));
    const previous = new Map();
    for (const row of [...list.children]) {
      if (ids.has(row.dataset.jobId)) previous.set(row.dataset.jobId,row);
      else row.remove();
    }
    visible.forEach((job,index) => {
      const row = previous.get(job.id) || node("div",undefined,"job");
      const signature = JSON.stringify(job);
      if (row.jobSignature !== signature) {
        const status = String(job.status || "unknown").toLowerCase();
        row.dataset.jobId = job.id;
        row.dataset.projectId = owner(job) || "";
        updateJobRow(row,job,status,terminalStates.includes(status));
        row.jobSignature = signature;
      }
      if (list.children[index] !== row) list.insertBefore(row,list.children[index] || null);
    });
  }
  async function pollJobs(initial=false) {
    if (document.hidden || state.polling) return;
    state.polling = true;
    try {
      const data = await api("/api/jobs?view=summary");
      const jobs = data.jobs || [];
      const owner=job=>job.project_id||job.payload?.project_id||job.result?.project_id;
      const active=job=>!terminalStates.includes(String(job.status||"").toLowerCase());
      const current=state.data?.project.id,scope=$("jobs-scope").value;
      const filtered=jobs.filter(job=>scope==="all"||(current&&owner(job)===current))
        .sort((a,b)=>String(b.created_at||"").localeCompare(String(a.created_at||"")));
      const visible=state.jobsExpanded?filtered:filtered.filter((job,index)=>index<5||active(job));
      const others=jobs.filter(job=>active(job)&&owner(job)!==current).length;
      $("jobs-other-active").hidden=scope==="all"||!others;
      $("jobs-other-active").textContent="其他项目 / 尚未建成项目还有 "+others+" 项活动任务。选择“所有项目”可查看，不会因筛选而停止。";
      $("jobs-summary").textContent="显示 "+visible.length+" / "+filtered.length+" 项 · "+
        (state.jobsExpanded?"完整历史":"最近 5 项及所有活动任务")+" · 每 2 秒刷新";
      $("jobs-more").hidden=filtered.length<=visible.length&&!state.jobsExpanded;
      $("jobs-more").textContent=state.jobsExpanded?"收起":"显示更多（"+filtered.length+"）";
      renderJobRows(visible,owner,scope);
      // Filters affect only presentation. Every job can finish an earlier request.
      for (const job of jobs) {
        const status = String(job.status || "unknown").toLowerCase(), terminal = terminalStates.includes(status);
        for (const record of state.candidatePlans.values()) {
          if (record.jobId !== job.id || !terminal || record.finished) continue;
          record.jobId = null;
          if (["succeeded","completed","success"].includes(status)) fetchCandidatePlan(record);
          else rejectCandidatePlan(record,new Error("候选视觉规划未完成：" + (job.error || status)));
        }
        if (state.planJob === job.id && terminal) {
          state.planJob = null;
          if (["succeeded","completed","success"].includes(status)) requestVisualPlan();
          else $("visual-plan-state").textContent = "真实规划未完成：" + (job.error || status);
        }
        if (terminal) {
          const id = owner(job);
          const isOutput = job.kind === "render" || job.kind === "preview";
          // The first project load already includes earlier outputs.
          const covered = initial === true && (isOutput
            ? !state.data && !state.loading
            : !id || state.projects.some(project => project.id === id));
          state.jobUpdates.completed(job, id, covered);
        }
      }
      await state.jobUpdates.flush(
        async () => { await refreshProjects(); invalidateSources(); },
        () => state.data && !state.loading && !state.busy ? {id:projectId(),serial:state.loadSerial} : null,
        id => api("/api/projects/" + urlId(id) + "/renders"),
        renders => { state.data.renders = renders; renderOutputs(true); }
      );
      $("jobs-warning").hidden = true;
    } catch (error) {
      $("jobs-warning").textContent = "更新暂时失败，保留上次结果并自动重试。" + error.message;
      $("jobs-warning").hidden = false;
    } finally { state.polling = false; }
  }

  function activateInspector(tab){
    document.querySelector(".inspector").dataset.tab=tab;
    for(const item of document.querySelectorAll("[data-inspector]"))item.setAttribute("aria-pressed",String(item.dataset.inspector===tab));
  }
  function transportPlayer(){
    const video=$("video");
    if(!video.paused)return video;
    if(state.lastPlayer==="video"&&state.selectedRender&&$("audio").paused&&!video.error){
      const range=state.comparing?comparisonRange():renderBounds(state.selectedRender,video);
      if(range&&state.time>=range.start&&state.time<range.end)return video;
    }
    return $("audio");
  }
  function updateTransport(){
    const dock=$("transport-dock");
    const hidden=!state.data||state.loading||!state.aboveEditor;
    if(dock.hidden!==hidden){
      dock.hidden=hidden;
      document.body.classList.toggle("has-transport",!hidden);
    }
    if(hidden)return;
    const media=transportPlayer(),kind=media===$("audio")?"原曲":state.comparing?"对比":"视频";
    const label=(media.paused?"播放":"暂停")+kind;
    if($("transport-play").textContent!==label)$("transport-play").textContent=label;
    const time=$("clock").textContent;
    if($("transport-clock").textContent!==time)$("transport-clock").textContent=time;
  }
  async function togglePlayback(){
    if(!state.data||state.loading)return;
    const media=transportPlayer();
    if(!media.paused){media.pause();return;}
    if(media===$("audio")&&state.time>=state.data.project.duration){
      const loop=$("loop-enabled").checked&&auditionRange();
      seek(loop?loop.start:0);
    }
    const serial=state.loadSerial,src=media.src;
    if(media.readyState===0)media.currentTime=Math.max(0,state.time-(media===$("video")?videoOffset():0));
    try {await media.play();}
    catch(error){
      if(error.name!=="AbortError"&&serial===state.loadSerial&&src===media.src)
        throw new Error("无法开始播放，请返回播放器检查媒体。"+error.message);
    }
  }
  $("transport-play").onclick=run(togglePlayback);
  $("transport-back").onclick=()=>seek(state.time-1);
  $("transport-forward").onclick=()=>seek(state.time+1);
  $("transport-return").onclick=()=>{
    const media=transportPlayer();
    media.focus({preventScroll:true});
    media.scrollIntoView({block:"center"});
  };
  for(const id of ["audio","video"]){
    const media=$(id);
    media.addEventListener("play",()=>{
      if(!media.paused&&!state.loading)state.lastPlayer=id;
      updateTransport();
    });
    for(const name of ["pause","ended","error"])media.addEventListener(name,updateTransport);
  }
  // Only the native player leaving the top of the viewport reveals the dock.
  // Keep the same media elements and clock and avoid layout reads per frame.
  function observeTransport(bounds){
    state.aboveEditor=bounds.bottom<=0&&bounds.height>0;
    updateTransport();
  }
  new IntersectionObserver(entries=>observeTransport(entries[entries.length-1].boundingClientRect)).observe($("audio"));
  // Jumping from a tall import form straight to the editor may skip intersection.
  document.addEventListener("scrollend",()=>observeTransport($("audio").getBoundingClientRect()));
  $("refresh-projects").onclick = run(async () => {
    invalidateSources();
    await refreshProjects();
  });
  for (const panel of document.querySelectorAll(".new-project")) {
    panel.addEventListener("toggle", () => { if (panel.open) refreshSources(); });
    panel.querySelector(".catalog-retry").onclick = refreshSources;
  }
  for(const button of document.querySelectorAll("[data-inspector]"))button.onclick=run(async()=>{
    if(state.data)await finishPending();
    const tab=button.dataset.inspector;activateInspector(tab);
    if(tab!=="motion"){$("edit-layer").value=tab;populateFields();if(tab==="visual"&&state.data)requestVisualPlan();}
  });
  $("source-system").onchange=run(event=>switchDriver(event.target.value));
  $("acoustic-timeline").closest("details").addEventListener("toggle",drawReferencePlots);
  $("legacy-reference-details").addEventListener("toggle",drawReferencePlots);
  $("display-smoothing").onchange=()=>{
    state.displayWindow=Number($("display-smoothing").value);state.displayReference=null;
    if(state.data)try{localStorage.setItem("musicvisualization-v3:view:"+projectId(),String(state.displayWindow));}catch{}
    drawTimeline();
  };
  $("overview").addEventListener("pointerdown",event=>{
    if(!state.data||state.loading||state.busy)return;
    const time=overviewTime(event);
    state.overviewDrag={start:time,pointer:event.pointerId};event.currentTarget.setPointerCapture(event.pointerId);
  });
  $("overview").addEventListener("pointerup",event=>{
    const drag=state.overviewDrag;if(!drag)return;state.overviewDrag=null;
    const end=overviewTime(event);
    if(Math.abs(end-drag.start)<.25){const span=viewRange().span;setViewport(end-span/2,end+span/2);seek(end);}
    else setViewport(Math.min(drag.start,end),Math.max(drag.start,end));
  });
  $("overview").addEventListener("pointercancel",()=>{state.overviewDrag=null;});
  function updateAudition(){
    const range=state.data&&auditionRange();
    const info=$("ab-info");
    if(!range)$("loop-enabled").checked=false;
    info.textContent=range?clock(range.start)+" — "+clock(range.end)+" · 共 "+
      Number((range.end-range.start).toFixed(6))+" 秒 · 填入后再确认生成视频。":
      "请在歌曲范围内填写 A、B 两点，B 点须晚于 A 点。";
    info.classList.toggle("danger",!range);
    for(const id of ["listen-ab","copy-ab","render-ab"])$(id).disabled=!range;
  }
  function changeAudition(){
    if(!state.data||state.loading)return;
    state.showAB=true;
    updateAudition();
    drawOverview();
  }
  for(const side of ["a","b"]){
    $("loop-"+side).oninput=changeAudition;
    $("mark-"+side).onclick=()=>{
      if(!state.data||state.loading)return;
      const media=state.playback?.media;
      const current=media&&!media.paused&&!media.seeking?
        media.currentTime+(media===$("video")?videoOffset():0):state.time;
      $("loop-"+side).value=Math.min(state.data.project.duration,Math.round(current*1e6)/1e6);
      changeAudition();
    };
  }
  $("loop-enabled").onchange=changeAudition;
  $("listen-ab").onclick=run(async()=>{
    const range=state.data&&auditionRange();
    if(!range||state.loading)return;
    const audio=$("audio"),serial=state.loadSerial;
    $("video").pause();$("compare-video").pause();
    $("loop-enabled").checked=true;
    changeAudition();
    seek(range.start);
    if(audio.readyState===0)audio.currentTime=range.start;
    try {await audio.play();}
    catch(error){
      if(serial!==state.loadSerial||error.name==="AbortError")return;
      $("loop-enabled").checked=false;
      throw new Error("无法试听，请检查原曲能否播放。"+error.message);
    }
  });
  function outputRange(){
    const {start,end}=$("render-form").elements;
    if(!state.data||!start.validity.valid||!end.validity.valid)return null;
    const duration=state.data.project.duration,fps=Number($("render-fps").value);
    const from=start.valueAsNumber,to=end.value===""?null:end.valueAsNumber;
    const frames=StudioWorkbenchState.outputFrames(from,to??duration,duration,fps);
    return frames?{start:from,end:to,fps,frames}:null;
  }
  function updateOutputRange(){
    const info=$("render-estimate"),button=$("render-form").querySelector('[type="submit"]');
    const range=outputRange(),unsaved=dirty()||pending();
    button.disabled=!range||unsaved||state.loading||state.busy||state.submittingRender;
    button.textContent=state.submittingRender?"正在提交…":"生成当前已保存版本";
    info.classList.toggle("danger",!range);
    if(!range){
      info.textContent=state.data?"请检查起止时间。开始须早于结束，结束留空表示到曲末。":"先选择项目。";
      return;
    }
    const full=range.start===0&&(range.end??state.data.project.duration)===state.data.project.duration;
    const {frames}=range;
    const text=(full?"全曲":"片段")+" · "+frames.count+" 帧 · "+range.fps+" FPS\n"+
      "画面覆盖 "+clock(frames.start)+" — "+clock(frames.end)+"\n"+
      (unsaved?"请先确认并保存草稿。":"将使用已保存的 "+revisionId()+" · "+state.sourceSystem);
    if(info.textContent!==text)info.textContent=text;
  }
  function fillOutputRange(range,locate=false){
    if(!range||!state.data||state.loading)return;
    const form=$("render-form");
    form.elements.start.value=range.start;
    form.elements.end.value=range.end??"";
    updateOutputRange();
    if(locate){
      form.elements.start.focus({preventScroll:true});
      form.scrollIntoView({block:"center"});
    }
  }
  $("copy-ab").onclick=()=>fillOutputRange(auditionRange(),true);
  $("render-ab").onclick=()=>fillOutputRange(auditionRange());
  $("render-view").onclick=()=>{
    const range=viewRange(),duration=state.data.project.duration;
    fillOutputRange({start:Math.round(range.start*1e6)/1e6,end:Math.min(duration,Math.round(range.end*1e6)/1e6)});
  };
  $("render-full").onclick=()=>fillOutputRange({start:0,end:null});
  $("render-form").oninput=updateOutputRange;
  $("analysis-source").onchange=updateAnalysisDrivers;
  $("library-select").onchange=event=>{$("create-form").elements.audio_path.value=event.target.value;};
  $("v2-source").onchange=event=>{$("import-v2-form").elements.path.value=event.target.value;};
  for(const [formId,route] of [["import-analysis-form","/api/import-analysis"],["import-v2-form","/api/import-v2"]]){
    $(formId).onsubmit=run(async event=>{
      const form=event.target,data=new FormData(form),button=form.querySelector("button");button.disabled=true;
      try{
        const body={name:String(data.get("name")||"").trim()};
        if(formId==="import-analysis-form"){
          body.analysis_id=$("analysis-source").value;body.source_system=$("analysis-driver").value;
          if(!body.analysis_id||!body.source_system)throw new Error("请选择已有分析及可用驱动模型。");
        }else body.path=String(data.get("path")||"").trim();
        await api(route,body);notice("导入任务已提交，完成后在项目列表中打开。原件保留。");await pollJobs();await refreshProjects();
      }finally{button.disabled=false;}
    });
  }
  $("motion-form").addEventListener("input",event=>{
    if(event.target.matches("input,select"))motionInput();
  });
  $("motion-form").addEventListener("focusout",event=>{
    if(!event.target.matches("input,select")||event.relatedTarget?.closest("#motion-cancel,#project-list,#revision-select"))return;
    run(finishMotion)();
  });
  $("motion-form").addEventListener("keydown",event=>{
    if(event.isComposing||event.defaultPrevented)return;
    if(event.key==="Enter"&&event.target.matches("input,select")){
      event.preventDefault();run(finishMotion)();
    }
  });
  $("motion-form").addEventListener("change",event=>{
    if(!event.target.matches("select"))return;
    if(event.target.id==="motion-mode"){
      // A mode switch is a new preset, not the old mode with a new label.
      // In particular, rise (270°) -> fall must immediately restore 90°.
      const defaults=StudioMotion.params(event.target.value);
      for(const key of Object.keys(StudioMotion.bounds))$("motion-param-"+key).value=defaults[key];
    }
    motionInput();run(finishMotion)();
  });
  $("motion-form").onsubmit=run(async()=>{if(!state.motionTx)motionInput();await finishMotion();});
  $("motion-cancel").onclick=()=>cancelMotion();
  $("motion-end-edit").onclick=run(async()=>{await finishMotion();state.motionEditingId=null;fillMotionForm();});
  $("motion-new").onclick=run(async()=>{
    await finishPending();
    if(state.motion.engine!=="flow-v1")throw new Error("请先选择“多模式 · 情绪驱动”引擎。");
    state.motionEditingId="motion-"+crypto.randomUUID();
    const duration=state.data.project.duration;
    $("motion-override-fields").hidden=false;$("motion-end-edit").hidden=false;
    $("motion-mode").value="rise";$("motion-start").value=(duration/3).toFixed(3);
    $("motion-end").value=(duration*2/3).toFixed(3);
    $("motion-in").value=Math.min(2,Math.floor(duration/3*1000)/1000);
    $("motion-out").value=Math.min(2,Math.floor(duration/3*1000)/1000);
    $("motion-interpolation").value="smootherstep";$("motion-note").value="";
    for(const key of Object.keys(StudioMotion.bounds))$("motion-param-"+key).value="";
    seek(Number($("motion-start").value));
    motionInput();
  });
  const libraryWidth=window.matchMedia("(max-width:700px)");
  function setLibraryOpen(open) {
    const visible=!libraryWidth.matches || open;
    // Keep a focused control reachable when a phone project is opened.
    if(!visible && $("project-library").contains(document.activeElement))
      $("project-toggle").focus({preventScroll:true});
    $("project-library").hidden=!visible;
    $("project-toggle").setAttribute("aria-expanded",String(visible));
  }
  $("project-toggle").onclick=()=>setLibraryOpen($("project-library").hidden);
  libraryWidth.addEventListener("change",()=>setLibraryOpen(!state.data||$("project-library").contains(document.activeElement)));
  $("project-search").oninput=renderProjects;
  $("verify-output").onclick=verifyFiles;
  $("refresh-outputs").onclick=()=>{
    if(!state.data||state.loading||state.busy)return;
    state.jobUpdates.requestOutputs(projectId());
    $("outputs-status").textContent="正在刷新输出列表，暂时失败时会自动重试。";
    pollJobs();
  };
  $("jobs-scope").onchange=()=>{state.jobsExpanded=false;pollJobs();};
  $("jobs-more").onclick=()=>{state.jobsExpanded=!state.jobsExpanded;pollJobs();};
  $("zoom-in").onclick=run(()=>zoomViewport(2));
  $("zoom-out").onclick=run(()=>zoomViewport(.5));
  $("pan-left").onclick=run(()=>{const r=viewRange();setViewport(r.start-r.span*.5,r.end-r.span*.5);});
  $("pan-right").onclick=run(()=>{const r=viewRange();setViewport(r.start+r.span*.5,r.end+r.span*.5);});
  $("view-full").onclick=run(()=>setViewport(0,state.data.project.duration));
  $("locate-edit").onclick=run(locateEdit);
  $("view-apply").onclick=run(()=>setViewport($("view-start").valueAsNumber,$("view-end").valueAsNumber));
  $("axis-lock").onchange=()=>{state.axisLocked=$("axis-lock").checked;drawTimeline();};
  $("apply-smoothing").onclick=run(async()=>{
    const config={enabled:$("smoothing-enabled").checked,window_seconds:Number($("smoothing-window").value)};
    if(!Number.isFinite(config.window_seconds)||config.window_seconds<.1||config.window_seconds>5)
      throw new Error("平滑窗口应为 0.1～5 秒。");
    await finishPending();await applyDraft(state.edits,"edit",config);
    notice("平滑配置已校验，作为独立一步加入草稿；保存修订后持久生效。");
  });
  $("preview-edit").onclick=run(async()=>{
    if(!state.data||state.loading||state.busy)return;
    await finishPending();
    if(!await confirmAction("生成局部预览", "将冻结当前草稿并生成局部预览视频，不改变已保存修订。", "生成预览"))return;
    state.busy=true;updateDraft();
    try {
      await api(projectRoute()+"/previews",{base_revision:revisionId(),edits:clone(state.edits),
        smoothing:clone(state.smoothing),motion:clone(state.motion),
        ...(state.motionEditingId?{motion_edit_id:state.motionEditingId}:{edit_id:state.editingId||null})});
      notice("局部预览任务已提交。完成后可在视频列表选择快照；正式修订未改变。");
      await pollJobs();
    }finally{state.busy=false;updateDraft();}
  });
  function installMediaRetry(id, name, anchor) {
    const media=$(id), panel=node("div",undefined,"media-error");
    const message=node("span"), retry=node("button","重新加载"+name,"quiet");
    panel.id=id+"-error";panel.hidden=true;
    message.setAttribute("role","status");
    retry.id="retry-"+id;retry.type="button";
    panel.append(message,retry);
    anchor.after(panel);
    let retrying="";
    function refresh() {
      const src=media.getAttribute("src")&&media.src;
      const failed=src&&media.error&&(!media.currentSrc||media.currentSrc===src);
      if(failed||!src||src!==retrying||media.readyState>=1)retrying="";
      panel.hidden=!failed&&!retrying;
      retry.disabled=!failed;
      if(panel.hidden)return;
      if(!failed){
        message.textContent="正在重新加载"+name+"…";
        return;
      }
      const reason=media.error.code===2?"读取中断":media.error.code===3?"解码失败":"无法加载";
      message.textContent=name+reason+"。请检查本地服务和文件，再重试。";
    }
    retry.onclick=()=>{
      if(!state.data||state.loading||!media.error||!media.getAttribute("src"))return;
      const rate=media.playbackRate;
      if(id==="audio")audioRecovery.reset();
      // Reload only this element. Keep the editor's absolute clock, including
      // positions outside a short video. The metadata handlers seek once ready.
      if(id==="video")state.deferredVideoSeek=true;
      state.mediaSeeks.clear(media);
      retrying=media.src;
      media.load();
      media.playbackRate=rate;
      refresh();
    };
    media.addEventListener("error",()=>{
      if(media.error&&state.playback?.media===media){
        state.playback=null;
        stopPlaybackFrame();
        media.pause();
      }
      refresh();
    });
    for(const event of ["emptied","loadstart","loadedmetadata"])media.addEventListener(event,refresh);
  }
  installMediaRetry("audio","原曲",$("audio-panel").querySelector(".transport"));
  installMediaRetry("video","当前视频",$("video-stage"));
  installMediaRetry("compare-video","参考视频",$("compare-video"));
  for(const id of ["video","compare-video"]) $(id).addEventListener("error",updateComparison);
  $("compare-enabled").onchange=updateComparison;
  $("compare-sound").onchange=updateComparison;
  $("compare-render").onchange=()=>{
    const render=state.data?.renders.find(r=>r.id===$("compare-render").value);
    state.compare=render||null;
    const media=$("compare-video");media.pause();state.mediaSeeks.clear(media);
    const src=safeMediaUrl(render?.video_url);
    if(src)media.src=src;else{media.removeAttribute("src");media.load();}
    updateComparison();
  };
  $("compare-play").onclick=run(async()=>{
    const range=comparisonRange();
    if(!state.comparing||!range||range.end<=range.start)throw new Error("请先选择具有共同歌曲时间区间的两个视频。");
    $("audio").pause();
    const time=state.time>=range.start&&state.time<range.end?state.time:range.start;
    seek(time);
    if($("video").paused)await $("video").play();
  });
  $("compare-pause").onclick=()=>{$("video").pause();$("compare-video").pause();};
  $("close-log").onclick=()=>$("job-log-dialog").close();
  $("create-form").onsubmit = run(async event => {
    const form = event.target, button = form.querySelector("button"), data = new FormData(form);
    button.disabled = true;
    try {
      await api("/api/projects", {
        name: String(data.get("name") || "").trim(), audio_path: String(data.get("audio_path")).trim(),
        device:String(data.get("device")),include_v2:data.get("include_v2")==="on",seed:Number(data.get("seed"))
      });
      notice("分析任务已提交。完成后请在左侧选择项目，再编辑或生成视频。");
      await pollJobs(); await refreshProjects();
    } finally { button.disabled = false; }
  });
  $("revision-select").onchange = run(async event => {
    const next = event.target.value;
    try{
      if (state.loading || state.busy || state.drag || !await guardSwitch()) return;
      await loadProject(projectId(), next);
    }finally{if(state.data)event.target.value=revisionId();}
  });
  $("edit-layer").onchange = () => {
    activateInspector($("edit-layer").value);
    populateFields();
    if ($("edit-layer").value === "visual") {
      $("visual-field").value = $("edit-field").value; requestVisualPlan();
    }
    scheduleInput("edit-layer");
  };
  $("edit-field").onchange = () => {
    updateFieldHint();
    if ($("edit-layer").value === "visual") {
      $("visual-field").value = $("edit-field").value; requestVisualPlan();
    }
    scheduleInput("edit-field");
  };
  $("edit-operation").onchange = updateOperation;
  $("edit-interpolation").onchange = run(() => {
    // A native select commits a choice on change, including keyboard choices and
    // programmatic selectOption. Unlike text entry, it need not gain/lose focus.
    scheduleInput("edit-interpolation");
    flushInput();
    if (state.tx?.valid) queueCurrentTransaction();
  });
  $("cancel-edit").onclick = run(async () => { await finishPending(); cancelEditing(); });
  $("cancel-adjustment").onclick = () => { cancelAdjustment(); notice("已取消当前未确认调整，恢复本次输入前的基线。"); };
  $("undo-draft").onclick = run(() => stepHistory("undo"));
  $("redo-draft").onclick = run(() => stepHistory("redo"));
  $("edit-form").onsubmit = run(async () => {
    if (!state.data || state.loading || state.busy) return;
    if (!state.tx && !state.confirmPromise) { beginTransaction("submit"); evaluateInput(); }
    await finishPending();
    notice("本次调整已确认。保存为新修订后即可生成视频。");
  });
  $("reset-draft").onclick = run(async () => {
    if(!state.data||state.loading||state.busy)return;
    if(!dirty()&&!pending())return;
    if(!await confirmAction("恢复所选修订", "放弃当前未保存和未确认的修改，恢复所选修订？原始预测和已保存修订保持不变，已确认的草稿可通过撤销找回。", "恢复修订"))return;
    // Discard even invalid pending inputs, and invalidate their late responses.
    // Requiring finishPending here prevented recovery from validation errors.
    cancelAdjustment(true);
    await applyDraft(clone(state.data.revision.edits || []),"edit",state.savedSmoothing,state.savedMotion);
    cancelEditing();
    notice("已恢复所选修订。原始预测与已保存修订未改动；可撤销恢复已确认的草稿。");
  });
  $("save-revision").onclick = run(async () => {
    if(state.saveRecovery)return retrySaveRead();
    if (!state.data || state.loading || state.busy ||
        (!dirty() && !pending() && revisionId() === state.data.project.current_revision)) return;
    if (revisionId() !== state.data.project.current_revision &&
        !await confirmAction("从历史修订保存", "将以 "+revisionId()+" 的当前内容创建新修订，作为项目最新版。"+
          "原有版本全部保留，"+state.data.project.current_revision+" 中的其他修改不会自动合并。", "保存新修订")) return;
    await saveCurrentRevision();
  });
  $("recover-save").onclick=run(retrySaveRead);
  $("render-form").onsubmit = run(async event => {
    if (!state.data || state.loading || state.busy || state.submittingRender) return;
    if (dirty() || pending()) throw new Error("请先确认调整并保存草稿，再生成该修订的视频。");
    const range=outputRange();
    if(!range)throw new Error("请检查输出范围。");
    const form = new FormData(event.target), [width, height] = $("render-size").value.split(",").map(Number);
    const {start,end,fps,frames}=range,serial=state.loadSerial,revision=revisionId();
    state.submittingRender=true;updateOutputRange();
    try {
      await api(projectRoute()+"/renders",{revision,mode:form.get("mode"),start,end,width,height,fps});
      if(serial===state.loadSerial)notice("已提交视频生成任务，锁定 "+revision+" · "+
        clock(frames.start)+" — "+clock(frames.end)+" · "+frames.count+" 帧。");
      await pollJobs();
    } finally {state.submittingRender=false;updateOutputRange();}
  });
  $("render-select").onchange = event => selectRender(event.target.value);
  $("playhead").oninput = () => { state.editingTime = true; };
  $("playhead").onchange = event => {
    state.editingTime = false;
    seek(event.target.value === "" ? state.time : event.target.value);
  };
  $("playhead").onblur = () => {
    state.editingTime = false;
    $("playhead").value = state.time.toFixed(3);
  };
  $("edit-form").addEventListener("focusin", event => {
    if (event.target.matches("input,select,textarea")) {
      try { beginTransaction(event.target.id); } catch (error) { notice(error.message, true); }
    }
  });
  $("edit-form").addEventListener("input", event => {
    if (event.target.matches("input,select,textarea")) scheduleInput(event.target.id);
  });
  $("edit-form").addEventListener("focusout", event => {
    if (!event.target.matches("input,select,textarea")) return;
    const next = event.relatedTarget;
    if (next?.closest("#cancel-adjustment,#project-list,#revision-select")) return;
    try { queueCurrentTransaction(); } catch { updateDraft(); }
  });
  $("edit-form").addEventListener("keydown", event => {
    if (event.key !== "Enter" || event.isComposing || event.defaultPrevented || !event.target.matches("input,select,textarea")) return;
    event.preventDefault();
    run(async () => { await finishPending(); notice("本次输入已确认。"); })();
  });
  $("visual-field").onchange = () => { requestVisualPlan(); drawVisual(); };
  $("visual-field").onfocus = () => requestVisualPlan();
  $("sample-previous").onclick=()=>stepSample(-1);
  $("sample-next").onclick=()=>stepSample(1);
  $("use-playhead").onclick = () => {
    $("edit-start").value = Math.round(state.time*1e6)/1e6;
    $("edit-end").value = Math.min(durationUs(),Math.round(state.time*1e6)+1000000)/1e6;
    $("edit-start").focus();
    scheduleInput("edit-start");
  };
  function plotPoint(event, capturedWidth) {
    // Canvas paths use logical plot coordinates, before DPR and CSS rescaling.
    // Narrow layouts shrink the minimum 280px plot. The overview has a border.
    const canvas=event.currentTarget, rect=canvas.getBoundingClientRect();
    const width=capturedWidth ?? Math.max(280,canvas.clientWidth);
    const scale=(rect.width-2*canvas.clientLeft)/width;
    return {x:(event.clientX-rect.left-canvas.clientLeft)/scale,
      y:event.clientY-rect.top-canvas.clientTop,width,scale};
  }
  function overviewTime(event) {
    const {x,width}=plotPoint(event), duration=state.data.project.duration;
    return Math.max(0,Math.min(duration,(x-10)/(width-20)*duration));
  }
  function seekFromCanvas(event) {
    if (!state.data || state.loading) return;
    const {x,width}=plotPoint(event), range=viewRange(), canvas=event.currentTarget;
    const track=state.markers.get(canvas.id);
    if(!track&&(canvas.id==="acoustic-timeline"||canvas.id==="legacy-reference"))return;
    const left=track?.left??52, fraction=(x-left)/(width-left-15);
    // Clicking axis labels must never seek beyond the visible window.
    seek(fraction<=0?range.start:fraction>=1?range.end:range.start+fraction*range.span);
  }
  $("waveform").onclick = seekFromCanvas;
  $("motion-timeline").onclick=seekFromCanvas;
  $("visual-timeline").onclick = seekFromCanvas;
  $("acoustic-timeline").onclick=seekFromCanvas;
  $("legacy-reference").onclick=seekFromCanvas;
  $("timeline").addEventListener("pointerdown", event => {
    if (!state.data || state.loading || state.busy || event.button !== 0) return;
    const {x,y,scale}=plotPoint(event);
    const handle = state.handles.find(h => Math.hypot((h.x-x)*scale,h.y-y) <= 12);
    if (!handle) { seekFromCanvas(event); return; }
    if (pending()) { notice("请先确认或取消当前输入，再拖动关键帧。"); return; }
    const edit = state.edits.find(e => e.id === handle.editId);
    if (!edit) return;
    event.preventDefault();
    // Paint the selected edit before capturing its current geometry. Starting the
    // unchanged transaction below needs no second paint of the same curves.
    editRecord(edit, false);
    beginTransaction("pointer");
    state.drag = {
      editId: edit.id, original: clone(edit),
      channel: handle.channel, geometry: {...state.plotGeometry[handle.channel]}, pointerId: event.pointerId
    };
    updateDraft();
    event.currentTarget.setPointerCapture(event.pointerId);
  });
  $("timeline").addEventListener("pointermove", event => {
    const drag = state.drag;
    if (!drag || drag.pointerId !== event.pointerId) return;
    event.preventDefault();
    const g=drag.geometry, {x,y}=plotPoint(event,g.right+15);
    const time = Math.max(0, Math.min(g.duration,g.view.start+(x-g.left)/(g.right-g.left)*g.view.span));
    const value = Math.max(-1,Math.min(1,g.high-(y-g.top)/(g.bottom-g.top)*(g.high-g.low)));
    $("edit-start").value = time.toFixed(3);
    $("edit-value").value = value.toFixed(4);
    scheduleInput("pointer");
  });
  $("timeline").addEventListener("pointerup", run(async event => {
    const drag = state.drag;
    if (!drag || drag.pointerId !== event.pointerId) return;
    flushInput();
    state.drag = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId))
      event.currentTarget.releasePointerCapture(event.pointerId);
    try {
      await finishPending();
      const updated = state.edits.find(e => e.id === drag.editId);
      if (updated) editRecord(updated, false);
      notice("关键帧调整已校验并写入本地草稿。请保存修订后生成视频。");
    } catch (error) {
      // Do not roll an older drag back over a new input or another project.
      if (error.name==="AbortError" || error.name==="InvalidStateError") throw error;
      cancelAdjustment();
      editRecord(drag.original, false);
      drawTimeline();
      throw new Error("此次拖动未生效，已回退：" + error.message);
    }
  }));
  $("timeline").addEventListener("pointercancel", event => {
    const drag = state.drag;
    if (!drag || drag.pointerId !== event.pointerId) return;
    state.drag = null;
    cancelAdjustment();
    editRecord(drag.original, false);
    updateDraft();
    drawTimeline();
  });
  $("audio").addEventListener("timeupdate", () => followMedia("audio"));
  $("video").addEventListener("timeupdate", () => followMedia("video"));
  function followMedia(id) {
    const media=$(id), offset=id==="video"?videoOffset():0;
    if(!state.data || state.loading || media.paused || media.ended ||
       media.seeking || enforceLoop(media,offset)) return;
    const time=media.currentTime+offset;
    if (state.time!==time) seek(time,id);
  }
  function stopPlaybackFrame() {
    if(state.playbackFrame!=null) cancelAnimationFrame(state.playbackFrame);
    state.playbackFrame=null;
  }
  function schedulePlaybackFrame() {
    const owner=state.playback;
    if(!owner||owner.media.paused||document.hidden||state.playbackFrame!=null)return;
    state.playbackFrame=requestAnimationFrame(now=>{
      state.playbackFrame=null;
      if(owner!==state.playback||owner.media.paused||owner.media.src!==owner.src||
          document.hidden||state.loading)return;
      // Wall time limits paint rate only. Stalls, seeks and playbackRate changes
      // are represented by the native media clock, never extrapolated.
      if(now>=owner.nextPaint){
        followMedia(owner.id);
        owner.nextPaint=now+32;
      }
      schedulePlaybackFrame();
    });
  }
  for (const id of ["audio","video"]) {
    const media=$(id), other=$(id==="audio"?"video":"audio");
    media.addEventListener("play",()=>{
      if (media.paused || state.loading || !state.data) return;
      if(!other.paused && !media.seeking) {
        const local=other.currentTime+(id==="audio"?videoOffset():-videoOffset());
        if(local>=0&&local<media.duration)state.mediaSeeks.set(media,local);
      }
      stopPlaybackFrame();
      state.playback={id,media,src:media.src,nextPaint:0};
      other.pause();
      if (id==="video") syncComparison(media.currentTime+videoOffset(),true);
      schedulePlaybackFrame();
    });
    media.addEventListener("pause",()=>{
      if (!media.paused) return;
      const owner=state.playback;
      if (id==="video") $("compare-video").pause();
      if (owner?.media!==media) return;
      state.playback=null;
      stopPlaybackFrame();
      // The last timeupdate can precede the real stop by a quarter second.
      // Leave seeking, natural ends and source changes to their own handlers.
      if (!state.data || state.loading || owner.src!==media.src ||
          !other.paused || media.ended || media.seeking) return;
      seek(media.currentTime+(id==="video"?videoOffset():0),id);
    });
  }
  for(const id of ["audio","video"])$(id).addEventListener("ended",()=>{
    if(!state.data)return;
    const media=$(id),offset=id==="video"?videoOffset():0;
    const other=$(id==="audio"?"video":"audio");
    // A queued end must not take control after another media or an explicit
    // whole-song seek outside this clip has already become authoritative.
    if(!media.ended||!other.paused)return;
    if(id==="video"&&(state.time<offset||state.time>offset+media.duration))return;
    if($("loop-enabled").checked){
      const {start,end}=auditionRange()||{};
      if(start>=offset&&end<=offset+media.duration+1e-3&&loopFitsComparison(media,start,end)){
        state.mediaSeeks.set(media,start-offset);seek(start,id);
        media.play().catch(error=>notice("循环播放未能继续："+error.message,true));return;
      }
      $("loop-enabled").checked=false;notice("当前循环区间不能用于这段媒体，已停止循环。",true);
    }
    seek(media.currentTime+offset,id);
  });
  for(const id of ["audio","video"])$(id).addEventListener("seeked",()=>{
    const media=$(id);
    if(state.mediaSeeks.consume(media)||!state.data||(id==="video"&&state.syncingMedia))return;
    // A native progress-bar seek is explicit user input, even while paused.
    if (state.playback?.media!==media || media.paused) state.playback=null;
    $(id==="audio"?"video":"audio").pause();
    seek(media.currentTime+(id==="video"?videoOffset():0),id);
  });
  $("audio").addEventListener("loadedmetadata",()=>{
    if(state.data&&$("audio").paused&&!audioRecovery.reloading())state.mediaSeeks.set($("audio"),state.time);
  });
  for(const id of ["video","compare-video"])$(id).addEventListener("loadedmetadata",()=>{
    updateComparison();
    if(id==="video"&&state.data&&state.selectedRender){
      if(state.deferredVideoSeek){
        state.deferredVideoSeek=false;
        if($("audio").paused)seek(state.time);
      }
      else if($("audio").paused)seek($("video").currentTime+videoOffset(),"video");
    }
  });
  window.addEventListener("pagehide",event=>{
    if(!event.persisted)releaseDraftLock();
    for(const id of [...state.temporaryConsumers])releaseConsumer(id);
  });
  window.addEventListener("storage",event=>{
    if(!state.data||state.loading||dirty())return;
    if(event.key===null||event.key.startsWith("musicvisualization-v3:draft:"+projectId()+":"))
      offerSavedDraft($("draft-choice")?.value);
  });
  window.addEventListener("beforeunload", event => {
    if (dirty() || pending()) { event.preventDefault(); event.returnValue = ""; }
  });
  document.addEventListener("keydown", event => {
    // IME confirmation/cancellation and keys consumed by a control are not app shortcuts.
    if(event.isComposing||event.defaultPrevented)return;
    if(document.querySelector("dialog[open]"))return;
    const control=event.target instanceof Element&&(event.target.closest("input,textarea,select,button,a,summary,audio,video")||event.target.isContentEditable);
    if(!control&&state.data&&!state.loading&&!state.drag&&!event.ctrlKey&&!event.metaKey&&!event.altKey){
      if(["ArrowLeft","ArrowRight"].includes(event.key)){
        const direction=event.key==="ArrowLeft"?-1:1;
        event.preventDefault();
        if(event.shiftKey)stepSample(direction);
        else seek(state.time+direction);
        return;
      }
      if(event.key===" "&&!event.shiftKey){
        event.preventDefault();
        if(!event.repeat)run(togglePlayback)();
        return;
      }
    }
    if(event.key==="Escape"&&(state.motionTx?.changed||state.motionFrame!==null)&&!state.loading&&!state.busy){
      event.preventDefault();cancelMotion();notice("已取消本次未确认运动调整。");return;
    }
    if (event.key === "Escape" && pending() && !state.loading && !state.busy) {
      event.preventDefault();
      state.drag = null; cancelAdjustment();
      notice("已取消当前未确认调整。");
      return;
    }
    if (event.defaultPrevented || event.isComposing || event.altKey ||
        (!event.ctrlKey && !event.metaKey) || !state.data ||
        state.loading || state.busy || state.drag) return;
    const target = event.target;
    if (target instanceof Element && (target.closest("input, textarea, select") ||
        target.isContentEditable || target.closest('[contenteditable]:not([contenteditable="false"])'))) return;
    const key = event.key.toLowerCase();
    let direction = null;
    if (key === "z") direction = event.shiftKey ? "redo" : "undo";
    else if (key === "y" && event.ctrlKey && !event.metaKey && !event.shiftKey) direction = "redo";
    if (!direction) return;
    const stack = direction === "undo" ? state.undoStack : state.redoStack;
    if (!stack.length && !(direction === "undo" && pending())) return;
    event.preventDefault();
    run(() => stepHistory(direction))();
  });
  // A native anchor scrolls to the inspector, but does not reset its own
  // independently scrolling contents after the user visited the output card.
  document.querySelector('.editor-shortcuts a[href="#editor-inspector"]')?.addEventListener("click", () => {
    $("editor-inspector").scrollTop = 0;
  });
  window.addEventListener("resize", drawTimeline);
  document.addEventListener("visibilitychange", () => {
    if(document.hidden)stopPlaybackFrame();
    else { schedulePlaybackFrame(); pollJobs(); }
  });
  populateFields();
  document.querySelector(".inspector").dataset.tab="emotion";
  for(const [mode,label] of Object.entries(StudioMotion.labels)){
    const option=node("option",label);option.value=mode;$("motion-mode").append(option);
  }
  const motionParamLabels={speed:"速度（短边/秒）",coherence:"方向一致性",turbulence:"湍流强度",
    direction_deg:"方向（度）",center_x:"中心 X",center_y:"中心 Y",radius:"半径（短边比例）",
    rotation:"旋转方向（-1 / 1）",radial:"径向（负内 / 正外）",pulse:"脉动强度",trail_seconds:"拖尾（秒）"};
  for(const [key,bounds] of Object.entries(StudioMotion.bounds)){
    const label=node("label",motionParamLabels[key]),input=document.createElement("input");
    input.id="motion-param-"+key;input.type="number";input.step=key==="rotation"?"2":"any";
    input.min=bounds[0];input.max=bounds[1];input.placeholder="模式预设";
    label.append(input);$("motion-params").append(label);
  }
  for (const field of Object.keys(fieldLabels).filter(f => !["valence","arousal"].includes(f))) {
    const option = node("option", fieldLabels[field]); option.value = field;
    $("visual-field").append(option);
  }
  updateDraft();
  run(async () => {
    const startSerial=state.loadSerial;
    await refreshProjects(); await pollJobs(true);
    if (state.projects.length&&StudioWorkbenchState.shouldAutoSelectProject(startSerial,state.loadSerial,Boolean(state.data),state.loading))
      await loadProject(state.projects[0].id);
  })();
  setInterval(pollJobs, 2000);
})();
