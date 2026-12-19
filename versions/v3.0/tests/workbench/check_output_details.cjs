"use strict";
const assert=require("node:assert/strict");
const {describeOutput,outputDownloads,outputSource}=require("../../workbench-web/workbench-state.js");
const settings={width:640,height:360,fps:30,start:12.04,end:14.08,mode:"analysis"};
const media_check={method:"ffmpeg-full-decode",width:640,height:360,fps:30,frames:62,audio_samples:91136};
const base={id:"clip",revision:"r1",kind:"render",status:"succeeded",actual_start:361/30,actual_end:423/30,
  settings,source_system:"b01",approximate:true,media_check,frames:62,video_url:"/media/clip"};
const describe=changes=>describeOutput({...base,...changes},30,t=>t.toFixed(3));
const clip=describe({});
assert.equal(clip.kind,"修订片段");
assert.equal(clip.range,"12.033 – 14.100");
assert.equal(clip.requested,"12.040 – 14.080");
assert.match(clip.option,/12\.033.*640 × 360.*r1.*b01.*clip/);
assert.match(clip.format,/分析版.*近似/);
assert.match(clip.verification,/生成时.*62 帧/);
assert.equal(describe({actual_start:0,actual_end:30}).kind,"整曲");
assert.equal(describe({actual_start:0,actual_end:29.9}).kind,"修订片段");
assert.equal(describe({kind:"preview",actual_start:0,actual_end:30}).kind,"局部快照");
assert.match(describe({kind:"preview"}).origin,/冻结草稿.*r1/);
assert.equal(describe({actual_start:12.04,actual_end:14.08}).requested,"");
for(const changes of [{actual_end:null},{actual_start:undefined},{actual_end:11},{actual_end:NaN}]){
  const info=describe(changes);
  assert.equal(info.range,"实际范围未记录");
  assert.equal(info.kind,"修订输出");
  assert.equal(info.requested,clip.requested);
}
for(const changes of [{status:"cancelled"},{media_check:undefined},{frames:undefined},
    {frames:61},{fps:60},{height:720},{media_check:{...media_check,audio_samples:0}}])
  assert.equal(describe(changes).verification,"");
const historic=describeOutput({id:"old"},300,String);
assert.doesNotMatch(historic.option,/undefined|null|NaN|整曲/);
assert.equal(historic.requested,"");
const links=outputDownloads([{id:"v2",raw_csv_url:"/raw/v2"}],"v2",base);
assert.equal(links[0][1],"/raw/v2");
assert.equal(links[1][1],base.video_url);
const extras={...base,baseline_csv_url:"/baseline",motion_csv_url:"/motion",motion_json_url:"/plan"};
const downloads=new Map(outputDownloads([],"b01",extras));
assert.equal(downloads.get("下载制作平滑基线"),"/baseline");
assert.equal(downloads.get("下载运动计划 CSV"),"/motion");
assert.equal(downloads.get("下载运动计划 JSON"),"/plan");
assert.equal(new Map(links).get("下载运动计划 CSV"),undefined);
const project={audio_sha256:"a".repeat(64)};
const system={id:"b01",raw_csv_url:"/raw?source_system=b01",alignment:"native",
  model_sha256:"b".repeat(64),raw_sha256:"c".repeat(64)};
const record={...base,...project,model_sha256:system.model_sha256,raw_sha256:system.raw_sha256,
  source_alignment:system.alignment};
assert.deepEqual(outputSource(project,[system],"b01",record),{same:true});
assert.deepEqual(outputSource(project,[system],"b00",record),
  {driver:"b01",url:"/raw?source_system=b01&render_id=clip"});
for(const key of ["audio_sha256","raw_sha256","model_sha256","source_alignment","source_system"]){
  for(const wrong of [undefined,"d".repeat(64)]){
    const source=outputSource(project,[system],"b00",{...record,[key]:wrong});
    assert.match(source.warning,/无法核对/);
    assert.equal(source.url,undefined);
  }
}
console.log("Output range, snapshot, nonstandard settings, evidence and download checks passed");
