
const fs = require("fs");
const ev = "/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/boundary_capture_staged_engine_draft_on_2/helper_mt_min_cpu0_retry";
function logText(name){ return fs.readFileSync(ev + "/records/leg_" + name + ".engine-log.txt").toString("latin1").split(String.fromCharCode(0)).join(" "); }
function gctx(name){
  const text = logText(name);
  const events = [];
  let curChunk = null, curTok = null;
  for (const line of text.split("\n")){
    if (line.includes("GDN_HASH")) { events.push("G@" + (curChunk==null?"?":curChunk) + "t" + (curTok==null?"?":curTok)); continue; }
    const m = line.match(/prefill timing: chunk (\d+) tokens (\d+)/);
    if (m) { curChunk = m[1]; events.push("C" + m[1]); continue; }
    const t = line.match(/prefill timing: (\d+) tokens, GPU timeline/);
    if (t) { curTok = t[1]; events.push("T" + t[1]); continue; }
  }
  return events;
}
function gdnOnly(name){
  const text = logText(name);
  return text.split("\n").filter(l=>l.includes("GDN_HASH")).map(l=>l.split("GDN_HASH")[1].trim().split(/ +/));
}
const w = gdnOnly("warmup"), r1 = gdnOnly("warm_repeat_1"), r2 = gdnOnly("warm_repeat_2");
const ctxW = gctx("warmup"), ctx1 = gctx("warm_repeat_1"), ctx2 = gctx("warm_repeat_2");
function firstDiff(a,b){ for(let i=0;i<Math.min(a.length,b.length);i++) if(a[i]!==b[i]) return [i,a[i],b[i]]; return [null,null,null]; }
console.log("event-stream lengths (T/C/G interleaved):", ctxW.length, ctx1.length, ctx2.length);
console.log("G-context-only r1 first 30:", JSON.stringify(ctx1.slice(0,30)));
console.log("G-context-only r2 first 30:", JSON.stringify(ctx2.slice(0,30)));
console.log("G-context-only w  first 30:", JSON.stringify(ctxW.slice(0,30)));
console.log("r1_vs_r2 G context first diff (idx,r1,r2):", firstDiff(ctx1, ctx2));
console.log("warmup_vs_r1 G context first diff (idx,w,r1):", firstDiff(ctxW, ctx1));
const hcs = (g)=>g.map(h=>h.length).join(",");
console.log("hash-count seq identical r1==r2:", hcs(r1)===hcs(r2), " w==r1:", hcs(w)===hcs(r1));
console.log("hash-count seq r1:", hcs(r1).slice(0,80));
console.log("r1 line0 first 8 hashes:", r1[0].slice(0,8).join(" "));
console.log("r2 line0 first 8 hashes:", r2[0].slice(0,8).join(" "));
console.log("w  line0 first 8 hashes:", w[0].slice(0,8).join(" "));
for (const [nm,a,b] of [["w_vs_r1",w,r1],["r1_vs_r2",r1,r2],["w_vs_r2",w,r2]]){
  let matching=0; const blocks=[];
  for(let k=0;k<Math.min(a.length,b.length);k++){
    if(a[k].join()==b[k].join()){matching++; continue;}
    let d=[]; for(let i=0;i<Math.min(a[k].length,b[k].length);i++) if(a[k][i]!==b[k][i]) d.push(i);
    blocks.push({k, nDiff:d.length, firstDiff:(d[0]===undefined?null:d[0])});
  }
  console.log(nm, "matchingOrdinals:", matching, "/", Math.min(a.length,b.length), "mismatchedOrdinals(first8):", JSON.stringify(blocks.slice(0,8)));
}
let b0=0, b0w=0; for(let k=0;k<40;k++){ if(r1[k][0]===r2[k][0]) b0++; if(w[k][0]===r1[k][0]) b0w++; }
console.log("r1_vs_r2 block0 matches:", b0, "/40 ; w_vs_r1 block0 matches:", b0w, "/40");
