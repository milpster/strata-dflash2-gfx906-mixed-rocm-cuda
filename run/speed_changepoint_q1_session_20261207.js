
const { Database } = require("bun:sqlite");
const db = new Database("/home/srcds/.local/share/opencode2/opencode.db", { readonly: true });

const TZ = "Europe/Berlin";
function localParts(ms){
  const d = new Date(ms);
  // format in TZ
  const fmt = new Intl.DateTimeFormat("en-CA",{timeZone:TZ,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",hour12:false});
  const p = Object.fromEntries(fmt.formatToParts(d).filter(x=>x.type!=="literal").map(x=>[x.type,x.value]));
  return p;
}
function dayKey(ms){const p=localParts(ms);return p.year+"-"+p.month+"-"+p.day;}
function hourKey(ms){const p=localParts(ms);return p.year+"-"+p.month+"-"+p.day+" "+p.hour;}

const cutoff = Date.now() - 15*86400e3;
const rows = db.query("SELECT id,time_created,data FROM session_message WHERE type='assistant' AND time_created>=? AND data LIKE '%llamacpp%'").all(cutoff);

const turns=[];
let drop_noComplete=0, drop_long=0, drop_infill=0, drop_tiny=0, drop_small=0;
for(const r of rows){
  const d=JSON.parse(r.data);
  const m=d.model||{}; const t=d.time||{}; const tk=d.tokens||{};
  if(m.providerID!=="llamacpp") continue;
  if(!(t.created&&t.firstToken&&t.completed)){drop_noComplete++;continue;}
  const gen=(t.completed-t.firstToken)/1000;
  const infill=(t.firstToken-t.created)/1000;
  const out=tk.output;
  if(gen>600){drop_long++;continue;}
  if(infill>180||infill<0){drop_infill++;continue;}
  if(out==null){drop_tiny++;continue;}
  if(out<50){drop_small++;continue;}
  turns.push({ts:t.created, day:dayKey(t.created), hour:hourKey(t.created), model:m.id, variant:m.variant,
    gen, infill, out, rate: out/gen, inTok: tk.input, cacheRead:(tk.cache||{}).read||0});
}
function pct(a,p){if(!a.length)return null;const s=[...a].sort((x,y)=>x-y);return s[Math.min(s.length-1,Math.floor(p*s.length))];}
function fmt(x,n=1){return x==null?"-":x.toFixed(n);}

console.log("turn filtering: kept", turns.length, "| noComplete",drop_noComplete,"| >600s",drop_long,"| infill>180s",drop_infill,"| noTokens",drop_tiny,"| out<50",drop_small);
console.log("");

// ---- Q1a: today per-hour ----
const today = dayKey(Date.now());
console.log("TODAY ("+today+" local) per-hour, kept turns:", turns.filter(t=>t.day===today).length);
console.log("hour  n   p50_tok/s p90_tok/s  p50_out  p50_gen_s  p50_infill_s  variants(model mix)");
const byHour={};
for(const t of turns.filter(t=>t.day===today)){(byHour[t.hour]=byHour[t.hour]||[]).push(t);}
for(const h of Object.keys(byHour).sort()){
  const a=byHour[h]; const rates=a.map(x=>x.rate);
  const varmix={}; for(const x of a){varmix[x.variant]=(varmix[x.variant]||0)+1;}
  console.log(h.slice(11)+"  "+String(a.length).padStart(3)+"  "+fmt(pct(rates,.5)).padStart(7)+"  "+fmt(pct(rates,.9)).padStart(7)+"  "+String(Math.round(pct(a.map(x=>x.out),.5))).padStart(6)+"  "+fmt(pct(a.map(x=>x.gen),.5)).padStart(8)+"  "+fmt(pct(a.map(x=>x.infill),.5)).padStart(10)+"   "+JSON.stringify(varmix));
}

// ---- Q1b: day by day ----
console.log("");
console.log("DAY SERIES last 14 days (p50/p90 decode tok/s from output/(completed-firstToken))");
console.log("date        n   p50_tok/s p90_tok/s  p10_tok/s  p50_out  p50_infill_s  variants");
const byDay={};
for(const t of turns){(byDay[t.day]=byDay[t.day]||[]).push(t);}
for(const dd of Object.keys(byDay).sort()){
  const a=byDay[dd]; const rates=a.map(x=>x.rate);
  const varmix={}; for(const x of a){varmix[x.variant]=(varmix[x.variant]||0)+1;}
  console.log(dd.padEnd(11)+String(a.length).padStart(4)+"  "+fmt(pct(rates,.5)).padStart(8)+"  "+fmt(pct(rates,.9)).padStart(8)+"  "+fmt(pct(rates,.1)).padStart(8)+"  "+String(Math.round(pct(a.map(x=>x.out),.5))).padStart(7)+"  "+fmt(pct(a.map(x=>x.infill),.5)).padStart(11)+"   "+JSON.stringify(varmix));
}
