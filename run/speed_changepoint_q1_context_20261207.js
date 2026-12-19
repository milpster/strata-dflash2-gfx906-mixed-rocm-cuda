
const { Database } = require("bun:sqlite");
const db = new Database("/home/srcds/.local/share/opencode2/opencode.db", { readonly: true });
const TZ="Europe/Berlin";
function lp(ms){const f=new Intl.DateTimeFormat("en-CA",{timeZone:TZ,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",hour12:false});return Object.fromEntries(f.formatToParts(new Date(ms)).filter(x=>x.type!=="literal").map(x=>[x.type,x.value]));}
const cutoff=Date.now()-15*86400e3;
const rows=db.query("SELECT data FROM session_message WHERE type='assistant' AND time_created>=? AND data LIKE '%llamacpp%'").all(cutoff);
const turns=[];
for(const r of rows){const d=JSON.parse(r.data),m=d.model||{},t=d.time||{},tk=d.tokens||{};
 if(m.providerID!=="llamacpp")continue;
 if(!(t.created&&t.firstToken&&t.completed))continue;
 const gen=(t.completed-t.firstToken)/1000, infill=(t.firstToken-t.created)/1000, out=tk.output, inp=tk.input;
 if(gen>600||infill>180||out==null||out<50)continue;
 turns.push({ts:t.created,day:lp(t.created).year+"-"+lp(t.created).month+"-"+lp(t.created).day,
  hour:lp(t.created).hour,rate:out/gen,out,inp:inp||0,infill});}
function pct(a,p){if(!a.length)return null;const s=[...a].sort((x,y)=>x-y);return s[Math.min(s.length-1,Math.floor(p*s.length))];}
const today="2026-12-07";
// context band comparable to 80k benchmark
console.log("TODAY per-hour, context band 40k-160k input tokens (closest to 80k bench):");
console.log("hour  n   p50_tok/s p90_tok/s  p50_in");
const band=turns.filter(t=>t.day===today&&t.inp>=40000&&t.inp<=160000);
for(const h of [...new Set(band.map(t=>t.hour))].sort()){
 const a=band.filter(t=>t.hour===h);
 console.log(h+"   "+String(a.length).padStart(2)+"  "+pct(a.map(x=>x.rate),.5).toFixed(1).padStart(8)+"  "+pct(a.map(x=>x.rate),.9).toFixed(1).padStart(8)+"  "+Math.round(pct(a.map(x=>x.inp),.5)));
}
console.log("\nRATE vs INPUT-CONTEXT bucket (today, all hours):");
const edges=[[0,20000],[20000,40000],[40000,80000],[80000,120000],[120000,200000],[200000,9e9]];
for(const [lo,hi] of edges){const a=turns.filter(t=>t.day===today&&t.inp>=lo&&t.inp<hi);
 if(!a.length)continue; console.log(lo+"-"+hi+": n="+a.length+" p50="+pct(a.map(x=>x.rate),.5).toFixed(1)+" p90="+pct(a.map(x=>x.rate),.9).toFixed(1));}
console.log("\nAgent turns today 17:00-17:59 and 22:00-22:59 (out, in, gen_s, tok/s):");
for(const t of turns.filter(t=>t.day===today&&(t.hour==="17"||t.hour==="22")).sort((a,b)=>a.ts-b.ts)){
 console.log("  "+new Date(t.ts).toISOString().slice(11,19)+" out="+t.out+" in="+t.inp+" gen="+((t.out/t.rate).toFixed(1))+"s rate="+t.rate.toFixed(1));}
