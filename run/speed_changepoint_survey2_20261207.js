
const { Database } = require("bun:sqlite");
const db = new Database("/home/srcds/.local/share/opencode2/opencode.db", { readonly: true });
console.log("now:", new Date().toString(), "| TZ:", process.env.TZ || Intl.DateTimeFormat().resolvedOptions().timeZone);
const min = db.query("SELECT MIN(time_created) mn, MAX(time_created) mx FROM session_message WHERE type='assistant' AND data LIKE '%llamacpp%'").get();
console.log("range:", new Date(min.mn).toString(), "->", new Date(min.mx).toString());
// model id distribution last 14 days
const cutoff = Date.now() - 14*86400e3;
const rows = db.query("SELECT data, time_created FROM session_message WHERE type='assistant' AND time_created>=? AND data LIKE '%llamacpp%'").all(cutoff);
const models={}, variants={};
for(const r of rows){const d=JSON.parse(r.data); const m=d.model||{}; models[m.id]=(models[m.id]||0)+1; variants[m.variant]=(variants[m.variant]||0)+1;}
console.log("model ids (14d):", JSON.stringify(models));
console.log("variants (14d):", JSON.stringify(variants));
