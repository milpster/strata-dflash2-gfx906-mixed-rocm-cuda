
const { Database } = require("bun:sqlite");
const db = new Database("/home/srcds/.local/share/opencode2/opencode.db", { readonly: true });
// all types present
console.log("types:", db.query("SELECT type, COUNT(*) n FROM session_message GROUP BY type").all().map(r=>r.type+":"+r.n).join(", "));
// llamacpp assistant rows: sample 3, field shapes
const rows = db.query("SELECT id,time_created,data FROM session_message WHERE type='assistant' AND data LIKE '%llamacpp%' ORDER BY time_created DESC LIMIT 3").all();
for (const r of rows) {
  const d = JSON.parse(r.data);
  console.log("---", r.id.slice(-12), new Date(r.time_created).toISOString());
  console.log("  model:", JSON.stringify(d.model));
  console.log("  timeKeys:", d.time?Object.keys(d.time):null, "time:", JSON.stringify(d.time));
  console.log("  tokens:", JSON.stringify(d.tokens));
  console.log("  agent:", d.agent);
}
// how many llamacpp assistant rows total and time.completed presence
let n=0, nc=0, ntok=0;
const all = db.query("SELECT data FROM session_message WHERE type='assistant' AND data LIKE '%\"providerID\":\"llamacpp\"%'").all();
for (const r of all) { n++; const d=JSON.parse(r.data); if (d.time&&d.time.completed) nc++; if (d.tokens) ntok++; }
console.log("llamacpp assistant rows:", n, "with time.completed:", nc, "with tokens:", ntok);
