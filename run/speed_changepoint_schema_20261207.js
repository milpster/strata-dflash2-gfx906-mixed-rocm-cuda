
const { Database } = require("bun:sqlite");
const D = "/home/srcds/.local/share/opencode2/opencode.db";
const db = new Database(D, { readonly: true });
for (const t of ["session_message","session_part"]) {
  const r = db.query("SELECT sql FROM sqlite_master WHERE name=?").get(t);
  console.log("=== "+t+" ===");
  console.log(r ? r.sql : "MISSING");
  console.log("");
}
// sample one assistant llamacpp row
const row = db.query("SELECT * FROM session_message WHERE type='assistant' ORDER BY time_created DESC LIMIT 1").get();
console.log("sample msg keys:", Object.keys(row));
const d = JSON.parse(row.data);
console.log("data keys:", Object.keys(d));
console.log("model:", JSON.stringify(d.model));
console.log("time:", JSON.stringify(d.time));
console.log("tokens:", JSON.stringify(d.tokens));
