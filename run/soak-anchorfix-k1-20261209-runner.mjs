// soak-anchorfix-k1 runner: stateful conversations + fresh prompts against local prod.
// Usage from Code Mode: const m = await import(path); await m.run(1);
const URL = "http://127.0.0.1:8009/v1/chat/completions";
const MODEL = "swift-1.5-ud-iq3xxs-managed";
const P = "/mnt/srcds/Strata/run/soak-anchorfix-k1-20261209-prompts.json";
const ST = "/mnt/srcds/Strata/run/soak-anchorfix-k1-20261209-state.json";
const NOTES = "/mnt/srcds/Strata/run/soak-anchorfix-k1-20261209-notes.txt";

async function loadJson(p, fallback) {
  try { return JSON.parse(await Bun.file(p).text()); } catch { return fallback; }
}

async function chat(messages, maxTokens) {
  const t0 = Date.now();
  const r = await fetch(URL, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages, max_tokens: maxTokens, temperature: 0.7 }),
  });
  const j = await r.json();
  return {
    ms: Date.now() - t0,
    status: r.status,
    usage: j.usage,
    finish: j.choices?.[0]?.finish_reason,
    content: j.choices?.[0]?.message?.content ?? "",
    head: (j.choices?.[0]?.message?.content ?? "").slice(0, 90),
  };
}

export async function run(batch) {
  const prompts = await loadJson(P, null);
  if (!prompts) throw new Error("prompts file missing");
  const st = await loadJson(ST, { convA: [], convB: [], freshUsed: 0, done: [] });
  const lines = ["BATCH " + batch];
  const out = { batch, results: [] };

  async function step(label, convo, userText, maxTokens, key) {
    const msgs = convo.messages.concat([{ role: "user", content: userText }]);
    const res = await chat(msgs, maxTokens);
    convo.messages = msgs.concat([{ role: "assistant", content: res.content }]);
    const line = label + ": " + res.ms + "ms status=" + res.status +
      " pt=" + (res.usage && res.usage.prompt_tokens) +
      " ct=" + (res.usage && res.usage.completion_tokens) +
      " cached=" + (res.usage && res.usage.prompt_tokens_details && res.usage.prompt_tokens_details.cached_tokens) +
      " finish=" + res.finish;
    lines.push(line);
    out.results.push({ label, ms: res.ms, status: res.status, usage: res.usage, finish: res.finish, head: res.head });
    return res;
  }

  const aTurn = Math.floor(st.done.filter(d => d.startsWith("A")).length);
  const bTurn = Math.floor(st.done.filter(d => d.startsWith("B")).length);
  const fTurn = st.freshUsed;

  if (aTurn < prompts.convA.length)
    await step("A" + (aTurn + 1), st.convA, prompts.convA[aTurn], 192, "A");
  if (bTurn < prompts.convB.length)
    await step("B" + (bTurn + 1), st.convB, prompts.convB[bTurn], 192, "B");
  if (fTurn < prompts.fresh.length) {
    const fr = await step("F" + (fTurn + 1), { messages: [] }, prompts.fresh[fTurn], 256, "F");
    st.freshUsed = fTurn + 1;
  }
  st.done.push("A" + (aTurn + 1), "B" + (bTurn + 1));
  if (fTurn < prompts.fresh.length) st.done.push("F" + (fTurn + 1));

  lines.push("");
  const old = await Bun.file(NOTES).text().catch(() => "");
  await Bun.write(NOTES, old + lines.join("\n"));
  await Bun.write(ST, JSON.stringify(st));
  return out;
}
