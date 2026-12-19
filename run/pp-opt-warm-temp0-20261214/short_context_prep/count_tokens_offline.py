import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/srcds/Strata")
OUT = ROOT / "run/pp-opt-warm-temp0-20261214/short_context_prep"
OUT.mkdir(parents=True, exist_ok=True)
TOK_DIR = Path("/mnt/srcds/ai/iq3xxs-ud/tokenizer")
SEED = 20261208
FROZEN_SHA = "1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581"

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from needle_bench import haystack, CHARS_PER_TOKEN
import strata_tokenizer as ST
from serve.frontend import ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals

def build_doc_a(seed, doc_tokens):
    n = int(doc_tokens * CHARS_PER_TOKEN)
    base = seed % 20_000_000
    return haystack(n + base)[base:]

Q_A1 = ("\n\nWrite a detailed report of roughly 3,000 tokens (about 12,000 characters) "
        "describing the kinds of files that make up the text above, one paragraph per file type.")
Q_A1_read = "\n\nWrite a detailed report of roughly 3,000 tokens (about 12,000 characters) describing the kinds of files that make up the text above, one paragraph per file type."

vocab = json.loads((TOK_DIR / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
merges = (TOK_DIR / "merges.txt").read_text(encoding="utf-8").split("\n")
if merges and merges[-1] == "":
    merges = merges[:-1]
types = json.loads((TOK_DIR / "token_type.json").read_text(encoding="utf-8"))
tcfg = json.loads((TOK_DIR / "tokenizer.json").read_text(encoding="utf-8"))
tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
tpl = ChatTemplate(TOK_DIR / "chat_template.jinja")
literals = literal_tags(tuple(getattr(tok, "control_tokens", ())))

def count_msgs(msgs):
    marked, marked_tools, changed = mark_think_literals(msgs, None, literals)
    prompt = tpl.render(marked, tools=marked_tools, enable_thinking=False)
    plain = ()
    if changed:
        prompt, plain = unmark_think_literals(prompt, literals)
    if plain:
        ids = tok.encode(prompt, parse_special=True, plain=plain)
    else:
        ids = tok.encode(prompt, parse_special=True)
    return prompt, ids, changed, plain

def count_raw(text):
    return tok.encode(text, parse_special=True)

t0 = time.time()
doc_a = build_doc_a(SEED, 160000)
raw_text = doc_a + Q_A1
msgs = [{"role": "user", "content": raw_text}]
payload_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
sha_a = hashlib.sha256(doc_a.encode()).hexdigest()
print("payload_sha", payload_sha, "match", payload_sha == FROZEN_SHA, flush=True)
print("sha_a", sha_a, flush=True)
print("chars raw", len(raw_text), "doc_a chars", len(doc_a), "Q chars", len(Q_A1), flush=True)

raw_ids = count_raw(raw_text)
print("raw tokens (parse_special=True)", len(raw_ids), flush=True)
raw_ids_ns = tok.encode(raw_text, parse_special=False)
print("raw tokens (parse_special=False)", len(raw_ids_ns), flush=True)
print("raw has special ids diff?", raw_ids_ns != raw_ids, flush=True)
if raw_ids_ns != raw_ids:
    for j, (a, b) in enumerate(zip(raw_ids_ns, raw_ids)):
        if a != b:
            print(" first diff at", j, a, b, repr(tok.decode(raw_ids_ns[max(0,j-3):j+3])), repr(tok.decode(raw_ids[max(0,j-3):j+3])))
            break

prompt, ids, changed, plain = count_msgs(msgs)
print("rendered chars", len(prompt), "changed", changed, "plain spans", len(plain) if plain else 0, flush=True)
print("rendered tokens", len(ids), flush=True)
print("rendered prefix repr", repr(prompt[:120]), flush=True)
print("rendered suffix repr", repr(prompt[-120:]), flush=True)
print("char delta rendered-raw", len(prompt) - len(raw_text), "token delta", len(ids) - len(raw_ids), flush=True)

def special_counts(ids_list, label):
    from collections import Counter
    c = Counter(i for i in ids_list if tok.token_types and tok.token_types[i] in (3, 4))
    print(label, "special token instances", sum(c.values()), {tok.tokens[k]: v for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:20]}, flush=True)
    return c

rendered_naive_true = tok.encode(prompt, parse_special=True)
rendered_naive_false = tok.encode(prompt, parse_special=False)
print("rendered naive parse_special=True (no marking)", len(rendered_naive_true), flush=True)
print("rendered naive parse_special=False", len(rendered_naive_false), flush=True)
print("rendered server minus naive_true", len(ids) - len(rendered_naive_true), flush=True)
for j, (a, b) in enumerate(zip(ids, rendered_naive_true)):
    if a != b:
        print(" first server-vs-naive diff at", j, "server_id", a, "naive_id", b, "server_ctx", repr(tok.decode(ids[max(0,j-2):j+6])), "naive_ctx", repr(tok.decode(rendered_naive_true[max(0,j-2):j+6])))
        break
lit_info = {}
for lit in ("<tool_call>", "</tool_call>", "</think>", "<think>", "<|image_pad|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<tool_response>", "</tool_response>"):
    n_raw = raw_text.count(lit)
    if n_raw:
        pt = tok.encode(lit, parse_special=True, plain=((0, len(lit)),))
        lit_info[lit] = {"count_in_raw": n_raw, "plain_tokens_standalone": len(pt), "plain_token_texts": [tok.decode([x]) for x in pt], "extra_vs_one_special": len(pt) - 1}
        print("literal", lit, lit_info[lit], flush=True)

sc_raw = special_counts(raw_ids, "raw")
sc_ren = special_counts(ids, "rendered")

task_b = []
for dt in (8000, 16000, 32000, 64000):
    small = dt // 2
    d = build_doc_a(SEED, dt)
    rt = d + Q_A1
    m = [{"role": "user", "content": rt}]
    p, i2, ch2, pl2 = count_msgs(m)
    r2 = count_raw(rt)
    row = {"doc_tokens": dt, "small_doc_tokens": small, "doc_a_chars": len(d), "raw_chars": len(rt),
           "rendered_chars": len(p), "raw_tokens": len(r2), "rendered_tokens": len(i2),
           "raw_minus_nominal": len(r2) - dt, "rendered_minus_nominal": len(i2) - dt,
           "rendered_minus_raw": len(i2) - len(r2), "changed": bool(ch2)}
    task_b.append(row)
    print(row, flush=True)

leg = json.loads((ROOT / "run/pp-opt-isolated-20261212/runs/part3b_b_scan_policy_off_2_retry/records/A1/leg.json").read_text())
result = {
  "method": {
    "builder": "tools/needle_bench.py:30 CHARS_PER_TOKEN=3.2, :33 haystack; build_documents formula run/pp-opt-isolated-20261212-nopark/phase0_window.py:976-989 (n=int(doc_tokens*3.2), base=seed%20000000, doc_a=haystack(n+base)[base:]); small_doc_tokens only feeds doc_s/doc_a_edit/doc_ab_b (:989-993), not doc_a",
    "question": "phase0_window.py:1003-1004 Q_A1; message :1079 doc_a+Q_A1",
    "warm_payload": "run/pp-opt-warm-temp0-20261214/run_warm_temp0.py:277-279 build_msgs, :286-288 sha256(json.dumps(msgs,sort_keys=True)) vs FROZEN :29",
    "server_render": "run/pp-opt-isolated-20261212-nopark/serve/server.py:6267-6275 render_prompt plain path (effort_end False at :5237, only set :11235 if effort_end_args :4007 non-None i.e. config effort_position=end; frozen window-config has no effort_position), kwargs enable_thinking=False from phase0_window.py:2511-2513; ChatTemplate.render default add_generation_prompt=True serve/frontend.py:57",
    "server_encode": "server.py:6285-6299 encode_prompt: mark_think_literals (:6291) with self.literals=literal_tags(control_tokens) (:5218), render, unmark if changed, tok.encode(parse_special=True, plain=...) (:6298-6299); PromptEncoder :6296-6297 noted equal to full encode",
    "tokenizer_load": "server.py:10961-10971 vocab/merges/types/tokenizer.json -> ST.Tokenizer(tokens, merges, types, pre, special_ids); tools/strata_tokenizer.py:100 class, :321 encode",
    "template_pack": "/mnt/srcds/ai/iq3xxs-ud/tokenizer/chat_template.jinja user turn :112, generation prompt :176-179 (enable_thinking false -> <think>\n\n</think>\n\n)",
    "imports_note": "phase0_window and run_warm_temp0 NOT imported (run_warm_temp0.py:38-40 imports frozen phase0_window which loads ab9_driver at import, phase0_window.py:66-70; both have mains). Rebuilt payload via needle_bench+formula, byte-identical check = payload sha. serve/frontend.py imported: no __main__, import-time only constants/logging (frontend.py:40,50,57,279,353,386).",
    "reused": "tools/strata_tokenizer.py Tokenizer.encode, tools/needle_bench.py haystack/CHARS_PER_TOKEN, serve/frontend.py ChatTemplate+literal helpers. Existing tools checked: run/pp-opt-warm-temp0-20261214/verify_payload.py (payload sha only, no token counts, imports frozen phase0_window), tools/canonical_xcheck.py and tools/sess_token_compare.py (session/token compare, not a standalone prompt counter). No existing offline raw+rendered counter fit; this script is new.",
  },
  "hash_check": {"payload_sha256": payload_sha, "expected": FROZEN_SHA, "match": payload_sha == FROZEN_SHA,
                 "leg_payload_sha256": leg.get("payload_sha256"), "log20261212_prefix_ok": FROZEN_SHA.startswith("1f070796") and FROZEN_SHA.endswith("7581"),
                 "sha_a": sha_a},
  "task_a": {"doc_tokens": 160000, "small_doc_tokens": 80000,
             "doc_a_chars": len(doc_a), "raw_chars": len(raw_text), "raw_tokens_parse_special_true": len(raw_ids),
             "raw_tokens_parse_special_false": len(raw_ids_ns),
             "rendered_chars": len(prompt), "rendered_tokens": len(ids),
             "char_delta_rendered_minus_raw": len(prompt)-len(raw_text),
             "token_delta_rendered_minus_raw": len(ids)-len(raw_ids),
             "expected_raw_tokens": 154722, "expected_rendered_tokens_engine": 154734,
             "engine_prompt_chars_leg": leg.get("prompt_chars"), "engine_prompt_tokens_leg": leg.get("prompt_tokens"),
             "mark_changed": bool(changed), "plain_spans": len(plain) if plain else 0,
             "rendered_naive_parse_special_true": len(rendered_naive_true),
             "rendered_naive_parse_special_false": len(rendered_naive_false),
             "server_minus_naive_true": len(ids) - len(rendered_naive_true),
             "raw_special_instances": int(sum(sc_raw.values())), "rendered_special_instances": int(sum(sc_ren.values())),
             "literals_in_raw": lit_info,
             "rendered_prefix": prompt[:200], "rendered_suffix": prompt[-200:]},
  "task_b": task_b,
  "seconds": round(time.time()-t0, 2),
}
(OUT / "token_count_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print("WROTE", OUT / "token_count_results.json", flush=True)
