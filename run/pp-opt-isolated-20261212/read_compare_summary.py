import json
for s in (1, 2, 3):
    d = json.load(open(f"runs/part3b_stage{s}_compare.json"))
    top = {k: v for k, v in d.items() if k not in ("runs",)}
    print(f"=== STAGE {s} top-level ===")
    print(json.dumps(top, indent=1))
    for run in d["runs"]:
        m = run["metrics"]
        print(f"run {run['name']}: prompt_tok_s={m['prompt_tok_s']} gen_tok_s={m['gen_tok_s']} gen_len={m['gen_len']} tok_per_window={m['tokens_per_window']} draft={run.get('draft_accept_pct')}% health={run['health']['verdict']} engine={run['engine_sha256'][:16]}")
    print()
