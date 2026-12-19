Part B ordered list: BUILT from her published run plus the official v6 dataset.

Path taken: STEP 1 succeeded. Two of three allowed network attempts used.
1. https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/resolve/9e1acb67fc6909cb568a539173da19e24df133e8/eval_flash_full/livecodebench_v6_T1.jsonl returned HTTP 200, 16260586 bytes, sha256 d0fdef6dd176f26900218bce6bfe005cad585e58177139a3c6ea7e0036d0176c: matches the pin exactly.
2. Repo tree listing shows 20 entries and no prompt or question file, so problem texts are not published with her results.
Her file holds 175 item records plus one summary record. text is her completion, not the problem, so the plan's text match is impossible from her artifact alone. The summary (n 175, passed 136, cap_hits 30, avg_tokens 26264.9) matches my recomputation exactly.

Ids therefore come from the official set the grading lane delivered: datasets/lcb_test6.jsonl, 175 rows, sha256 bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5, LiveCodeBench commit 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24.

Join: positional, her item i to official row i. Evidence: row 0 is 9x9 Sum, the problem her item 0 solves; 133 of 175 items show a distinctive problem token in her completion against 43 at a plus-7 offset control; the 42 items without one were spot checked and match. Confidence: 72 confirmed, 61 strong, 42 positional, 0 unmatched, 0 ambiguous.

Ordering deviates from the fallback in one way only: since her per-item data exists, the list uses the plan's recommended rule, all 175 items with her 39 one-pass failures first, then her 136 passes, each group in her file order. Ascending question_id was not used, but the full set is present so the prefix rule is unaffected.

Provenance caveat: grading/fetch_lcb_v6.py writes datasets/livecodebench_v6_test.jsonl, yet the file on disk is lcb_test6.jsonl, so it arrived by another route. Its recorded sha256 is what the freeze must carry.

Freeze still needs: both arms' engine and helper shas, the request block as sent, prompt rendering and extraction rules, grader command lines, sandbox limits, and a hash of plan sections 8.3 and 8.4.
