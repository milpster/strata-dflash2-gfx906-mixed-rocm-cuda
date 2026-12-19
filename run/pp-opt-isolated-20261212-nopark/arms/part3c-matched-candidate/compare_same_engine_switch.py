#!/usr/bin/env python3
"""Same-binary, environment-only A_pre -> B -> A_post verdict (Part 3C SIMT modes).

Read-only. Loads the legacy bracket reader
(/home/srcds/.local/share/opencode/files/scripts/compare_strata_bracket_runs.py)
with runpy.run_path and calls its load_run(); prints the reader's sha256.
Nothing inside a run directory is written; --json writes exactly one JSON
object to OUTPATH (rejected if OUTPATH lies inside a run directory).

CLI:
  compare_same_engine_switch.py --switch NAME --a-value V --b-value V \
      --expect-engine-sha SHA --max-tokens N <A_pre> <B> <A_post> \
      [--json OUTPATH] [--engagement-regex REGEX]

REGEX needs a {value} placeholder; default:
  qsa select: FP32 tiled scorer \(STRATA_SELECT_SIMT={value}\)

HARD checks (any failure exits non-zero, never PASS): evidence_class
isolated_bracket_a1 and screening_a1 not True; hashed engine sha equals
--expect-engine-sha in all three runs; token ids non-empty;
tokens_txt_matches_token_ids is True; stored_token_sha256 equals
token_sha256; serve_lines == 1; decode_timing_lines == 1; windows and avg_T
present; windows + draft_accepted == gen_len per run; draft_total > 0 and
0 <= draft_accepted <= draft_total; prompt_tokens equal across runs and
payload_sha256 equal across legs; window-config env[switch] equals each leg's
value; B's engine log matches the engagement regex with the b-value, every
A leg matches its own engagement regex with its a-value, and an A leg with
a-value 0 must not match the b-value line; A_pre ids identical to A_post ids
(A_BRACKET_DIVERGED, fatal).

RECORDED outcomes (reported, never fatal, per the Part 3C Oracle ruling):
B-vs-A token divergence with first_diff_index and common prefix length.
STRATA_SELECT_SIMT is NOT prefill-only: qsa_select is also called from decode
paths (verify.cpp:2179, :2372, layer.cpp:1314 with fast select) and modes 1/2
use a different summation order (qsa_select.cu:2215-2217), so a B leg may
legitimately produce different token ids, gen_len and window counts. Equal
decode work (windows, draft_total, draft_accepted, gen_len) across all three
runs is likewise recorded: it is a precondition for a valid speed claim, not
a correctness gate; the parent decides which comparison is a valid speed
claim.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

READER_PATH = Path(
    "/home/srcds/.local/share/opencode/files/scripts/compare_strata_bracket_runs.py")
DEFAULT_ENGAGEMENT = r"qsa select: FP32 tiled scorer \(STRATA_SELECT_SIMT={value}\)"
CODE_A_BRACKET = 1
CODE_HARD = 2
ORACLE_NOTE = ("cross-mode divergence is an expected recorded outcome per the "
               "Part 3C Oracle ruling (STRATA_SELECT_SIMT is not prefill-only; "
               "qsa_select is also called from decode paths verify.cpp:2179 :2372 "
               "layer.cpp:1314; modes 1/2 use a different summation order "
               "qsa_select.cu:2215-2217), not a failure")


def load_reader():
    import runpy
    module = runpy.run_path(str(READER_PATH))
    return module["load_run"], hashlib.sha256(READER_PATH.read_bytes()).hexdigest()


def leg_json_of(run_dir):
    records = Path(run_dir) / "records"
    leg_path = records / "A1" / "leg.json"
    if not leg_path.is_file():
        candidates = sorted(records.glob("*/leg.json"))
        leg_path = candidates[0] if candidates else None
    if leg_path is None or not leg_path.is_file():
        return {}
    return json.loads(leg_path.read_text(encoding="utf-8", errors="replace"))


def engine_log_of(run_dir):
    records = Path(run_dir) / "records"
    log_path = records / "A1" / "engine.log.txt"
    if not log_path.is_file():
        candidates = sorted(records.glob("*/engine.log.txt"))
        log_path = candidates[0] if candidates else None
    if log_path is None or not log_path.is_file():
        return ""
    return log_path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")


def window_env_of(run_dir):
    path = Path(run_dir) / "window-config.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8", errors="replace")).get("env") or {}


def engagement_regex(template, value):
    return re.compile(template.replace("{value}", re.escape(str(value))))


def engagement_of(run, template, switch, a_value, b_value):
    env = window_env_of(run["path"])
    text = engine_log_of(run["path"])
    value = a_value if run["role"] in ("A_pre", "A_post") else b_value
    return {
        "env_state": "absent" if env is None else "present",
        "env_actual": None if env is None else env.get(switch),
        "expected_env_value": value,
        "line_present_expected_value": bool(engagement_regex(template, b_value).search(text)),
        "line_present_actual_value": bool(engagement_regex(template, value).search(text)),
    }


def diff_stats(ids_a, ids_b):
    common = 0
    for a, b in zip(ids_a, ids_b):
        if a != b:
            break
        common += 1
    identical = ids_a == ids_b
    return {
        "identical": identical,
        "common_prefix_len": common,
        "first_diff_index": None if identical else common,
        "id_a_at_first_diff": None if identical else ids_a[common] if common < len(ids_a) else None,
        "id_b_at_first_diff": None if identical else ids_b[common] if common < len(ids_b) else None,
        "len_a": len(ids_a),
        "len_b": len(ids_b),
        "note": ORACLE_NOTE,
    }


def add_hard(problems, label, detail, ok):
    if not ok:
        problems.append((label, detail, CODE_HARD))
    return ok


def speed_block(runs, key):
    values = [run["metrics"][key] for run in runs]
    if not all(isinstance(v, (int, float)) for v in values) or values[0] + values[2] == 0:
        return {"per_leg": values, "a_mean": None, "b_minus_a_mean": None, "pct": None}
    a_mean = (values[0] + values[2]) / 2
    delta = values[1] - a_mean
    return {"per_leg": values, "a_mean": round(a_mean, 4),
            "b_minus_a_mean": round(delta, 4), "pct": round(100 * delta / a_mean, 4)}


def render_table(headers, rows):
    cells = [["-" if cell is None else str(cell) for cell in row] for row in rows]
    widths = [max([len(str(headers[i]))] + [len(row[i]) for row in cells])
              for i in range(len(headers))]
    out = ["  ".join(str(h).ljust(w) for h, w in zip(headers, widths)),
           "  ".join("-" * w for w in widths)]
    for row in cells:
        out.append("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--switch", required=True)
    parser.add_argument("--a-value", required=True)
    parser.add_argument("--b-value", required=True)
    parser.add_argument("--expect-engine-sha", required=True)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--engagement-regex", default=DEFAULT_ENGAGEMENT)
    parser.add_argument("--json", dest="json_out", default=None)
    parser.add_argument("runs", nargs=3)
    args = parser.parse_args(argv)
    if "{value}" not in args.engagement_regex:
        print("--engagement-regex must contain a {value} placeholder", file=sys.stderr)
        return 2

    load_run, reader_sha256 = load_reader()
    runs = []
    for role, directory in zip(("A_pre", "B", "A_post"), args.runs):
        run = load_run(directory)
        leg = leg_json_of(directory)
        run["role"] = role
        run["path"] = str(directory)
        run["payload_sha256"] = leg.get("payload_sha256")
        run["mem"] = leg.get("mem")
        run["engagement"] = engagement_of(run, args.engagement_regex, args.switch,
                                          args.a_value, args.b_value)
        runs.append(run)

    problems = []
    for run in runs:
        add_hard(problems, "EVIDENCE_CLASS_NOT_ISOLATED",
                 f"{run['role']}: evidence_class={run['evidence_class']!r}, "
                 "need isolated_bracket_a1",
                 run["evidence_class"] == "isolated_bracket_a1")
        add_hard(problems, "SCREENING_LEG_FORBIDDEN",
                 f"{run['role']}: screening_a1 is True", run["screening_a1"] is not True)
        add_hard(problems, "ENGINE_SHA_MISMATCH",
                 f"{run['role']}: engine sha {run['engine_sha256']} != expected "
                 f"{args.expect_engine_sha}",
                 bool(run["engine_sha256"])
                 and run["engine_sha256"].startswith(args.expect_engine_sha))
        add_hard(problems, "EMPTY_TOKENS", f"{run['role']}: no token IDs",
                 run["token_ids_count"] > 0)
        add_hard(problems, "TOKENS_TXT_MISMATCH",
                 f"{run['role']}: tokens.txt does not match token_ids "
                 f"({run['tokens_txt_matches_token_ids']})",
                 run["tokens_txt_matches_token_ids"] is True)
        add_hard(problems, "STORED_SHA_MISMATCH",
                 f"{run['role']}: stored {run['stored_token_sha256']} != computed "
                 f"{run['token_sha256']}",
                 run["stored_token_sha256"] == run["token_sha256"])
        add_hard(problems, "SERVE_LINES", f"{run['role']}: serve_lines={run['serve_lines']}, need 1",
                 run["serve_lines"] == 1)
        add_hard(problems, "DECODE_TIMING_LINES",
                 f"{run['role']}: decode_timing_lines={run['decode_timing_lines']}, need 1",
                 run["decode_timing_lines"] == 1)
        add_hard(problems, "MISSING_DECODE_TIMING",
                 f"{run['role']}: windows={run['metrics']['windows']} "
                 f"avg_T={run['metrics']['avg_T']}",
                 run["metrics"]["windows"] is not None
                 and run["metrics"]["avg_T"] is not None)
        windows = run["metrics"]["windows"]
        draft_total = run["metrics"]["draft_total"]
        draft_accepted = run["metrics"]["draft_accepted"]
        add_hard(problems, "ROW_IDENTITY",
                 f"{run['role']}: windows {windows} + draft_accepted {draft_accepted} != gen_len "
                 f"{run['metrics']['gen_len']}",
                 windows is not None and draft_accepted is not None
                 and windows + draft_accepted == run["metrics"]["gen_len"])
        add_hard(problems, "DRAFTING_DID_NOT_RUN",
                 f"{run['role']}: draft_total={draft_total}",
                 draft_total is not None and draft_total > 0)
        add_hard(problems, "DRAFT_BOUNDS",
                 f"{run['role']}: draft_accepted={draft_accepted} draft_total={draft_total}",
                 draft_accepted is not None and draft_total is not None
                 and 0 <= draft_accepted <= draft_total)
        add_hard(problems, "SWITCH_ENV_MISMATCH",
                 f"{run['role']}: window-config env[{args.switch}]="
                 f"{run['engagement']['env_actual']!r} "
                 f"({run['engagement']['env_state']}), need "
                 f"{run['engagement']['expected_env_value']!r}",
                 run["engagement"]["env_actual"] == run["engagement"]["expected_env_value"])
        if run["role"] == "B":
            add_hard(problems, "ENGAGEMENT_MISSING",
                     f"B: no engine-log line matching "
                     f"{args.engagement_regex.replace('{value}', args.b_value)}",
                     run["engagement"]["line_present_expected_value"])
        elif str(args.a_value) == "0":
            add_hard(problems, "ENGAGEMENT_UNEXPECTED",
                     f"{run['role']}: a-value is 0 but the engine log matches the "
                     f"{args.b_value} engagement line",
                     not run["engagement"]["line_present_expected_value"])
        else:
            add_hard(problems, "ENGAGEMENT_MISSING",
                     f"{run['role']}: a-value {args.a_value} but no engine-log line "
                     f"matches its engagement regex",
                     run["engagement"]["line_present_actual_value"])

    prompt_tokens = [run["metrics"]["prompt_tokens"] for run in runs]
    add_hard(problems, "PROMPT_TOKENS_UNEQUAL", f"prompt_tokens per leg: {prompt_tokens}",
             prompt_tokens[0] == prompt_tokens[1] == prompt_tokens[2])
    payload_shas = [run["payload_sha256"] for run in runs]
    add_hard(problems, "PAYLOAD_SHA_UNEQUAL", f"payload_sha256 per leg: {payload_shas}",
             payload_shas[0] == payload_shas[1] == payload_shas[2])

    if runs[0]["token_ids"] != runs[2]["token_ids"]:
        stats = diff_stats(runs[0]["token_ids"], runs[2]["token_ids"])
        problems.append(("A_BRACKET_DIVERGED",
                         f"A_pre and A_post run the same mode but their token ids differ: "
                         f"first_diff_index {stats['first_diff_index']} "
                         f"(len {stats['len_a']} vs {stats['len_b']})",
                         CODE_A_BRACKET))

    parity_recorded = {
        "B_vs_A_pre": diff_stats(runs[0]["token_ids"], runs[1]["token_ids"]),
        "B_vs_A_post": diff_stats(runs[2]["token_ids"], runs[1]["token_ids"]),
    }
    equal_work = {}
    for key in ("windows", "draft_total", "draft_accepted", "gen_len"):
        values = [run["metrics"][key] for run in runs]
        equal_work[key] = {"per_leg": values, "held": values[0] == values[1] == values[2]}
    equal_work_held = all(entry["held"] for entry in equal_work.values())

    prompt = speed_block(runs, "prompt_tok_s")
    gen = speed_block(runs, "gen_tok_s")
    cap_rows = [[run["role"], run["metrics"]["gen_len"], args.max_tokens,
                 "ENDED_AT_CAP" if run["metrics"]["gen_len"] >= args.max_tokens
                 else "below_cap"] for run in runs]
    cap_flags = {run["role"]: run["metrics"]["gen_len"] >= args.max_tokens for run in runs}

    names = [run["role"] for run in runs]
    lines = ["SAME-ENGINE SWITCH BRACKET  A_pre -> B -> A_post",
             f"switch {args.switch}: A={args.a_value} B={args.b_value}",
             f"reader {READER_PATH} sha256 {reader_sha256}", ""]
    lines += render_table(
        ["metric"] + names,
        [["engine_sha16"] + [run["engine_sha256"][:16] if run["engine_sha256"] else None
                             for run in runs],
         ["evidence_class"] + [run["evidence_class"] for run in runs],
         ["screening_a1"] + [run["screening_a1"] for run in runs],
         ["gen_len"] + [run["metrics"]["gen_len"] for run in runs],
         ["windows"] + [run["metrics"]["windows"] for run in runs],
         ["avg_T"] + [run["metrics"]["avg_T"] for run in runs],
         ["tokens_per_window"] + [run["metrics"]["tokens_per_window"] for run in runs],
         ["draft_accepted"] + [run["metrics"]["draft_accepted"] for run in runs],
         ["draft_total"] + [run["metrics"]["draft_total"] for run in runs],
         ["draft_accept_pct"] + [run["draft_accept_pct"] for run in runs],
         ["prompt_tok_s"] + prompt["per_leg"],
         ["gen_tok_s"] + gen["per_leg"],
         ["env_switch"] + [run["engagement"]["env_actual"] for run in runs],
         ["engagement_line_b_pattern"] + [run["engagement"]["line_present_expected_value"]
                                          for run in runs],
         ["mem_keys"] + [", ".join(sorted(run["mem"])) if isinstance(run["mem"], dict) else None
                         for run in runs]])
    lines += ["", "COMPLETION TOKENS vs --max-tokens (reported, not fatal)"]
    lines += render_table(["leg", "completion_tokens", "max_tokens", "state"], cap_rows)
    lines += ["", "SPEED"]
    lines += render_table(
        ["metric", "A_pre", "B", "A_post", "A_mean", "B_minus_A_mean", "pct"],
        [["prompt_tok_s"] + prompt["per_leg"] + [prompt["a_mean"], prompt["b_minus_a_mean"],
                                                 prompt["pct"]],
         ["gen_tok_s"] + gen["per_leg"] + [gen["a_mean"], gen["b_minus_a_mean"], gen["pct"]]])
    lines += ["", "MEM (leg.json 'mem', keys as stored)"]
    lines += [f"{run['role']}: " + (json.dumps(run["mem"], sort_keys=True)
                                    if run["mem"] is not None else "absent")
              for run in runs]
    lines += ["", f"RECORDED OUTCOMES (not failures): {ORACLE_NOTE}",
              f"parity B_vs_A_pre: identical={parity_recorded['B_vs_A_pre']['identical']} "
              f"first_diff_index={parity_recorded['B_vs_A_pre']['first_diff_index']} "
              f"common_prefix_len={parity_recorded['B_vs_A_pre']['common_prefix_len']} "
              f"(len {parity_recorded['B_vs_A_pre']['len_a']} vs "
              f"{parity_recorded['B_vs_A_pre']['len_b']})",
              f"parity B_vs_A_post: identical={parity_recorded['B_vs_A_post']['identical']} "
              f"first_diff_index={parity_recorded['B_vs_A_post']['first_diff_index']} "
              f"common_prefix_len={parity_recorded['B_vs_A_post']['common_prefix_len']} "
              f"(len {parity_recorded['B_vs_A_post']['len_a']} vs "
              f"{parity_recorded['B_vs_A_post']['len_b']})",
              "EQUAL_DECODE_WORK (recorded; precondition for a valid speed claim, "
              "not a correctness gate):"]
    lines += render_table(["metric"] + names + ["held"],
                          [[key] + equal_work[key]["per_leg"] + [equal_work[key]["held"]]
                           for key in ("windows", "draft_total", "draft_accepted", "gen_len")])
    lines.append(f"EQUAL_DECODE_WORK: {'held' if equal_work_held else 'NOT held'}; "
                 "a B-vs-A speed claim is valid only when held (parent decides); "
                 "A-vs-A_post speed is unaffected")

    verdict = "PASS" if not problems else problems[0][0]
    exit_code = 0 if not problems else max(code for _, _, code in problems)
    lines.append("")
    if problems:
        lines += [f"reason: {label}, {detail}" for label, detail, _ in problems]
    else:
        lines.append(f"reason: {args.switch} {args.a_value} -> {args.b_value} -> "
                     f"{args.a_value}, one engine {args.expect_engine_sha[:16]}, "
                     "A bracket byte-identical, all hard checks pass; recorded "
                     "outcomes above")
    lines.append(f"VERDICT: {verdict}")
    print("\n".join(lines))

    if args.json_out:
        payload = {
            "reader_path": str(READER_PATH), "reader_sha256": reader_sha256,
            "switch": args.switch, "a_value": args.a_value, "b_value": args.b_value,
            "expect_engine_sha": args.expect_engine_sha, "max_tokens": args.max_tokens,
            "engagement_regex": args.engagement_regex,
            "runs": [{"role": run["role"], "path": run["path"],
                      "engine_sha256": run["engine_sha256"],
                      "evidence_class": run["evidence_class"],
                      "screening_a1": run["screening_a1"],
                      "metrics": run["metrics"],
                      "token_ids_count": run["token_ids_count"],
                      "token_sha256": run["token_sha256"],
                      "stored_token_sha256": run["stored_token_sha256"],
                      "payload_sha256": run["payload_sha256"],
                      "serve_lines": run["serve_lines"],
                      "decode_timing_lines": run["decode_timing_lines"],
                      "mem": run["mem"],
                      "engagement": run["engagement"],
                      "ended_at_cap": cap_flags[run["role"]]}
                     for run in runs],
            "parity_recorded": parity_recorded,
            "equal_decode_work": equal_work,
            "equal_decode_work_held": equal_work_held,
            "speed": {"prompt_tok_s": prompt, "gen_tok_s": gen},
            "problems": [{"label": label, "detail": detail, "exit_code": code}
                         for label, detail, code in problems],
            "verdict": verdict, "exit_code": exit_code,
        }
        out = Path(args.json_out).resolve()
        run_roots = [Path(directory).resolve() for directory in args.runs]
        if any(part == "records" for part in out.parts) \
                or any(out == root or root in out.parents for root in run_roots):
            print(f"--json OUTPATH must not live inside a run directory: {out}", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())