"""tools/test_nemochonk_rounding_quality_gate.py - the offline paths of the rounding quality gate, on synthetic
taps.

The GPU paths (--dump, --functional) cannot run here: --dump needs both cards and --functional needs a serving
engine, so what is proven here is everything else - the corpus pinning, the full-vocabulary scoring, the two-way
KLD, the P0 precheck, the C0 floor and the bar substitution, and the verdict vocabulary.

    python3 tools/test_nemochonk_rounding_quality_gate.py            # run every offline check, 33 of them
    python3 tools/test_nemochonk_rounding_quality_gate.py --pack     # plus the real 3.22 GB head
    python3 -m pytest tools/test_nemochonk_rounding_quality_gate.py  # the same, as test_rounding_quality_gate_offline

The synthetic pack: a 64 x 128 random float32 head and three arms of 12 hidden rows, where
  base and base_b differ by a tiny perturbation (the C0 floor is NOT zero, as on the real binary)
  a1 is a bigger perturbation, so it must FAIL a floor arm's bars and PASS the wider A1 bars
  a2 is a copy of base, so it must PASS everything
Every number is pinned by the check that reads it, so a broken path fails here rather than in a window.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = ROOT / "tools" / "nemochonk_rounding_quality_gate.py"
WORK = ROOT / "out" / "qgate_selftest"
HIDDEN, VOCAB, ROWS, WINDOWS = 64, 128, 12, 2
GGUF = Path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/"
            "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")


def load_gate():
    spec = importlib.util.spec_from_file_location("nemochonk_rounding_quality_gate_test", GATE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build(head, hidden_by_arm, rng):
    """Write a manifest and one taps directory per arm per window; return the arm table used."""
    gate = load_gate()
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    windows = []
    for index in range(WINDOWS):
        ids = [int(x) for x in rng.integers(0, VOCAB, size=ROWS + 1)]
        targets = ids[1:]
        ids_path = WORK / "windows" / f"w{index:02d}.ids.txt"
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text(",".join(str(i) for i in ids), encoding="ascii")
        targets_path = WORK / "windows" / f"w{index:02d}.targets.json"
        targets_path.write_text(json.dumps({"window": index, "rows": ROWS, "targets": targets}),
                                encoding="utf-8")
        windows.append({"index": index, "start": index * (ROWS + 1), "tokens": ROWS + 1,
                        "ids_sha256": gate.metrics().sha256_bytes(ids_path.read_bytes()),
                        "ids_file": f"windows/w{index:02d}.ids.txt",
                        "targets": f"windows/w{index:02d}.targets.json", "rows": ROWS,
                        "targets_sha256": gate.metrics().sha256_bytes(targets_path.read_bytes())})
    gate.write_json(WORK / "manifest.json",
                    {"schema": gate.SCHEMA, "created": "2026-12-29T00:00:00+0000",
                     "corpus": {"path": "synthetic", "sha256": "0" * 64},
                     "tokenizer": {"source": "synthetic", "pre": None, "vocab": VOCAB},
                     "regime": {"windows": WINDOWS, "window_tokens": ROWS + 1, "rows_per_window": ROWS,
                                "scored_total": ROWS * WINDOWS},
                     "windows": windows})
    for arm, bias in hidden_by_arm.items():
        for window in windows:
            directory = gate.taps_dir(WORK, arm, window["index"])
            directory.mkdir(parents=True, exist_ok=True)
            rows = np.asarray(bias[window["index"]], dtype=np.float32)
            # The real dump is the whole last chunk, so it holds ONE row more than the window scores:
            # row r predicts token r + 1 and the last row would predict a token outside the window.
            dumped = np.vstack([rows, rows[-1:]])
            dumped.tofile(directory / "final_norm.bin")
            last = head.logits(rows[-1:])[0]
            last.astype("<f4").tofile(directory / "last_logits.bin")
            order = np.argsort(-last)[:32]
            (directory / "logits_top32.txt").write_text(
                "".join(f"{rank}\t{int(i)}\t{float(last[i])!r}\t\n" for rank, i in enumerate(order)),
                encoding="utf-8")
    return gate


def run(gate, argv):
    return gate.main(argv)


def pack_check(gate) -> int:
    """--pack: the real output.weight through the real dequantiser and head, then one small window's logits.

    This is the only check that reads the 3.22 GB head, so it is opt-in: it proves the geometry, the Q8_0
    dequantisation and the cost figure the design quotes, without writing a dump or touching a card.
    """
    import time
    m = gate.metrics()
    shards = [str(gate.DEFAULT_PACK / s) for s in gate.DEFAULT_SHARDS]
    if not GGUF.is_file():
        print(f"SKIP --pack: {GGUF} is not on this machine")
        return 0
    meta = m.read_shard_meta(GGUF)
    t0 = time.time()
    head = m.HeadF32.load([Path(s) for s in shards], vocab=meta["vocab"], hidden=meta["hidden"])
    load_s = time.time() - t0
    rng = np.random.default_rng(3)
    rows = 32
    hidden = rng.standard_normal((rows, int(meta["hidden"]))).astype(np.float32)
    t0 = time.time()
    logits = head.logits(hidden)
    matmul_s = time.time() - t0
    per_window = matmul_s * 4095.0 / rows
    ok = (head.H == 3072 and head.V == 262144 and logits.shape == (rows, 262144)
          and np.isfinite(logits).all())
    print(f"{'PASS' if ok else 'FAIL'} --pack: output.weight {head.V} x {head.H} {head.digest['qtype']}, "
          f"dequant + load {load_s:.1f} s ({head.V * head.H * 4 / 1e9:.2f} GB f32), "
          f"{rows} rows in {matmul_s:.2f} s = {per_window:.1f} s per 4095-row window")
    print(f"       head dequant sha256 {head.digest['dequant_sha256'][:32]}")
    return 0 if ok else 1


def main() -> int:
    if "--pack" in sys.argv:
        return pack_check(load_gate())
    rng = np.random.default_rng(11)
    weight = (rng.standard_normal((VOCAB, HIDDEN)) * 0.05).astype(np.float32)
    head = gate_metrics = None
    gate = load_gate()
    head = gate.metrics().HeadF32(weight, rows_block=8, k_block=32)

    clean = {w: rng.standard_normal((ROWS, HIDDEN)).astype(np.float32) for w in range(WINDOWS)}
    tiny = {w: (clean[w] + 1e-6 * rng.standard_normal((ROWS, HIDDEN))).astype(np.float32)
            for w in range(WINDOWS)}
    big = {w: (clean[w] + 0.5 * rng.standard_normal((ROWS, HIDDEN))).astype(np.float32)
           for w in range(WINDOWS)}
    build(head, {"base": clean, "base_b": tiny, "a1": big, "a2": clean}, rng)
    gate.head_for = lambda args: head
    gate._byte_lengths = lambda args, manifest, window, targets: np.full(len(targets), 2, dtype=np.int64)
    checks = []

    def check(name, ok, detail):
        checks.append((name, bool(ok), detail))

    rc = run(gate, ["--kld", "--work", str(WORK), "--arm-a", "base", "--arm-b", "base_b",
                    "--hidden", str(HIDDEN), "--vocab", str(VOCAB)])
    pair = read_pair(gate, "base", "base_b", 0)
    check("--kld floor pair runs", rc == 0 and pair["rows"] == ROWS,
          f"exit {rc}, {pair['rows']} rows, dPPL {pair['dppl_pct']:+.4f} %, top-1 {pair['top1']['pct']:.2f} %")
    check("--kld stores the per-position series",
          gate._row_series_path(WORK, "base", "base_b", 0).is_file(),
          "npz beside the JSON, so --compare never needs a second head pass")
    check("--kld drops the dumped row that is not scored",
          pair["rows"] == ROWS and pair["targets_sha256"],
          f"{ROWS} scored rows of {ROWS + 1} dumped: row {ROWS} predicts a token outside the window")

    rc = run(gate, ["--kld", "--work", str(WORK), "--arm-a", "base", "--arm-b", "a1",
                    "--hidden", str(HIDDEN), "--vocab", str(VOCAB)])
    wide = read_pair(gate, "base", "a1", 0)
    # The SIGN of dPPL is data dependent (a perturbation may help on random targets), so what is asserted is
    # that the two arms are told apart: a KL a trillion times the floor's and a top-1 far below it.
    check("a real perturbation moves the numbers",
          rc == 0 and wide["kl_ab"]["mean"] > 1e6 * pair["kl_ab"]["mean"] and wide["top1"]["pct"] < 90.0,
          f"KL {wide['kl_ab']['mean']:.4f} against the floor's {pair['kl_ab']['mean']:.3e}, "
          f"top-1 {wide['top1']['pct']:.1f} % against {pair['top1']['pct']:.1f} %, "
          f"dPPL {wide['dppl_pct']:+.2f} % (sign is data dependent and not asserted)")

    rc = run(gate, ["--kld", "--work", str(WORK), "--arm-a", "base", "--arm-b", "a2",
                    "--hidden", str(HIDDEN), "--vocab", str(VOCAB)])
    same = read_pair(gate, "base", "a2", 0)
    check("an identical arm is exactly zero", rc == 0 and same["dppl_pct"] == 0.0
          and same["kl_ab"]["mean"] == 0.0 and same["top1"]["pct"] == 100.0
          and same["final_norm_identical"],
          f"dPPL {same['dppl_pct']}, KL {same['kl_ab']['mean']}, top-1 {same['top1']['pct']} %, "
          f"final_norm {'identical' if same['final_norm_identical'] else 'differs'}")

    rc = run(gate, ["--score", "--work", str(WORK), "--arm", "base", "--window", "0",
                    "--hidden", str(HIDDEN), "--vocab", str(VOCAB),
                    "--out", str(WORK / "scores" / "base_w00.json")])
    score = json.loads((WORK / "scores" / "base_w00.json").read_text())
    check("--score reports PPL, bits per byte and its own top-1",
          rc == 0 and score["rows"] == ROWS and np.isfinite(score["ppl"]) and score["bytes"] == 2 * ROWS,
          f"PPL {score['ppl']:.6f}, bpb {score['bits_per_byte']:.6f}, {score['bytes']} target bytes")
    check("--score records the dumped and scored rows separately",
          score.get("dumped_rows") == ROWS + 1 and score.get("scored_rows") == ROWS,
          f"{score.get('dumped_rows')} dumped, {score.get('scored_rows')} scored")

    for arm_a, arm_b, wanted in (("base", "base_b", True), ("base", "a1", False)):
        run(gate, ["--precheck", "--work", str(WORK), "--arm-a", arm_a, "--arm-b", arm_b])
        record = json.loads(gate.precheck_path(WORK, arm_a, arm_b, 0).read_text())
        check(f"--precheck {arm_a} vs {arm_b}",
              bool(record["ok"]) is wanted and record["top32"]["a_rows"] == 32,
              f"ok {record['ok']}, top-32 ids same {record['top32']['same_ids']}, "
              f"max dlogit {record['top32']['max_abs_dlogit']:.3e}, "
              f"last logits identical {record['last_logits']['identical']}")

    rc = run(gate, ["--compare", "--work", str(WORK), "--arms", "base_b", "a1", "a2",
                    "--base-arm", "base"])
    report = json.loads((WORK / "compare.json").read_text())
    floor = report["floor"]
    check("--compare measures the C0 floor", floor["available"] and floor["windows"] == WINDOWS,
          f"floor dPPL {floor['dppl_pct']:+.6f} %, KL {floor['kl_mean']:.3e}, "
          f"byte identical {floor['identical_windows']}/{floor['windows']}")
    metrics_of = lambda arm: report["arms"][arm]["metrics"]
    quiet = metrics_of("a2")
    check("--compare passes the zero metrics of an identical arm",
          all(quiet[key]["verdict"] == "PASS" for key in ("dppl_pct", "kl_mean", "kl_rev_mean", "kl_p99", "nan")),
          "dPPL, both KL directions, p99 and NaN all PASS at exactly zero")
    check("--compare reports a too-narrow top-1 sample as INCONCLUSIVE, not PASS",
          quiet["top1_pct"]["verdict"] == "INCONCLUSIVE",
          f"{ROWS} rows is below the design's 2 x 1024 row trim floor: 100 % of {ROWS} has a Wilson lower "
          f"bound of {quiet['top1_pct']['lo']:.2f} %, so the bar {quiet['top1_pct']['bar']:g} % is undecided")
    check("--compare counts the overall verdict as NOT MEASURED without run records",
          report["arms"]["a2"]["verdict"] == "NOT MEASURED",
          "no --dump records exist in this synthetic work directory, so arm-live evidence is absent")
    moved = metrics_of("a1")
    check("--compare judges a moved arm FAIL",
          moved["kl_mean"]["verdict"] == "FAIL" and moved["top1_pct"]["verdict"] == "FAIL"
          and report["arms"]["a1"]["verdict"] == "FAIL",
          f"KL {moved['kl_mean']['point']:.4f} against bar {moved['kl_mean']['bar']:g}, "
          f"top-1 {moved['top1_pct']['point']:.2f} % against {moved['top1_pct']['bar']:g} %")
    bars = report["arms"]["a1"]["bars"]
    check("--compare substitutes max(bar, 3 x N0) and records it", "substituted" in bars,
          f"substituted {json.dumps(bars['substituted'])}" if bars["substituted"] else
          "no substitution needed: 3 x N0 was below every A1 bar")

    # The real C0 floor of window w3 (out/nemochonk_window_20261230_w3_prefill_measured_wave/quality/
    # qs2_compare.json, floor.substitutions): a repeat of one binary disagrees on 0.989 % of top-1 rows, which is
    # above the 1 % headroom the 99.00 % A1 bar leaves, so the bar has to widen or no arm can ever clear it.
    c0 = {"available": True, "top1_pct": 99.01098901098902,
          "substitutions": {"dppl_pct": 0.002035810876373233, "kl_mean": 0.0007897083618091524,
                            "kl_rev_mean": 0.0007897083618091524, "kl_p99": 0.008960368733711236,
                            "top1_disagreement_pct": 0.9890109890109784, "top1_sigma_pp": 0.0632}}
    a1_real = gate._bars({"bars": "a1"}, c0, {})
    a1_top1 = a1_real["substituted"].get("top1_pct") or {}
    check("the floor widens the A1 top-1 bar downward to 97.033 % and records it",
          a1_top1.get("kind") == "floor_widened" and abs(a1_top1.get("to", 0) - 97.03296703296704) < 1e-9
          and a1_top1.get("from") == 99.0,
          f"top-1 bar {a1_real['top1_pct']:.4f} % = min(99.0, 100 - 3 x 0.9890), kind {a1_top1.get('kind')}")
    cleared = gate._judge({"point": 98.2, "lo": 97.9, "hi": 98.5}, a1_real["top1_pct"], "min",
                          lower_bound=True, substitution=a1_top1)
    missed = gate._judge({"point": 95.0, "lo": 94.6, "hi": 95.4}, a1_real["top1_pct"], "min",
                         lower_bound=True, substitution=a1_top1)
    check("clearing a floor-widened top-1 bar is INCONCLUSIVE, missing it is still FAIL",
          cleared["verdict"] == "INCONCLUSIVE" and missed["verdict"] == "FAIL",
          f"97.9 % lower bound against 97.033 %: {cleared['verdict']}; 94.6 %: {missed['verdict']}")
    check("every floor substitution carries its kind",
          all(entry.get("kind") == "floor_widened" for entry in a1_real["substituted"].values())
          and "top1_pct" in a1_real["substituted"],
          f"recorded {sorted(a1_real['substituted'])}, kinds "
          f"{sorted({entry.get('kind') for entry in a1_real['substituted'].values()})}; 3 x N0 for dPPL and KL "
          f"sits below the A1 bars, so only top-1 widens")
    a2_real = gate._bars({"bars": "a2"}, c0, {})
    a2_real_top1 = a2_real["substituted"].get("top1_pct") or {}
    a2_real_clear = gate._judge({"point": 99.95, "lo": 99.93, "hi": 99.97}, a2_real["top1_pct"], "min",
                               lower_bound=True, substitution=a2_real_top1)
    check("A2 with a floor this wide is INCONCLUSIVE on top-1, never PASS",
          a2_real_top1.get("kind") == "floor_widened" and a2_real_clear["verdict"] == "INCONCLUSIVE",
          f"A2 top-1 bar {a2_real['top1_pct']:.4f} %, kind {a2_real_top1.get('kind')}, "
          f"99.93 % lower bound -> {a2_real_clear['verdict']}")

    # A control arm is the same binary as the other control arm, so it sees the same floor and must be widened
    # too: the early return that skipped it let a control leg clear a bar its own repeat fails.
    control = gate._bars({"bars": "floor"}, c0, {})
    control_top1 = control["substituted"].get("top1_pct") or {}
    check("a control arm gets the same floor substitution, recorded",
          abs(control["dppl_pct"] - 0.02) < 1e-12 and control_top1.get("kind") == "floor_widened"
          and abs(control["top1_pct"] - 97.03296703296704) < 1e-9,
          f"control dPPL bar {control['dppl_pct']:g} (99.90 % bar kept: 3 x N0 is far below it), "
          f"top-1 {control['top1_pct']:.4f} %")

    # The three-sigma rule is a REAL bar, not a floor widening: a clear on it is PASS.
    c0_sigma = {"available": True, "top1_pct": 99.5, "substitutions": {"top1_sigma_pp": 0.4,
                                                                       "top1_disagreement_pct": 0.0}}
    sigma_arm = gate._bars({"bars": "a2"}, c0_sigma, {})
    sigma_entry = sigma_arm["substituted"].get("top1_pct") or {}
    sigma_clear = gate._judge({"point": 99.7, "lo": 99.6, "hi": 99.9}, sigma_arm["top1_pct"], "min",
                              lower_bound=True, substitution=sigma_entry)
    check("the A2 three-sigma tightening is not a floor widening: a clear on it stays PASS",
          sigma_entry.get("kind") == "a2_sigma" and sigma_clear["verdict"] == "PASS",
          f"A2 top-1 bar {sigma_arm['top1_pct']:.4f} % (C0 self-agreement 99.5 % - 3 x 0.4 points), "
          f"kind {sigma_entry.get('kind')}, 99.6 % lower bound -> {sigma_clear['verdict']}")

    # (c) the evidence pattern has to fire on the real boot line of its own arm and on no other arm's line.
    logs = ROOT / "out" / "qgate_w3" / "logs"
    real = {}
    for name in ("a1_w00.log", "a1_rate_w00.log", "base_w00.log"):
        path = logs / name
        real[name] = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
    if all(v is not None for v in real.values()):
        hit = {}
        for arm in ("a1", "a1_rate", "base"):
            patterns = gate.ARMS[arm].get("evidence") or []
            hit[arm] = {name: gate.scan_evidence(text, patterns)["live"] if patterns else False
                        for name, text in real.items()}
        check("the A1 evidence pattern fires on the D-b2 boot line only",
              hit["a1"]["a1_w00.log"] and not hit["a1"]["a1_rate_w00.log"] and not hit["a1"]["base_w00.log"]
              and hit["a1_rate"]["a1_rate_w00.log"] and not hit["a1_rate"]["a1_w00.log"]
              and not hit["a1_rate"]["base_w00.log"]
              and not any(hit["base"].values()),
              f"a1 {hit['a1']}, a1_rate {hit['a1_rate']}, base {hit['base']}")
    else:
        check("the A1 evidence pattern fires on the D-b2 boot line only", False,
              f"real w3 logs not on disk under {logs}")

    rc = run(gate, ["--compare", "--work", str(WORK), "--arms", "a2", "--base-arm", "nonesuch"])
    missing = json.loads((WORK / "compare.json").read_text())
    check("--compare with no pair record says NOT MEASURED, never PASS",
          missing["arms"]["a2"]["verdict"] == "NOT MEASURED" and "metrics" not in missing["arms"]["a2"],
          f"arm a2 against a base arm that has no records: {missing['arms']['a2']['verdict']}")
    rc = run(gate, ["--compare", "--work", str(WORK), "--arms", "base_b", "--base-arm", "base", "--strict"])
    check("--strict turns an INCONCLUSIVE verdict into exit 1", rc == 1,
          f"exit {rc} on a sample too narrow for the top-1 bar")

    args = gate.parse_args(["--dump", "--work", str(WORK), "--arm", "a1", "--bin", "/bin/true",
                            "--extra-args", "--promote 3"])
    drop_dir = str(WORK / "taps_dry")
    argv = gate.dump_argv("/bin/true", args, list(range(5)), drop_dir)
    check("--dump builds the one-shot prefill argv",
          "--dump-taps" in argv and argv[argv.index("--dump-taps") + 1] == drop_dir
          and argv[argv.index("--superchunk") + 1] == "0"
          and argv[argv.index("--chunk") + 1] == "8192" and argv[argv.index("--gen") + 1] == "1"
          and argv[argv.index("--ids") + 1] == "0,1,2,3,4" and argv[-2:] == ["--promote", "3"],
          " ".join(argv[1:]))

    args = gate.parse_args(["--functional", "--work", str(WORK), "--arm", "a1"])
    env = gate.arm_env(gate.load_arms(), "a1")
    check("--functional parses and the A1 arm env rides on the ROCm environment",
          env.get("STRATA_NC_F16_PROMPT_GEMM") == "2" and env.get("HSA_OVERRIDE_GFX_VERSION") == "9.0.6"
          and args.needle_lengths == "20k,32k" and args.needle_depths == "10,50,90",
          f"STRATA_NC_F16_PROMPT_GEMM={env.get('STRATA_NC_F16_PROMPT_GEMM')}, "
          f"LD_LIBRARY_PATH={env.get('LD_LIBRARY_PATH')}")

    items = gate._items_digest()
    check("the P3 item sets are pinned by one digest",
          len(items) == 64 and len(gate.QA_ITEMS) == 40 and len(gate.REASONING_ITEMS) == 8
          and len(gate.AGREEMENT_PROMPTS) == 16,
          f"{len(gate.QA_ITEMS)} QA, {len(gate.REASONING_ITEMS)} reasoning, "
          f"{len(gate.AGREEMENT_PROMPTS)} agreement prompts, digest {items[:16]}")

    # D1: one match out of several is not evidence.  The boot line and the per-card line are text EVERY leg
    # prints, armed or not, so an any-match rule would pass a dead arm on them.
    boot_text = ("[nc] Loaded in 41.70s | CPU=7 thr (mxfp4=avx2-fma, sk=avx2) | FP8=0 | kv=bf16 | chunk=8192\n"
                 "[nc] GPU 0 (FP16-TC, sm_906, blocks 0..19)\n"
                 "[nc-stream] chunk_tokens=4096 cold_experts=37 stage_rows=12\n")
    a1_dead = gate.scan_evidence(boot_text, gate.ARMS["a1"]["evidence"])
    a2_dead = gate.scan_evidence(boot_text, gate.ARMS["a2"]["evidence"])
    a1_live = gate.scan_evidence("[nc] STRATA_NC_F16_PROMPT_GEMM=2 requested: prompt GEMM arm D-b2 "
                                 "(f16 operands, f32 C, f32 accumulate; numeric control)\n",
                                 gate.ARMS["a1"]["evidence"])
    a1_rate_dead = gate.scan_evidence("[nc] STRATA_NC_F16_PROMPT_GEMM=2 requested: prompt GEMM arm D-b2 "
                                      "(f16 operands, f32 C, f32 accumulate; numeric control)\n",
                                      gate.ARMS["a1_rate"]["evidence"])
    a2_live = gate.scan_evidence("[nc-stream] stage_host_experts=12 stage_rows=40\n", gate.ARMS["a2"]["evidence"])
    a2_zero = gate.scan_evidence("[nc-stream] stage_host_experts=0 stage_rows=0\n", gate.ARMS["a2"]["evidence"])
    check("arm evidence requires every pattern and a count above zero",
          not a1_dead["live"] and not a2_dead["live"] and a1_live["live"]
          and not a1_rate_dead["live"] and a2_live["live"] and not a2_zero["live"],
          f"always-present boot text alone: a1 {'live' if a1_dead['live'] else 'dead'}, "
          f"a2 {'live' if a2_dead['live'] else 'dead'}; cold_experts alone is rejected; "
          f"a zero counter is {'live' if a2_zero['live'] else 'dead'}")
    check("both FP16 variants are graded, and the rate arm is named as such",
          gate.ARMS["a1"]["env"]["STRATA_NC_F16_PROMPT_GEMM"] == "2"
          and gate.ARMS["a1_rate"]["env"]["STRATA_NC_F16_PROMPT_GEMM"] == "1"
          and "NUMERIC CONTROL" in (gate.ARMS["a1"]["note"] or ""),
          "a1 = D-b2 (numeric control), a1_rate = D-a (the arm B6 rates); neither is quoted as the B6 number")

    # A dry run prints the command and touches nothing: no directory, no deletion of an existing dump.
    dumps_before = sorted(x for x in WORK.rglob("*") if x.is_dir())
    rc = run(gate, ["--dump", "--work", str(WORK), "--arm", "base", "--bin", "/bin/true", "--dry-run",
                    "--window", "0", "--force"])
    dumps_after = sorted(x for x in WORK.rglob("*") if x.is_dir())
    check("--dump --dry-run prints the command and touches nothing",
          rc == 0 and dumps_before == dumps_after,
          f"{len(dumps_before)} directories before and after; the id list is elided")

    # D4: a control arm passes on records of COMPLETED legs, not on the absence of a switch.
    def write_leg(exit_code, rows_written, tokens=ROWS + 1):
        gate.write_json(gate.run_record_path(WORK, "base_b", 0),
                        {"window": 0, "exit_code": exit_code, "timed_out": False,
                         "final_norm": {"bytes": rows_written * HIDDEN * 4 if rows_written else 0},
                         "final_norm_rows": rows_written,
                         "geometry": {"tokens": tokens},
                         "dumped_rows_match": rows_written == tokens})
    write_leg(0, ROWS + 1)
    good = gate._arm_evidence(WORK, "base_b", [(0, None)], gate.ARMS["base_b"])
    write_leg(1, ROWS + 1)
    crashed = gate._arm_evidence(WORK, "base_b", [(0, None)], gate.ARMS["base_b"])
    write_leg(0, ROWS)
    short = gate._arm_evidence(WORK, "base_b", [(0, None)], gate.ARMS["base_b"])
    gate.run_record_path(WORK, "base_b", 0).unlink()
    check("a control arm passes only on completed legs",
          good["verdict"] == "PASS" and crashed["verdict"] == "NOT MEASURED"
          and short["verdict"] == "NOT MEASURED",
          f"exit 0 and a full dump: PASS; exit 1: {crashed['verdict']}; short dump: {short['verdict']}")

    # D2: cached_tokens is emitted unconditionally by both servers, so an absent field is not "clean".
    def functional_verdict(items):
        record = {"cache_check": {"items_checked": len(items), "items": items,
                                  "states": {s: sum(1 for x in items if x["state"] == s)
                                             for s in ("zero", "nonzero", "missing")}},
                  "qa": {"exact": 0, "items": 1, "mean_similarity": 0.0}, "reasoning": {"correct": 0, "items": 1},
                  "agreement": {"repeats": 1, "rows": [], "r0": {}}, "needle": None}
        return gate._functional_pass(record, WORK, "a1")
    clean = functional_verdict([{"state": "zero"}, {"state": "zero"}])
    absent = functional_verdict([{"state": "zero"}, {"state": "missing"}])
    reused = functional_verdict([{"state": "nonzero"}])
    check("a missing cached_tokens is NOT MEASURED, never clean",
          clean["F5"]["verdict"] == "PASS" and absent["F5"]["verdict"] == "NOT MEASURED"
          and reused["F5"]["verdict"] == "FAIL",
          f"all zero: {clean['F5']['verdict']}; one absent: {absent['F5']['verdict']}; "
          f"one reused: {reused['F5']['verdict']}")

    # D4: the pooled dPPL of the floor is a ratio of NLL sums, not the mean of the per-window ratios.
    pairs = [_windows_pair(gate, 0), _windows_pair(gate, 1)]
    floor_pooled = floor["dppl_pct"]
    summed = 100.0 * (sum(p["nll_sum_b"] for p in pairs) - sum(p["nll_sum_a"] for p in pairs)) / \
        sum(p["nll_sum_a"] for p in pairs)
    by_window_mean = sum(100.0 * (p["ppl_b"] / p["ppl_a"] - 1.0) for p in pairs) / len(pairs)
    check("the floor's dPPL is pooled by NLL sums and the mean of windows is kept beside it",
          abs(floor_pooled - summed) < 1e-12 and abs(floor["dppl_pct_mean_of_windows"] - by_window_mean) < 1e-12
          and len(floor["dppl_pct_per_window"]) == WINDOWS,
          f"pooled {floor_pooled:+.9f} %, mean of {WINDOWS} per-window ratios "
          f"{floor['dppl_pct_mean_of_windows']:+.9f} %")

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    print(f"{len(checks) - len(failed)}/{len(checks)} checks pass")
    return 0 if not failed else 1


def read_pair(gate, arm_a, arm_b, index):
    return json.loads(gate.pair_record_path(WORK, arm_a, arm_b, index).read_text())


def _windows_pair(gate, index):
    return read_pair(gate, "base", "base_b", index)


def test_rounding_quality_gate_offline() -> None:
    """The pytest entry point: the same checks, asserted rather than returned as an exit code."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())