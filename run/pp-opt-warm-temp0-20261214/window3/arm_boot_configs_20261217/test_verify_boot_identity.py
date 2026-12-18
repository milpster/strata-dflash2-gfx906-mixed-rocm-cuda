import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_boot_identity as verifier


HERE = Path(__file__).resolve().parent
PID = 371


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class VerifyBootIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix=".verify-test-", dir=HERE)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.proc_root = root / "proc"
        self.proc = self.proc_root / str(PID)
        self.proc.mkdir(parents=True)
        self.exe = root / "engine"
        self.exe.write_bytes(b"engine A")
        self.proc.joinpath("exe").symlink_to(self.exe)
        self.proc.joinpath("environ").write_bytes(b"STRATA_PREFILL_HELPER=1\0")
        self.proc.joinpath("stat").write_bytes(f"{PID} (name with ) spaces) S ".encode() + b"0 " * 18 + b"998\n")
        self.config = root / "arm.json"
        self.sidecar = root / "arm.record.json"
        self.args = ["--first", "value with space", "--repeat", "--repeat", ""]
        self.effective = self.args + ["--layer-split", "30"]
        self.config.write_text(json.dumps({"args": self.args, "exe": str(self.exe)}))
        self.record = {
            "status": "BOOTABLE", "config_file": self.config.name, "launcher": "/expected/launcher",
            "args": self.args, "effective_args": self.effective, "exe": str(self.exe),
            "exe_sha256": sha(self.exe.read_bytes()), "exe_size_bytes": self.exe.stat().st_size,
            "json_sha256": sha(self.config.read_bytes()),
            "engine_env_expected": {"STRATA_PREFILL_HELPER": "1", "STRATA_SELECT_SIMT": None},
        }
        self.write_record()
        self.write_cmdline(self.effective)

    def write_record(self):
        self.sidecar.write_text(json.dumps(self.record))

    def write_cmdline(self, args):
        cmdline = b"\0".join(map(os.fsencode, [str(self.exe), "--serve", *args])) + b"\0"
        self.proc.joinpath("cmdline").write_bytes(cmdline)

    def verify(self):
        return verifier.verify(PID, self.config, self.sidecar, proc_root=self.proc_root)

    def test_exact_match(self):
        self.assertIsNone(self.verify())

    def test_cmdline_wrong_order(self):
        self.write_cmdline(self.effective[2:4] + self.effective[:2] + self.effective[4:])
        with self.assertRaisesRegex(verifier.Refusal, "engine cmdline mismatch"):
            self.verify()

    def test_cmdline_unattested_extra_flag(self):
        self.write_cmdline(self.effective + ["--unexpected"])
        with self.assertRaisesRegex(verifier.Refusal, "engine cmdline mismatch"):
            self.verify()

    def test_cmdline_must_include_composed_suffix(self):
        self.write_cmdline(self.args)
        with self.assertRaisesRegex(verifier.Refusal, "engine cmdline mismatch"):
            self.verify()

    def test_engine_digest_changed_at_same_size(self):
        self.exe.write_bytes(b"engine B")
        with self.assertRaisesRegex(verifier.Refusal, "engine SHA-256 mismatch"):
            self.verify()

    def test_engine_size_mismatch(self):
        self.record["exe_size_bytes"] += 1
        self.write_record()
        with self.assertRaisesRegex(verifier.Refusal, "engine file type or size mismatch"):
            self.verify()

    def test_replaced_path_same_binary_bytes(self):
        old = self.exe.with_name("old-engine")
        data = self.exe.read_bytes()
        self.exe.rename(old)
        self.exe.write_bytes(data)
        self.proc.joinpath("exe").unlink()
        self.proc.joinpath("exe").symlink_to(old)
        with self.assertRaisesRegex(verifier.Refusal, "running executable differs from configured path"):
            self.verify()

    def test_json_digest_changed_without_semantic_change(self):
        self.config.write_bytes(self.config.read_bytes() + b"\n")
        with self.assertRaisesRegex(verifier.Refusal, "JSON SHA-256 mismatch"):
            self.verify()

    def check_removal_is_caught(self, test, replacements):
        source = Path(verifier.__file__).read_text()
        for old, new in replacements:
            self.assertEqual(source.count(old), 1)
            source = source.replace(old, new)
        mutant = {"__name__": "verify_boot_identity_mutant"}
        exec(compile(source, verifier.__file__, "exec"), mutant)
        result = unittest.TestResult()
        with patch.object(verifier, "verify", mutant["verify"]):
            VerifyBootIdentityTests(test).run(result)
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn("Refusal not raised", result.failures[0][1])

    def test_removing_cmdline_check_is_caught(self):
        self.check_removal_is_caught("test_cmdline_wrong_order", [
            ('require(read_proc("cmdline") == want_cmdline, "engine cmdline mismatch")', "pass"),
            (' and read_proc("cmdline") == want_cmdline', ""),
        ])

    def test_removing_engine_digest_check_is_caught(self):
        self.check_removal_is_caught("test_engine_digest_changed_at_same_size", [
            ('require(h.hexdigest() == expected_exe, "engine SHA-256 mismatch")', "pass"),
        ])

    def test_removing_json_digest_check_is_caught(self):
        self.check_removal_is_caught("test_json_digest_changed_without_semantic_change", [
            ('require(hashlib.sha256(raw).hexdigest() == expected_json, "JSON SHA-256 mismatch")', "pass"),
        ])

    def test_saved_args_disagree_with_sidecar(self):
        self.record["args"] = self.args + ["--extra"]
        self.write_record()
        with self.assertRaisesRegex(verifier.Refusal, "saved JSON args mismatch"):
            self.verify()

    def test_duplicate_json_args_refused_even_with_matching_digest(self):
        self.config.write_bytes(self.config.read_bytes()[:-1] + b', "args": []}')
        self.record["json_sha256"] = sha(self.config.read_bytes())
        self.write_record()
        with self.assertRaisesRegex(verifier.Refusal, "duplicate JSON key: args"):
            self.verify()

    def test_unsupported_arm_refused(self):
        self.record["status"] = "NOT BOOTABLE"
        self.write_record()
        with self.assertRaisesRegex(verifier.Refusal, "does not mark this arm BOOTABLE"):
            self.verify()

    def test_missing_proc_refused(self):
        with self.assertRaises(FileNotFoundError):
            verifier.verify(PID + 1, self.config, self.sidecar, proc_root=self.proc_root)

    def test_pid_start_time_change_refused(self):
        with patch.object(verifier, "start_ticks", side_effect=[b"998", b"999"]):
            with self.assertRaisesRegex(verifier.Refusal, "engine process changed"):
                self.verify()

    def test_cli_refusal_nonzero(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = verifier.main([str(PID), str(self.config), str(self.sidecar.with_suffix(".missing"))])
        self.assertEqual(code, 1)
        self.assertIn("REFUSED", stderr.getvalue())

    def test_absent_environment_requires_actual_absence(self):
        self.proc.joinpath("environ").write_bytes(b"STRATA_PREFILL_HELPER=1\0STRATA_SELECT_SIMT=\0")
        with self.assertRaisesRegex(verifier.Refusal, "engine environment mismatch: STRATA_SELECT_SIMT"):
            self.verify()

    def test_explicit_selector_requires_exact_value(self):
        self.record["engine_env_expected"]["STRATA_SELECT_SIMT"] = "0"
        self.write_record()
        self.proc.joinpath("environ").write_bytes(b"STRATA_PREFILL_HELPER=1\0STRATA_SELECT_SIMT=1\0")
        with self.assertRaisesRegex(verifier.Refusal, "engine environment mismatch: STRATA_SELECT_SIMT"):
            self.verify()

    def test_published_configs_and_sidecars(self):
        sidecars = sorted(HERE.glob("*.record.json"))
        self.assertEqual(len(sidecars), 7)
        self.assertEqual(len(list(HERE.glob("*.config.json"))), 6)
        configs = {}
        for sidecar in sidecars:
            with self.subTest(sidecar=sidecar.name):
                record = json.loads(sidecar.read_bytes())
                num = record["arm"][:2]
                self.assertEqual(record["status"], "NOT BOOTABLE" if num in {"03", "06", "07"} else "BOOTABLE")
                if record["status"] == "NOT BOOTABLE":
                    with self.assertRaisesRegex(verifier.Refusal, "does not mark this arm BOOTABLE"):
                        verifier.verify(PID, self.config, sidecar, proc_root=self.proc_root)
                exe = Path(record["exe"])
                self.assertEqual((exe.stat().st_size, sha(exe.read_bytes())),
                                 (record["exe_size_bytes"], record["exe_sha256"]))
                if num == "07":
                    self.assertIsNone(record["config_file"])
                    self.assertIsNone(record["launcher"])
                    continue
                raw = (HERE / record["config_file"]).read_bytes()
                self.assertEqual(sha(raw), record["json_sha256"])
                cfg = configs[num] = json.loads(raw)
                self.assertEqual(cfg["exe"], record["exe"])
                self.assertEqual(cfg["args"], record["args"])
                args = cfg["args"]
                self.assertEqual(record["effective_args"][:len(args)], args)
                for flag, value in [("--prompt-cache", "0"), ("--conversation-cache-mib", "0"), ("--loop-passes", "2")]:
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertEqual(cfg["env"]["STRATA_PREFILL_HELPER"], "1")
                self.assertEqual(cfg["port"], 8009)
                launch = record["launch"]["environment_set"]
                self.assertEqual(launch["STRATA_START_RETRIES"], "0")
                self.assertEqual(record["client_contract"]["retries"], 0)
                self.assertEqual(record["client_contract"]["temperature"], 1.0)
                inherited = dict.fromkeys(record["engine_env_expected"], "inherited")
                for key in record["launch"]["environment_unset"]:
                    inherited.pop(key, None)
                inherited.update(cfg["env"])
                for key in cfg["env_unset"]:
                    inherited.pop(key, None)
                for key, value in record["engine_env_expected"].items():
                    self.assertEqual(inherited.get(key), value, key)
        for num, mode in [("02", "0"), ("04", "1"), ("05", "2")]:
            self.assertEqual(configs[num]["env"], {**configs["01"]["env"], "STRATA_SELECT_SIMT": mode})
            self.assertEqual({k: v for k, v in configs[num].items() if k not in ("env", "log")},
                             {k: v for k, v in configs["01"].items() if k not in ("env", "log")})
        table = "/mnt/srcds/Strata/tuning/gfx906-down-dense-v1.txt"
        self.assertEqual(configs["06"]["env"], {**configs["03"]["env"], "STRATA_ROCBLAS_TUNING": table})


if __name__ == "__main__":
    unittest.main()
