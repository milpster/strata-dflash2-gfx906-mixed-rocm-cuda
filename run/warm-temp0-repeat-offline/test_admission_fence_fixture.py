import unittest
from dataclasses import replace
from hashlib import sha256

from admission_fence_fixture import AdmissionFence, ServingIdentity, Terminal
from backup_fixture import MANIFEST, BackupEvidence, Receipt, SourceFile, expected_sync, manifest_bytes
from warm_repeat import FixtureError


CONFIG = "config.json"
SETTINGS = "shared-settings.json"
SESSION = "cache/conv-1.sess"
RING = "cache/ring-7.dring"


class FakeStore:
    def __init__(self, gate):
        self._gate = gate
        self._files = {CONFIG: SourceFile(1, 1, 1, 1, b"config")}
        self._references = {}
        self.capture_calls = 0

    def write(self, path, inode, data, *, writer=None):
        kind = {CONFIG: "config", SETTINGS: "settings", SESSION: "solo", RING: "solo"}[path]
        self._gate.require_writer(writer, kind=kind)
        self._files[path] = SourceFile(1, inode, 2, 2, data)

    def publish_session(self, writer):
        self.write(SESSION, 8, b"committed session with ring 7", writer=writer)
        self._references[SESSION] = (RING,)

    def required_inventory(self):
        names = {CONFIG, *self._references}
        for rings in self._references.values():
            names.update(rings)
        if SETTINGS in self._files:
            names.add(SETTINGS)
        return tuple(sorted(names))

    def capture(self, binding):
        self.capture_calls += 1
        present = tuple(name for name in self.required_inventory() if name in self._files)
        snapshot = {name: self._files[name] for name in present}
        manifest = manifest_bytes(binding, present, snapshot)
        reopened = {**{name: file.data for name, file in snapshot.items()}, MANIFEST: manifest}
        receipt = Receipt(binding, present, sha256(manifest).hexdigest())
        return BackupEvidence(snapshot, dict(snapshot), reopened, expected_sync(present), receipt)


class FakeSoloEngine:
    def __init__(self, clock):
        self.identity = ServingIdentity(3, 31, 17, 32, 18)
        self.loaded = True
        self.gate = AdmissionFence("fixture-instance", clock, lambda: self.identity,
                                   lambda: {"loaded": self.loaded})
        self.store = FakeStore(self.gate)

    def write_ring(self, writer):
        self.store.write(RING, 7, b"paired draft ring", writer=writer)

    def publish(self, writer):
        self.store.publish_session(writer)
        return Terminal(writer, self.identity, done=True, cancelled=False)


class AdmissionFenceTests(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.engine = FakeSoloEngine(lambda: self.now)
        self.store = self.engine.store
        self.gate = self.engine.gate

    def close(self):
        return self.gate.close(challenge="fixture-attempt", source_id="source", destination_id="archive",
                               drain_deadline=20, expires_at=30)

    def capture(self, fence, collect=None):
        return self.gate.capture(fence, self.store.required_inventory(), collect or self.store.capture)

    def test_foreign_terminal_with_matching_identity_and_serial_is_refused(self):
        solo = self.gate.admit("solo")
        foreign_engine = FakeSoloEngine(lambda: self.now)
        foreign_solo = foreign_engine.gate.admit("solo")
        self.assertEqual((foreign_solo.serial, foreign_solo.identity), (solo.serial, solo.identity))
        foreign_terminal = foreign_engine.publish(foreign_solo)
        fence = self.close()
        with self.assertRaisesRegex(FixtureError, "misattributed solo terminal"):
            self.gate.finish(solo, foreign_terminal)
        with self.assertRaisesRegex(FixtureError, "writers are still active"):
            self.capture(fence)
        self.assertEqual(self.store.capture_calls, 0)

    def test_store_write_without_admission_is_refused_while_fenced(self):
        fence = self.close()
        with self.assertRaisesRegex(FixtureError, "live writer admission"):
            self.store.write(SETTINGS, 9, b"unauthorized settings")
        self.assertEqual(self.capture(fence).inventory, (CONFIG,))

    def test_store_rejects_foreign_copied_wrong_kind_and_finished_admissions(self):
        settings = self.gate.admit("settings")
        solo = self.gate.admit("solo")
        foreign_engine = FakeSoloEngine(lambda: self.now)
        foreign_settings = foreign_engine.gate.admit("settings")
        self.assertEqual(foreign_settings, settings)
        fence = self.close()
        self.gate.finish(solo, self.engine.publish(solo))
        for invalid in (foreign_settings, replace(settings), solo):
            with self.subTest(writer=invalid), self.assertRaisesRegex(FixtureError, "live writer admission"):
                self.store.write(SETTINGS, 9, b"unauthorized settings", writer=invalid)
        with self.assertRaisesRegex(FixtureError, "live writer admission"):
            self.store.write(RING, 7, b"wrong writer kind", writer=settings)
        self.gate.finish(settings)
        with self.assertRaisesRegex(FixtureError, "live writer admission"):
            self.store.write(SETTINGS, 9, b"finished writer", writer=settings)
        self.assertNotIn(SETTINGS, self.store.required_inventory())
        with self.assertRaisesRegex(FixtureError, "receipt bound"):
            self.capture(fence)  # the missing ring was not added by a rejected write

    def test_both_admitted_writers_must_finish_while_health_remains_loaded(self):
        solo = self.gate.admit("solo")
        settings = self.gate.admit("settings")
        self.engine.write_ring(solo)
        fence = self.close()
        for kind in ("solo", "settings", "config", "control"):
            with self.subTest(kind=kind), self.assertRaisesRegex(FixtureError, "admission is fenced"):
                self.gate.admit(kind)
        self.assertEqual(self.gate.health(), {"loaded": True})
        with self.assertRaisesRegex(FixtureError, "writers are still active"):
            self.capture(fence)
        self.gate.finish(solo, self.engine.publish(solo))
        with self.assertRaisesRegex(FixtureError, "writers are still active"):
            self.capture(fence)
        self.assertEqual(self.store.capture_calls, 0)
        self.store.write(SETTINGS, 9, b"new settings", writer=settings)
        self.gate.finish(settings)
        self.now = 21
        receipt = self.capture(fence)
        self.assertEqual(receipt.inventory, tuple(sorted((CONFIG, SETTINGS, SESSION, RING))))
        self.gate.check_receipt(fence, receipt)
        self.assertEqual(self.store.capture_calls, 1)
        self.assertEqual(self.gate.health(), {"loaded": True})

    def test_terminal_event_must_match_writer_and_process_generation(self):
        solo = self.gate.admit("solo")
        settings = self.gate.admit("settings")
        self.engine.write_ring(solo)
        fence = self.close()
        self.gate.finish(settings)
        event = self.engine.publish(solo)
        for invalid in (None, replace(event, writer=replace(solo)), replace(event, writer=settings),
                        replace(event, identity=replace(event.identity, generation=4)),
                        replace(event, identity=replace(event.identity, engine_start_ticks=19)),
                        replace(event, done=False), replace(event, cancelled=True)):
            with self.subTest(event=invalid):
                with self.assertRaisesRegex(FixtureError, "misattributed solo terminal"):
                    self.gate.finish(solo, invalid)
                with self.assertRaisesRegex(FixtureError, "writers are still active"):
                    self.capture(fence)
        self.assertEqual(self.store.capture_calls, 0)
        self.gate.finish(solo, event)
        self.gate.check_receipt(fence, self.capture(fence))

    def test_reopen_revokes_receipt_and_new_fence_cannot_use_it(self):
        fence = self.close()
        old = self.capture(fence)
        self.gate.reopen(fence)
        with self.assertRaisesRegex(FixtureError, "no longer active"):
            self.gate.check_receipt(fence, old)
        self.gate.finish(self.gate.admit("settings"))
        new = self.close()
        self.assertNotEqual(old.binding.writer_fence_id, new.binding.writer_fence_id)
        with self.assertRaisesRegex(FixtureError, "no matching validated receipt"):
            self.gate.check_receipt(new, old)
        self.gate.check_receipt(new, self.capture(new))

    def test_receipt_expires_at_deadline(self):
        fence = self.close()
        receipt = self.capture(fence)
        self.now = 29
        self.gate.check_receipt(fence, receipt)
        self.now = 30
        with self.assertRaisesRegex(FixtureError, "fence expired"):
            self.gate.check_receipt(fence, receipt)

    def test_respawn_revokes_receipt_even_with_same_supervisor_generation(self):
        fence = self.close()
        receipt = self.capture(fence)
        self.engine.identity = replace(self.engine.identity, engine_start_ticks=90)
        with self.assertRaisesRegex(FixtureError, "serving identity changed"):
            self.gate.check_receipt(fence, receipt)

    def test_respawn_during_capture_cannot_issue_receipt(self):
        fence = self.close()

        def collect(binding):
            evidence = self.store.capture(binding)
            self.engine.identity = replace(self.engine.identity, generation=4)
            return evidence

        with self.assertRaisesRegex(FixtureError, "serving identity changed"):
            self.capture(fence, collect)

    def test_reopen_during_capture_cannot_issue_receipt(self):
        fence = self.close()

        def collect(binding):
            evidence = self.store.capture(binding)
            self.gate.reopen(fence)
            return evidence

        with self.assertRaisesRegex(FixtureError, "no longer active"):
            self.capture(fence, collect)
        self.gate.finish(self.gate.admit("settings"))

    def test_missing_referenced_ring_fails_closed(self):
        solo = self.gate.admit("solo")
        self.gate.finish(solo, self.engine.publish(solo))
        fence = self.close()
        incomplete = self.store.capture(fence.binding)
        with self.assertRaisesRegex(FixtureError, "receipt bound"):
            self.capture(fence, lambda _: incomplete)
        with self.assertRaisesRegex(FixtureError, "no matching validated receipt"):
            self.gate.check_receipt(fence, incomplete.receipt)

    def test_failed_sync_fails_closed(self):
        solo = self.gate.admit("solo")
        self.engine.write_ring(solo)
        self.gate.finish(solo, self.engine.publish(solo))
        fence = self.close()
        complete = self.store.capture(fence.binding)
        failed = replace(complete, sync_trace=(*complete.sync_trace[:-1], replace(complete.sync_trace[-1], ok=False)))
        with self.assertRaisesRegex(FixtureError, "sync failed"):
            self.capture(fence, lambda _: failed)
        with self.assertRaisesRegex(FixtureError, "no matching validated receipt"):
            self.gate.check_receipt(fence, failed.receipt)

    def test_timeout_remains_failed_when_writer_finishes_late(self):
        settings = self.gate.admit("settings")
        fence = self.close()
        self.now = 20
        self.gate.finish(settings)
        with self.assertRaisesRegex(FixtureError, "drain timed out"):
            self.capture(fence)
        self.assertEqual(self.store.capture_calls, 0)
        with self.assertRaisesRegex(FixtureError, "admission is fenced"):
            self.gate.admit("solo")
        self.gate.reopen(fence)
        self.gate.finish(self.gate.admit("settings"))


if __name__ == "__main__":
    unittest.main()
