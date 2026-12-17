#!/usr/bin/env python3
import json
d = json.load(open("/mnt/srcds/Strata/run/quality-window-20261210/items-part-b-ordered.json"))
items = d["items"]
fails = [e for e in items if not e["her_passed"]]
passes = [e for e in items if e["her_passed"]]
assert d["item_count"] == len(items) == 175, len(items)
assert len({e["index"] for e in items}) == 175
assert len({e["question_id"] for e in items}) == 175
assert items == fails + passes, "order rule broken"
assert [e["index"] for e in fails] == sorted(e["index"] for e in fails)
assert [e["index"] for e in passes] == sorted(e["index"] for e in passes)
assert [e["frozen_position"] for e in items] == list(range(175))
assert d["matched"] == 175 and d["unmatched"] == 0
assert d["source_her_list"]["sha256_verified"] is True
print("OK entries=%d fails_first=%d passes=%d matched=%d unmatched=%d" % (len(items), len(fails), len(passes), d["matched"], d["unmatched"]))
print("ordering_rule:", d["ordering_rule"])
tot = sum(e["her_tokens"] for e in items)
print("sum her_tokens=%d mean=%.1f (her summary avg_tokens=%s)" % (tot, tot/175, d["source_her_list"]["summary_record"]["avg_tokens"]))
for e in items[:3] + items[-3:]:
    print("pos=%3d her_i=%3d pass=%s tok=%6d qid=%-14s title=%r" % (e["frozen_position"], e["her_index"], e["her_passed"], e["her_tokens"], e["question_id"], e["question_title"]))
