Production on 127.0.0.1:8009 runs from the untracked directory
/mnt/srcds/Strata/run/port0218-server/serve/, not from the tracked serve/
tree in git. This directory is a byte-for-byte snapshot of that live code set,
read on 2026-12-09.

The files were live at the 02:01:17 restart on 2026-12-09. The same files were
still live at the snapshot read (read-only observation: prod pid 3282279 was
the 02:01:17 process; the process now serving started 02:18:48 as pid 126231
and loads this same untracked tree). server.py is 703,689 bytes, mtime
2026-12-05 14:16, sha256 2d6f2f6bcbb38272a95926b93c2693193a1ff62bfd22dd88a818731a53b5a7f1.

The snapshot holds the contents of the served serve/ directory at the same
relative paths, flat: server.py at this directory's root, web/ and fixtures/ below it.
It has 44 files: 38 Python/data files and 6 web files (plus this README).

FINGERPRINT OF THE LIVE SERVED TREE (authoritative, 295 files):
server-tree b032ddb2bb3adb9bb0e7ba0a1de40a8f7e3a9aea  (run/port0218-server/serve, 295 files, git blob-sha1 list; served by pid 3282279 at the 02:01:17 restart and by pid 126231 from 02:18:48, on :8009)

Method and caveat: the live fingerprint is a git blob-sha1 list, not a
sha256 list. It is sha1 over the LC_ALL=C-sorted lines
"serve/<path>	<git hash-object <path>>" for 295 live files under
run/port0218-server/serve/, excluding backup-*, __pycache__, .tldr, logs and
sockets; the list is newline-terminated. It is only reproducible where the
same bytes are present. Recompute it with git hash-object, never with
sha256sum. The 295-file basis reproduces the recon count exactly; note that the
path form is repo-relative with the serve/ prefix (the bare-path and ./path
forms give different values).

FINGERPRINT OF THIS SNAPSHOT (44 copied files, separate from the live value):
server-tree a2f3159a747fee269da0bc7a79c48d8b3541b413  (serve-prod-snapshot-20261205, 44 files, git blob-sha1 list; same method, paths "serve-prod-snapshot-20261205/<path>")
This covers only the 44 files copied here; it is not the live served-tree
fingerprint and must not be substituted for it.

SECONDARY SNAPSHOT RECORD (sha256 list hash, original brief):
6714a64b0bef111b1434f1ae0d18ca8dfc07e989e9b6465b3a7db76ae046ef81
This is sha256 over the LC_ALL=C-sorted lines "<path> <sha256>" for the same
44 files with paths relative to this directory, newline-terminated (3,493
bytes). It is a content record for the snapshot, not the live fingerprint.

PIN-SHAS: no PIN-SHAS.txt is tracked (git ls-files run/candidate-pin-* shows
only README.md and SHA256SUMS), so the server-tree line above is recorded here
instead of appended to a tracked file.

RUNTIME READS AND WHAT THIS SNAPSHOT COVERS

chat_template.jinja: read by server.py:11065 and used as the fallback at
:11072 when the model pack has no chat template. INCLUDED here, sha256
12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce. This is the gap the earlier snapshot left open.

fixtures/deepseek41/chat_template.jinja: read by dsml.pick_template
(dsml.py:223 and :242-243), called from server.py:11068 when arch is
deepseek41 and the pack template is missing or spells the call block
differently. INCLUDED here, sha256
06cada875e3a04665f9cf47deae9ef32e16ede2c6511205a4031c8b48140d01b, 17,672
bytes, byte-identical to the live file. This is the V4.1 fallback the earlier
snapshot left out; it is now covered.

serve/web/: read by server.py:8454 (fonts), :8486 (flat css/js/svg), :8729
(index.html, monitor.html), and webfiles.py:27-33 (locales, vendor/katex). NOT
duplicated beyond app.js, index.html, history.js, experts.js, ime.js and
locales/he.json. The missing live files are app.css, chats-ui.js, chatstore.js,
components.css, favicon.svg, i18n.js, math-adapter.js, math.js, monitor.html,
monitor.js, preview.js, sprite.svg, tokens.css, the three files under fonts/,
nine locale JSON files (de, en, es, fr, ja, ko, pt, ru, zh), and the whole
vendor/katex/ bundle. The original copy list deliberately did not duplicate
these: tracked-identical assets are in git at 5452364f9a, and the live KaTeX
bundle was explicitly skipped. A browser UI served from this snapshot alone is
therefore incomplete.

chat_golden.json: NOT read by the server. frontend.py:7 only refers to the
model pack's own chat_golden.json; the served copy is read by tests. NOT
INCLUDED.

tool_parser_golden.json: read only by test_tool_format.py:24, not by the
server; it is present because the original copy list asked for it.

Model and engine files (pack tokenizer/vocab/merges, BUILD.json) are outside
the serve tree and are not part of this snapshot.

RESTART COMPLETENESS: the snapshot is restart-complete for both runtime
chat-template reads: the pack fallback chat_template.jinja and the DeepSeek
V4.1 fallback fixtures/deepseek41/chat_template.jinja are present. It is not
fully restart-complete for every runtime read: the browser web assets remain
the curated subset listed above.

Not copied on purpose: serve/server_parts/ (dead copy), serve/backup-*,
__pycache__, .pytest_cache, tests and test helpers (including
mcp_fake_server.py), .tldr, logs, sockets, chat_golden.json and the remaining
fixtures/ entries; only fixtures/deepseek41/chat_template.jinja is kept,
because the server reads it at runtime. tool_parser_golden.json is test-only
but present because the original copy list asked for it.

Per-file sha256 (path sha256):

__init__.py 124077374d3ca9a84e069365dcbf6c09faa25e2e6f4b11e4aaee06c24f81b74e
appendlog.py 5561c3accbc1fe598119abd955f20767d69ba37e43d8beb260be4b747600c7ed
cache_drop.py 49dbc6e301f5f4005d7a30ebc8a0ea16a5df42a40e969aa93fc8c8df8711d618
chat_template.jinja 12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce
commit_limit.py ee67c5cf47e9950a2d9f407a7e753d4f222c8af41236e31bd05d4b2649212044
cpu_affinity.py 51d4b777173824e7cfd715d3baf11424d37912094a4c4ae00cba64c4c12781c2
ds_pictures.py 6ca33d871cdc39bb17daf6340df3c0f347523467956953960e3827b5f71f58a8
dsml.py 27717ea9099dcdff1f61203d5104c9cab1a3e3b45962edcfa02d5586e723255d
expert_heat.py a88146be9533806ec17848c179d1df53e3021c99e8e1917af8704814b306399c
fixtures/deepseek41/chat_template.jinja 06cada875e3a04665f9cf47deae9ef32e16ede2c6511205a4031c8b48140d01b
frontend.py 15ffd776ff22f077ba9c9c6df0e4b020654a17ad79c0df4dfb17916108ec8423
hy4_dialect.py 51e9e2d27fef2bf7819127fd6a6f9fc6f3ebc8f48ec75e6522de4dfa8cca4263
hy4_kind.py 1e36782f5590b633101f068d409388c09a97ed0f992cdc70dff93c29e94d1f71
images.py c603455c628fabdbcac6e665b0f44a7ed69c4e86c659a2ce61964df7eab3bd4d
keepawake.py 874d33da4aff553c12da2ded297a6856dce48e09877167f9c387b667cd7b060f
lastrun.py 4d2c478f9aee64b5041ce7fc961697991afa520c4b788ca597a27c486d597df7
launch_identity.py d00c717832154c6eb4fafab5e5106f46b4347f10198ffc0ad91ae4e85dfdd21e
lifeline.py 420dc78e81818cb6d3379b3972e3fbc4e50c48b5b060e4ebd97ed328b002fb35
loader_diag.py bcc91b73d37163dae7598c76c2029e7ae70bc8910179467bf0fdc5b9dde66480
logit_bias.py a914a2799246b4492b9b6f4252b6bb72f063aa713675084c5fa83f811ad10927
mcp.py df9bc644897d7318fb24bad57cb83807701152341d37f0a6e0872f5ca20fec00
nonblocking_out.py 05e3d46c38eeeaac4975591d4c2854d53db125f442e9fb6e5ac5529ade821c10
oomd_pacer.py a7342fa46621b1d9a49858be3b2753c1afe4dba801015d37bdd1cb7bd276c614
owner_guard.py 4a098c3315d5efb65f2a20a08c59fa57f24cae05ee7122e10cd82e594a00be45
prometheus.py 3b46bdfab7b02c063a54a041b457d7f15fc0f25c51addc67d63a1c147f3fd6d0
ready.py 028441f8a64dedee1d76530eae435222f79563b0562af052b3d9966a06a145b6
replicas.py a4ddf8089ccfb75a0ebf49b3865df8fbc73455834547be2a3b64b7b8b6840038
responses.py 62db6b37f4ba10c5580beaae8942c61861565afc9f5359de67c2375998758643
runconfig.py a87c4595126390bd996f24433de50694e27c894ba40a525eea47f308da5807bb
server.py 2d6f2f6bcbb38272a95926b93c2693193a1ff62bfd22dd88a818731a53b5a7f1
session_save_retry.py a474a0ae50fd22a24308298d5edfe9a47200bc7bdd0bae4f08957ed063a45977
split.py 06033634aa82a6a37b9d0a2cde2362bf67db3ad24260de3c7a5b6ad9fd88b2c0
structured.py 5502daeae3699246bf9d60ce18129a1390d7448ebc0c1c45ea70abede9fefe1f
telemetry.py 99a31deee7d7afbcebe2df605ad817b69d6d02fb5320e94b9fd9b6811a395782
tool_parser_golden.json 9367395fbb0f468b738573f4fb2071eea1a71eadb74900ded6048597a2b2f807
toolformat.py ed738bf34620cee7e7cdeed65603c54f03ef409fc9ce2d3c288ef211b326330c
web/app.js 9472c8dd864145567a30abe2b7a576b948f2cab64318276af58e9ee44661ccab
web/experts.js fad9e93703139e94e67aaa064dc3ecfeff381a9a6ba87b579e81b5850a37bcc3
web/history.js 3b1fbe3844fc9a2053846df7d2277cf460e73d4db9f65ebf62a02311981668a6
web/ime.js 210a01b61379dcc70a374c55e0a2e41f93219d4f7ed840b49cf4ce7303a838b6
web/index.html c1705cf4fce7347e7e882a54dcc872bf3a4ac23fcf6a3f23a28db371107463a0
web/locales/he.json e20f0f9af0323322273b3bd7c51c563c78f7b30b801ab021bd27f346386fd501
webfiles.py fc9f671c043448d8be79866dff6cd3710aa45cbd8c977593db510a95121ebc04
winjob.py c20a1f0ea4a8a300ba406de1e8860bbf10121d71eef454a9d9e5dc03a7d57200

The 70 files that differ from tracked serve/ at 5452364f9a:

At the snapshot read the served tree had 295 files on the comparison basis
(the served files excluding backup-*, __pycache__ and .tldr) against 197
tracked files: 125 identical, 70 differ, 100 exist only in the served tree.
No commit matches the served tree; the best match is 127/295 at eea228b8.
The 70 differing files are:

__init__.py
cpu_affinity.py
fixtures/fake_sd_cli.py
frontend.py
images.py
lifeline.py
mcp.py
mcp_fake_server.py
replicas.py
responses.py
runconfig.py
server.py
split.py
structured.py
telemetry.py
test_anthropic_base_url.py
test_context_overflow.py
test_engine_arch_note.py
test_exif_orientation.py
test_family_name.py
test_fatal_recovery.py
test_frontend.py
test_images.py
test_keepawake.py
test_mcp.py
test_mcp_media.py
test_model_card_sampling.py
test_monitor.py
test_native_tool_parser.py
test_parallel.py
test_parallel_yield.py
test_parser_call_scan.py
test_parser_track.py
test_q36_config.py
test_ready_timeout.py
test_reasoning_tools.py
test_replicas.py
test_request_accounting.py
test_responses.py
test_security.py
test_server.py
test_slots.py
test_split.py
test_stop_closed_pipe.py
test_stop_holdback.py
test_stream_ownership.py
test_structured.py
test_tool_corpus.py
test_vision_elastic.py
test_vision_workdir.py
test_vram.py
test_web_history.js
test_winjob.py
web/app.css
web/app.js
web/chats-ui.js
web/history.js
web/i18n.js
web/index.html
web/locales/de.json
web/locales/en.json
web/locales/es.json
web/locales/fr.json
web/locales/ja.json
web/locales/ko.json
web/locales/pt.json
web/locales/ru.json
web/locales/zh.json
web/vendor/katex/dist/katex.min.js
winjob.py

Warning: changing STRATA_PROD_WORK, or restarting production from this
snapshot directory, is an operator decision that needs a window. This snapshot
is a record of the served code, not a promotion; the live prod tree was not
modified.
