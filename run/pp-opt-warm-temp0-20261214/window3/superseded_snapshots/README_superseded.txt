SUPERSEDED SNAPSHOTS - window3
Written 2026-12-16. Plain text, no other purpose.

WHY THIS DIRECTORY EXISTS

Two files sat beside the live briefs in window3 under names that said
"trimmed_check" and did not say "backup" or "superseded". Each was a
byte-identical copy of an EARLIER revision of a live document, written by a
lane that was mid-edit. A later window or a later agent could have read one
of them believing it was the brief, and so silently used text that predates a
correction. The two files were moved here, not deleted, so they stay readable
and auditable but cannot be mistaken for the live documents.

Source for the "captured version" timestamps below: window3_directory_inventory_and_disclosure_check.txt,
line 416. The hashes, sizes, line counts and the fact that each differs from
its live document were re-verified directly at move time.

------------------------------------------------------------
FILE 1: a2_trimmed_check.txt
------------------------------------------------------------
location now : window3/superseded_snapshots/a2_trimmed_check.txt
size         : 58276 bytes
lines        : 283
sha256       : b5b0c779f2143af6ffba39bffbdb358b3a8c2e6e0a50269abbc0d595ee61753c
mtime        : 2026-12-16 10:20:45 +0100 (unchanged by the move)

what it is   : a superseded copy of window3/a2_window_brief.txt, holding the
               text that document had at 2026-12-16 10:18:42.

the live document has since changed. a2_window_brief.txt today is:
               60713 bytes, 293 lines,
               sha256 49b65bac6cbe924cc6f08ece9ee0f21d1e57227496b634091e05260fc0329a28,
               mtime 2026-12-16 10:19:28 +0100.
               The two differ from line 215 onward (5 changed lines), so the
               text in this directory is NOT the current brief. Read
               window3/a2_window_brief.txt, never this file.

------------------------------------------------------------
FILE 2: fixq_trimmed_check.txt
------------------------------------------------------------
location now : window3/superseded_snapshots/fixq_trimmed_check.txt
size         : 32029 bytes
lines        : 421
sha256       : 15ada88ec8fc886649ca19946ad34953c3639e871dbaec4184f2967f928f2428
mtime        : 2026-12-16 10:20:45 +0100 (unchanged by the move)

what it is   : a superseded copy of window3/fix_qualification_window_brief.txt,
               holding the text that document had at 2026-12-16 10:06:23.

the live document has since changed. fix_qualification_window_brief.txt today is:
               34657 bytes, 453 lines,
               sha256 8a33e429f847982c9e7969c9c61cd5e50c353b71104e6ee7ac00e7684c6abccc,
               mtime 2026-12-16 10:20:00 +0100.
               The two differ from line 337 onward (27 changed lines), so the
               text in this directory is NOT the current brief. Read
               window3/fix_qualification_window_brief.txt, never this file.

------------------------------------------------------------
Nothing in this directory is an input to any run. No harness, runner, brief
or config references these two files. They are agent scratch, kept only so
the earlier text remains auditable.

------------------------------------------------------------
VERIFICATION NOTE
------------------------------------------------------------
Both files above were hashed in this directory on 2026-12-16 at about
10:24 +0100, after the move, and matched the hashes recorded above exactly.
The move was a rename within the same directory tree, so size, line count,
content and mtime are all unchanged from before it.

Other live documents in window3 were being edited by another lane while this
cleanup ran. The live-document hashes quoted above for a2_window_brief.txt and
fix_qualification_window_brief.txt were still correct at that same time, but
any live brief can change again. Always re-hash the live document before
trusting a hash written here.
