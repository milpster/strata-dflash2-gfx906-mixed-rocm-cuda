#!/usr/bin/env bash
# repair_journal_line_separators_20261208.sh - inserts the missing newline before journal
# entry headers that were glued onto an unterminated previous line (append without trailing
# newline). Adds newlines ONLY: proven by sha256 of the file with ALL newlines stripped,
# before vs after. No entry text edited, removed or reordered.
set -uo pipefail
f="bench/fault-va/out/live-racedraw-20261204/JOURNAL-live-racedraw-20261204.md"
b_bytes=$(wc -c < "$f"); b_nl=$(tr -cd '\n' < "$f" | wc -c)
b_hash=$(tr -d '\n' < "$f" | sha256sum | cut -d' ' -f1)
cp "$f" "$f.pre-sep-repair-20261208"
perl -0777 -i -pe 's/([^\n])(2026-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]x - )/$1\n$2/g' "$f"
[ -n "$(tail -c 1 "$f")" ] && printf '\n' >> "$f"
a_bytes=$(wc -c < "$f"); a_nl=$(tr -cd '\n' < "$f" | wc -c)
a_hash=$(tr -d '\n' < "$f" | sha256sum | cut -d' ' -f1)
echo "before bytes=$b_bytes newlines=$b_nl stripped_sha=$b_hash"
echo "after  bytes=$a_bytes newlines=$a_nl stripped_sha=$a_hash"
echo "newlines_added=$((a_nl-b_nl)) bytes_added=$((a_bytes-b_bytes)) (must be equal)"
if [ "$b_hash" = "$a_hash" ]; then echo "CONTENT-UNCHANGED: PASS (only newlines differ)"; else echo "CONTENT-UNCHANGED: FAIL - cp $f.pre-sep-repair-20261208 $f"; fi
echo "longest-line-chars-after=$(awk '{print length($0)}' "$f" | sort -rn | head -1)"
echo "total-lines=$(wc -l < "$f")"
echo "newest entry now readable by tail -1:"; tail -1 "$f" | head -c 120; echo
