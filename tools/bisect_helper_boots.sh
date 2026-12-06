#!/bin/sh
# bisect_helper_boots.sh - build a bisect table from RECORDED boot logs. No boot, no GPU.
#
# For every engine boot the bench windows left behind, print:
#   run dir | engine sha16 | prompt tier active | session up | aborts | arm | last line
# Narrows a startup crash to a commit range without spending a validation window:
# identity.txt carries the engine sha, the engine log carries the config fingerprint
# ("two channels on") and the crash ("double free").
#
# Engine logs contain NUL bytes -> strip NUL before grepping (AGENTS.md machine facts).
# Usage:  sh tools/bisect_helper_boots.sh [ROOT]   ROOT default: /mnt/srcds/Strata/bench
set -u
ROOT=${1:-/mnt/srcds/Strata/bench}

find "$ROOT" -name "*identity*" -newermt 2026-12-01 2>/dev/null | while read -r id; do
    dir=`dirname "$id"`
    base=`basename "$id" | sed "s/-[Ii]dentity.*//"`
    sha=`grep -o "sha256: [0-9a-f][0-9a-f]*" "$id" 2>/dev/null | head -1 | cut -d" " -f2 | cut -c1-16`
    [ -n "$sha" ] || sha=unknown
    eng="$dir/$base-engine.log"
    [ -f "$eng" ] || continue
    tier=`tr -d "\0" < "$eng" | grep -c "two channels on"`
    up=`tr -d "\0" < "$eng" | grep -c "session is up"`
    df=`tr -d "\0" < "$eng" | grep -c "double free"`
    last=`tr -d "\0" < "$eng" | grep -v "^$" | tail -1 | cut -c1-52`
    printf "%-44s sha=%-16s tier=%-2s up=%-3s ABORT=%-3s %-20s | %s\n" \
        "`basename "$dir"`" "$sha" "$tier" "$up" "$df" "$base" "$last"
done | sort -u | sort -k1,1 -k6,6
