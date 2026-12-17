#!/usr/bin/env bash
# Proves the D4 parameter-expansion behaviour: an EMPTY $4 collapses to 1,
# so the class_gate empty-anchor guard can never fire; a literal "0" survives.
set -uo pipefail
g() { local anchor=${4:-${LEG_ANCHOR:-1}}; echo "arg4='${4-<unset>}' LEG_ANCHOR='${LEG_ANCHOR-<unset>}' -> anchor='[$anchor]' guard=$([ -z "$anchor" ] && echo FIRES || echo dead)"; }
LEG_ANCHOR=""
g r e strict ""
g r e strict 0
g r e strict 1
LEG_ANCHOR="1"
g r e strict ""
