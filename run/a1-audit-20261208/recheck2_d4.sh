#!/usr/bin/env bash
# D4: the SHIPPED expression, local anchor=${4-${LEG_ANCHOR-}}
set -uo pipefail
g() { local anchor=${4-${LEG_ANCHOR-}}; echo "arg4='${4-<unset>}' LEG_ANCHOR='${LEG_ANCHOR-<unset>}' -> anchor='[$anchor]' guard=$([ -z "$anchor" ] && echo FIRES || echo dead) certifies=$([ -z "$anchor" ] && echo NO || echo YES)"; }
unset LEG_ANCHOR
g r e strict
g r e strict ""
g r e strict 0
g r e strict 1
LEG_ANCHOR=""
g r e strict
g r e strict ""
LEG_ANCHOR="1"
g r e strict ""
