#!/bin/sh
set -eu
F=${1:-/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.co}
PAT=${2:-_Alik_}
OBJDUMP=/opt/rocm-6.1.0/llvm/bin/llvm-objdump
awkprog='
{
  if ($1 ~ /^[0-9a-f]+$/ && $2 ~ /^<Cijk_/) {
    n=$2; gsub(/[<>:]/,"",n)
    if (cur!="") printf "%d %d %d %d %s\n", d2, mx, fm, pk, cur
    cur=(index(n,pat)>0)?n:""; d2=0; mx=0; fm=0; pk=0
    next
  }
  if (cur=="") next
  if (index($0,"v_dot2_f32_f16")) d2++
  if (index($0,"v_fma_mix_f32")) mx++
  if (index($0,"v_fmac_f32")) fm++
  if (index($0,"v_pk_fma_f16")) pk++
}
END { if (cur!="") printf "%d %d %d %d %s\n", d2, mx, fm, pk, cur }
'
case "$F" in
  *.co) "$OBJDUMP" -d --arch-name=amdgcn "$F" 2>/dev/null | awk -v pat="$PAT" "$awkprog" ;;
  *)    awk -v pat="$PAT" "$awkprog" "$F" ;;
esac
