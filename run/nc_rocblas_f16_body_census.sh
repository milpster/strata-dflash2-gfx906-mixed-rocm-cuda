#!/bin/sh
set -eu
OBJDUMP=/opt/rocm-6.1.0/llvm/bin/llvm-objdump
LIB=${1:-/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.co}
OUT=${2:-run/nc_f16_body_census.tsv}
"$OBJDUMP" -d --arch-name=amdgcn "$LIB" | awk '
{
  if ($1 ~ /^[0-9a-f]+$/ && $2 ~ /^<Cijk/) {
    n=$2; gsub(/[<>:]/,"",n); mt=""
    if (match(n, /MT[0-9]+x[0-9]+x[0-9]+/)) mt=substr(n, RSTART, RLENGTH)
    cur=""
    if (index(n,"_HHS_")) cur="HHS " mt
    else if (index(n,"_HSS_")) cur="HSS " mt
    else if (index(n,"_HB_")) cur="HB " mt
    else if (index(n,"_I8II_")) cur="I8II " mt
    next
  }
  if (cur=="") next
  if (index($0,"v_dot2_f32_f16")) d2[cur]++
  if (index($0,"v_dot2c_f32_f16")) d2c[cur]++
  if (index($0,"v_dot4_i32_i8")) d4[cur]++
  if (index($0,"v_fma_mix_f32")) mix[cur]++
  if (index($0,"v_fmac_f32")) fm[cur]++
  if (index($0,"v_pk_fma_f16")) pk[cur]++
}
END {
  print "family mtile dot2_f32_f16 dot2c dot4_i32_i8 pk_fma_f16 fma_mix_f32 fmac_f32"
  for (k in mix) printf "%s %d %d %d %d %d %d\n", k, d2[k], d2c[k], d4[k], pk[k], mix[k], fm[k]
  for (k in d2) if (!(k in mix)) printf "%s %d 0 0 %d 0 0\n", k, d2[k], pk[k]
  for (k in pk) if (!((k in mix) || (k in d2))) printf "%s 0 0 0 %d 0 0\n", k, pk[k]
  for (k in d4) if (!((k in mix) || (k in d2) || (k in pk))) printf "%s 0 0 %d 0 0 0\n", k, d4[k]
}' | sort > "$OUT"
wc -l < "$OUT"
