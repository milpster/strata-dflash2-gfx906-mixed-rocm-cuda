#!/bin/sh
set -eu
OBJDUMP=/opt/rocm-6.1.0/llvm/bin/llvm-objdump
LIB=${1:-/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/TensileLibrary_gfx906.co}
OUT=${2:-run/nc_rocblas_f16_isa_census_gfx906.tsv}
"$OBJDUMP" -d --arch-name=amdgcn "$LIB" | awk '
{
  if ($1 ~ /^[0-9a-f]+$/ && $2 ~ /^<Cijk/) {
    n=$2; gsub(/[<>:]/,"",n); cur=""
    if (index(n,"_HHS_")) cur="HHS"
    else if (index(n,"_HSS_")) cur="HSS"
    else if (index(n,"_HB_")) cur="HB"
    else if (index(n,"_SB_")) cur="SB"
    else if (index(n,"_I8II_")) cur="I8II"
    else if (index(n,"_BSS_")) cur="BSS"
    else if (index(n,"_BBS_")) cur="BBS"
    if (cur!="") seen[cur]=1
    next
  }
  if (cur=="") next
  if (index($0,"v_dot2_f32_f16")) d2[cur]++
  if (index($0,"v_dot2c_f32_f16")) d2c[cur]++
  if (index($0,"v_dot4_i32_i8")) d4[cur]++
  if (index($0,"v_pk_fma_f16")) pk[cur]++
  if (index($0,"v_fma_mix_f32")) mix[cur]++
  if (index($0,"v_fmac_f32")) fm[cur]++
  if (index($0,"v_fma_f32")) f32[cur]++
  if (index($0,"v_mfma")) mfma[cur]++
}
END {
  print "code dot2_f32_f16 dot2c dot4_i32_i8 pk_fma_f16 fma_mix_f32 fmac_f32 fma_f32 mfma"
  for (c in seen) printf "%s %d %d %d %d %d %d %d %d\n", c, d2[c], d2c[c], d4[c], pk[c], mix[c], fm[c], f32[c], mfma[c]
}' | sort > "$OUT"
cat "$OUT"
