#!/usr/bin/env bash
set -euo pipefail

if (( $# )); then
    echo "Usage: $0 (compile and inspect only)" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
build="$here/build-nc-dense-gfx906"
rocm=/opt/rocm-6.1.0
llvm="$rocm/llvm/bin"
xnack=/home/srcds/rocm-gfx906-xnack/lib
export PATH="$rocm/bin:$PATH"
export LD_LIBRARY_PATH="$xnack:$rocm/lib"
mkdir -p -- "$build"
export TMPDIR="$build"
exe="$build/nc_dense_gfx906"
src="$here/nc_dense_gfx906.hip"

(cd -- "$here" && sha256sum nc_dense_gfx906.hip build_nc_dense_gfx906.sh) > "$build/source.sha256"
cat "$build/source.sha256"

"$llvm/clang++" -x hip --rocm-path="$rocm" --offload-arch=gfx906 \
    --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem "$rocm/include" \
    -O3 -std=c++17 -DNC_DENSE_STANDALONE "$src" \
    -L"$xnack" -L"$rocm/lib" -l:librocblas.so.4 -l:libamdhip64.so.6 -o "$exe"

ldd "$exe" > "$exe.ldd"
cat "$exe.ldd"
grep -Fq "librocblas.so.4 => $xnack/librocblas.so.4 " "$exe.ldd"
grep -Fq "libamdhip64.so.6 => $rocm/lib/libamdhip64.so.6 " "$exe.ldd"
if grep -q 'not found' "$exe.ldd"; then exit 1; fi

"$llvm/llvm-objcopy" --only-section=.hip_fatbin -O binary "$exe" "$exe.fat"
target=$("$llvm/clang-offload-bundler" --type=o --list --input="$exe.fat" | awk '!/^host-/')
case "$target" in
    hip-amdgcn-amd-amdhsa--gfx906|hipv4-amdgcn-amd-amdhsa--gfx906) ;;
    *) echo "Unexpected device bundle: $target" >&2; exit 1 ;;
esac
"$llvm/clang-offload-bundler" --type=o --unbundle --targets="$target" \
    --input="$exe.fat" --output="$exe.co"
"$llvm/llvm-readelf" --notes "$exe.co" > "$exe.notes"
"$llvm/llvm-objdump" -d --mcpu=gfx906 "$exe.co" > "$exe.isa"
grep -E '\.(name|group_segment_fixed_size|private_segment_fixed_size|[vs]gpr(_spill)?_count|wavefront_size):' "$exe.notes"

awk '
    /^  - \.args:/ { flush(); kernels++ }
    /\.name:/ { name = $NF }
    /\.private_segment_fixed_size:/ { priv = $NF }
    /\.group_segment_fixed_size:/ { lds = $NF }
    /\.sgpr_count:/ { sgpr = $NF }
    /\.vgpr_count:/ { vgpr = $NF }
    /\.sgpr_spill_count:/ { sspill = $NF }
    /\.vgpr_spill_count:/ { vspill = $NF }
    /\.wavefront_size:/ { wave = $NF }
    function flush() {
        if (name == "") return
        if (priv != 0 || sspill != 0 || vspill != 0) { printf "SPILL %s priv=%s sgpr=%s vgpr=%s\n", name, priv, sspill, vspill; bad = 1 }
        if (name == "nc_dense_dot2_gfx906") {
            dense = 1; dense_sgpr = sgpr; dense_vgpr = vgpr; dense_lds = lds; dense_wave = wave
            if (vgpr != 64 || lds != 12800 || wave != 64) { printf "DENSE layout vgpr=%s lds=%s wave=%s\n", vgpr, lds, wave; bad = 1 }
        }
        priv = lds = sgpr = vgpr = sspill = vspill = wave = ""
    }
    END {
        flush()
        printf "Resource check: %d device kernels, dense vgpr=%s sgpr=%s lds=%s wave=%s spills=%s\n", kernels, dense_vgpr, dense_sgpr, dense_lds, dense_wave, bad ? "FAIL" : "none"
        if (bad || !dense || dense_sgpr != 20) exit 1
    }
' "$exe.notes"

awk '
    /<nc_dense_dot2_gfx906>:/ { kernel = 1 }
    kernel && $1 == "v_dot2_f32_f16" {
        group = int(dot++ / 32)
        if (!rows[group, $3]++) nr[group]++
        if (!cols[group, $4]++) nc[group]++
        if (pairs[group, $3, $4]++) bad = 1
    }
    kernel && /v_fma_mix_f32|v_fma[c]?_f32|v_pk_fma_f16/ { other++ }
    kernel && /ds_read_b128/ { lds++ }
    kernel && /s_barrier/ { barrier++ }
    kernel && /global_store_dwordx4/ { stores++ }
    /s_endpgm/ { kernel = 0 }
    END {
        printf "Static instructions: dot2=%d other_mac=%s ds_read_b128=%d barrier=%d stores=%d\n", dot, other ? other : 0, lds, barrier, stores
        if (dot != 288 || other || lds != 27 || barrier != 2 || stores != 8 || bad) exit 1
        for (i = 0; i < 9; ++i) if (nr[i] != 8 || nc[i] != 4) exit 1
    }
' "$exe.isa"
echo "Compile-only verification passed: $exe"
