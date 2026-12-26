"""Tests for tools/check_isa_guard.py's policy (#795): which functions may hold wider-ISA instructions.  No binary, no GPU.

    python -m unittest tools.test_check_isa_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_guard as G  # noqa: E402


class WideInstruction(unittest.TestCase):
    def test_evex_prefix_is_wide(self):
        self.assertTrue(G.is_wide(0x62, "vmovups", "zmm0, zmmword ptr [rcx]"))
        self.assertTrue(G.is_wide(0x62, "vpmullq", "xmm0, xmm0, xmm6"))      # EVEX with xmm0-15 operands only

    def test_vex_avx2_is_not(self):
        self.assertFalse(G.is_wide(0xC4, "vpinsrd", "xmm1, xmm1, dword ptr [r13 + r9*4 + 0x405fc0], 3"))
        self.assertFalse(G.is_wide(0xC5, "vmovdqu", "ymm0, ymmword ptr [r14]"))

    def test_avx_vnni_and_registers_above_15(self):
        self.assertTrue(G.is_wide(0xC4, "vpdpbusd", "ymm0, ymm1, ymm2"))
        self.assertTrue(G.is_wide(0xC5, "vpxor", "ymm17, ymm17, ymm17"))
        self.assertTrue(G.is_wide(0xC5, "kmovb", "k1, eax"))


class Policy(unittest.TestCase):
    def test_kernel_in_an_anonymous_namespace_of_a_wide_file_is_fine(self):
        self.assertIsNone(G.judge("??$gu_rows@$0BA@$00@?A0xa1d599f5@cpu@kernels@strata@@YAXXZ",
                                  "strata_kernels_cpu:iq_avx512.cpp.obj", "", False, False, False))
        self.assertIsNone(G.judge("strata::kernels::cpu::(anonymous namespace)::gu_rows<18, 1>(int)", None, "", False,
                                  False, True))

    def test_trellis_rows_entry_point_is_fine(self):
        """#3358: tq_avx512.cpp's rows function is behind cpu_avx512_ok() like the other wide kernels."""
        name = "strata::kernels::cpu::tq_detail::tq_rows_avx512(int, unsigned char const*, unsigned long, int)"
        self.assertIsNone(G.judge(name, "tq_avx512.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(name, "tq_cpu.cpp.o", "", False, False, True))      # the same code elsewhere is not

    def test_listed_public_entry_point_is_fine(self):
        self.assertIsNone(G.judge("?act_quant_q8_1@cpu@kernels@strata@@YAXPEBMHAEAUActQ@123@@Z",
                                  "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))

    def test_the_probe_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("?cpu_features@cpu@kernels@strata@@YA?AUCpuFeatures@123@XZ",
                                     "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::cpu_features()", None, "", False, False, True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::iq512_supported(int)", None, "", False, False, True))

    def test_weak_symbol_is_a_violation_even_in_a_wide_file(self):
        why = G.judge("std::vector<float, std::allocator<float> >::_M_realloc_insert(float const&)", None, "", False,
                      True, True)
        self.assertIn("weak", why)

    def test_wide_code_in_another_object_is_a_violation(self):
        self.assertIsNotNone(G.judge("?f@@YAXXZ", "strata_kernels_cpu:pool.cpp.obj", "", False, False, False))

    def test_msvc_vectorizer_guard_is_accepted(self):
        self.assertIsNone(G.judge("?bench@@YAHXZ", "iq_avx2_parity.cpp.obj", "", True, False, False))


class ObjectMatching(unittest.TestCase):
    """The object files of the wide-ISA / init-free lists are matched by translation-unit name: ELF members and MSVC
    map objects of one TU are the same name, and a name that merely ends in a listed one is not that TU."""

    def test_elf_member_forms(self):
        for name in ("expert.cpp.o",
                     "src/kernels/cpu/expert.cpp.o",
                     "libstrata_kernels_cpu.a(expert.cpp.o)",
                     "expert.cpp.o (symbol from plugin)"):
            self.assertEqual(G.object_stem(name), "expert", name)

    def test_windows_map_and_path_forms(self):
        self.assertEqual(G.object_stem("strata_kernels_cpu:expert.obj"), "expert")
        self.assertEqual(G.object_stem("strata_kernels_cpu.lib:q4_moe_cpu_rdna23_avx512.obj"), "q4_moe_cpu_rdna23_avx512")
        self.assertEqual(G.object_stem(r"C:\build\Release\expert.obj"), "expert")
        self.assertEqual(G.object_stem("Release\\Q4S_AVX2.obj"), "q4s_avx2")          # Windows paths and case

    def test_the_real_collision_native_expert_is_not_a_wide_object(self):
        # #795: native_expert.cpp is a baseline TU; a name-suffix match made it look like a wide one
        anon = "strata::kernels::cpu::(anonymous namespace)::q4k_tile_n(int, void const* const*, long long, float*)"
        self.assertIsNone(G.judge(anon, "expert.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge(anon, "strata_kernels_cpu:expert.obj", "", False, False, False))
        for obj in ("native_expert.cpp.o", "native_expert.obj",
                    "src/kernels/cpu/native_expert.cpp.o", "strata_kernels_cpu:native_expert.obj",
                    "ling32_cpu_expert.cpp.o", "ncx_cpu_expert.obj"):
            why = G.judge(anon, obj, "", False, False, True)
            self.assertIsNotNone(why, obj)
            self.assertIn("outside the wide-ISA translation units", why, obj)

    def test_a_listed_object_is_not_matched_by_a_longer_name(self):
        anon = "?gu_rows@?A0xa1d599f5@cpu@kernels@strata@@YAXXZ"
        self.assertIsNone(G.judge(anon, "strata_kernels_cpu:iq_avx512.obj", "", False, False, False))
        self.assertIsNotNone(G.judge(anon, "strata_kernels_cpu:iq_avx512_parity.obj", "", False, False, False))
        self.assertIsNotNone(G.judge(anon, "iq_avx512_parity.cpp.o", "", False, False, True))

    def test_init_free_objects_are_matched_by_name(self):
        self.assertTrue(G.init_free_object("q4s_avx2.cpp.o"))
        self.assertTrue(G.init_free_object(r"C:\build\q4s_avx2.obj"))
        self.assertTrue(G.init_free_object("libstrata_kernels_cpu.a(expert.cpp.o)"))
        self.assertTrue(G.init_free_object("q4_moe_cpu_rdna23_avx512.cpp.o"))
        self.assertFalse(G.init_free_object("native_expert.cpp.o"))     # the baseline TU: not an init-free one
        self.assertFalse(G.init_free_object("other_avx2.cpp.o"))
        self.assertFalse(G.init_free_object(None))

    def test_every_listed_object_has_a_stem(self):
        self.assertEqual(len(G.WIDE_OBJECT_STEMS), len(G.WIDE_OBJECTS))       # no two entries normalize together
        self.assertEqual(len(G.INIT_FREE_STEMS), len(G.INIT_FREE_OBJECTS))
        self.assertEqual(G.INIT_FREE_STEMS - G.WIDE_OBJECT_STEMS, {"nvfp4_avx2", "kq_avx1", "q2_avx1", "iq_avx1", "q4s_avx2"})


if __name__ == "__main__":
    unittest.main()
