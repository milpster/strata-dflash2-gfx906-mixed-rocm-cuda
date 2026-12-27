NemoChonk tokenizer pre name: tekken-num3 resolved
2026-12-27, fixer lane, branch nemochonk-merge HEAD a78d7751dd

QUESTION
The GGUF says tokenizer.ggml.pre = "tekken-num3" (verified by reading the KV, not a report).
strata_tokenizer.py claimed only "nemochonk", so Tokenizer.from_gguf() on the pack refused it
with UnknownPreTokenizer. One earlier recon said tekken-num3, another said gpt2; both were
partly right: tokenizer.ggml.model = "gpt2" (the byte-level BPE kind), tokenizer.ggml.pre =
"tekken-num3" (the split rule). They are different keys.

EVIDENCE
journal/dump_nemochonk_gguf_tokenizer_metadata_20261227.py
  NemoChonk-...-00001-of-00002.gguf: model=gpt2 pre=tekken-num3 tokens=262144 merges=532391
  special=1000 token_types[0..3]=3 bos=1 eos=2 pad=11 add_bos=True add_eos=False
  the -00002 shard and mmproj-F16.gguf carry no tokenizer keys (only the first shard does)
journal/scan_gguf_pre_names_nemochonk_20261227.py  same facts, and pre=None for the other files.

DOES THE PYTHON RULE REPRODUCE THE C++ TOKENIZER
C++ side: engine/src/nemochonk/nc_tekken.hpp match_tekken_v15_piece (L364-443) with the Unicode
tables in nc_tekken_unicode.hpp; digit arm at L398-403 groups from the RIGHT:
   rem = (run_length % 3);  take rem==0 ? 3 : rem
so 1234567 -> "1","234","567". That is byte-identical to the Python pattern arm
   \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
Both are left-to-right with the same lookahead, so both produce the same groups; the C++ rem
form only looks different.

Checked three ways:
1. match_tekken_v15_piece transcribed to Python and run against regex on NEMOCHONK_PATTERN:
   journal/compare_engine_matcher_vs_python_pattern_20261227.py -> ALL MATCH: 35 hand cases
   (digits, contractions, punctuation with the [\r\n/]* tail, whitespace, CRLF, CJK, emoji,
   combining marks, Arabic-Indic digits, superscripts) plus every bench corpus and a 400k-char
   slice of wiki.test.raw, piece for piece.
2. Ids, not just pieces: journal/verify_engine_encoder_equals_python_tokenizer_20261227.py
   builds the engine's own encode_plain path (GGUF bytes_to_rank, lowest-rank-first BPE,
   byte fallback) and compares against Tokenizer(...,"nemochonk"): ALL MATCH on all 8 bench
   corpora (146378 / 59399 / 2039 / 81433 / 8110 / 121990 / 205777 / 2039 ids).
3. Independent third opinion: journal/crosscheck_tiktoken_vs_python_tekken_20261227.py uses
   tiktoken (Rust regex engine) with the same pattern and the GGUF ranks: ALL MATCH on the same
   8 corpora plus the whole wiki.test.raw (585826 ids).

ONE REAL DIFFERENCE FOUND: THE RULES ARE NOT IDENTICAL IN GENERAL
The engine does not use \p{L}/\p{N}; it uses hand-generated range tables
(journal/compare_engine_unicode_tables_vs_regex_20261227.py). Compared over all 1,114,112
codepoints, 4700 disagree with regex 2025.11.3, in 25 runs:
  - U+323B0-U+33479: 4298 codepoints, CJK Extension J, entirely absent from the engine's tables
  - 23 further runs of 1-115 codepoints in newer blocks (U+088F, U+0C5C, U+A7CE.., U+11DB0-11DDB,
    U+18D80-18DF2, U+16EA0..., and 13 codepoints where kCatN differs)
is_ws equals \s exactly over U+0000-U+FFFF (0 mismatches).
Fuzzing confirms the divergence is real, not theoretical: of 4000 random strings drawn mostly from
the drift codepoints, 2727 split into different pieces, and 52 of 1500 such strings encode to a
different number of ids. Example: U+326C7 U+32DEE U+32C50 splits as one piece in the engine and
as two in this pattern. The ENGINE is the one that is wrong there: our pattern is the model's own
tekken.json config.pattern, which is also what mistral_common encodes with, so the engine is the
copy that has drifted.
It does not change any number in this report: none of the corpora contain a single drift
codepoint - all 8 bench files are pure ASCII (0 non-ASCII characters), and archive/Downloads/
wiki.test.raw has 2568 non-ASCII characters of 2,577,112, none of them in the drift set. That is
also why wiki.test.raw matches tiktoken id for id. Any future corpus with CJK Ext-J or the newer
blocks would differ from the engine, and the engine's table would be the thing to fix.

WHAT WAS CHANGED
terminal/tools/strata_tokenizer.py
  NEMOCHONK_PRES = ("nemochonk", "tekken-num3") with the reasoning above in the comment.
  extract(): shipped pre_pattern now NEMOCHONK_PATTERN when the rule is "nemochonk". Before this
  the "not o200k => qwen35" fallback would have written the QWEN35 pattern for a NemoChonk GGUF;
  unreachable while the name was refused, reachable the moment it is accepted. This is the one
  behaviour change that the alias would otherwise have introduced silently.
tools/nemochonk_benchmark_regime.py
  load_tokenizer_counter() now builds the tokenizer from the GGUF's own pre name and no longer
  substitutes "nemochonk"; the note says both names are the same claimed rule.
terminal/tools/test_strata_tokenizer.py
  new test_tekken_num3_is_the_nemochonk_rule_and_its_pattern_is_shipped: from_gguf with a
  synthetic pre=tekken-num3 GGUF loads, splits 1234567 -> 1/234/567, and extract() ships
  NEMOCHONK_PATTERN (asserted != QWEN35_PATTERN).
terminal/serve/test_nemochonk_tokenizer.py
  test_pre_tokenizer_names now expects "tekken-num3" -> "nemochonk" and still refuses near
  misses ("tekken", "tekken-num2", "tekken_num3", "Tekken-num3").
  new test_tekken_num3_splits_exactly_like_nemochonk.

NOT CHANGED
The C++ side needs no edit; engine/src/nemochonk/nc_tekken.hpp never reads tokenizer.ggml.pre.
The Unicode tables were not regenerated (that would be a build-and-validate change, and the
difference is provably inert on the corpora; see above).

EXACT TOKEN COUNTS AND 120k PREFIX OFFSETS
journal/tokenize_nemochonk_corpus_20261227.py, pre='tekken-num3', vocab 262144, 31.6 s, no
writes, offline. All bench corpora are pure ASCII so char offset == byte offset there.

file                          chars     ids  t/char  120k cut (byte)  120k blocks
dec144k.ctx796618.bin        796618  146378  0.1837  652989          1
tg120k.ctx663838.bin         663838  121990  0.1838  652989          1
tg200k.ctx1119819.bin       1119819  205777  0.1838  652989          1
pp239k.ctx323200.bin         323200   59399  0.1838  -               0 (too short)
pp80k.ctx442851.bin          442851   81433  0.1839  -               0
pp8k.ctx44257.bin             44257    8110  0.1832  -               0
pp2k / ttft2k.ctx11064.bin    11064    2039  0.1843  -               0
archive/Downloads/wiki.test.raw 2577112 chars 585826 ids 0.2273  520072 chars
                              / 520871 bytes                                4 blocks

The three bench files that can carry a 120k block are THE SAME BYTES: tg200k starts with all of
dec144k, which starts with all of tg120k, which starts with all of pp80k. First 120000-token
block, sha256(utf8) 2beacdf59f664571..., identical for dec144k, tg120k and tg200k
(bytes 0-652989). Cause: bench/ab-v0210/rpcprof/champions_prepare.py build_paired_prompt()
draws one random.Random(1729) word stream and truncates it per ctx, documented there at L248-260.
So the bench tree supplies exactly ONE distinct 120k block, not three.
Distinct 120k blocks available: archive wiki.test.raw 4 (spans 0-520072, 520072-1056625,
1056625-1578061, 1578061-2104170 chars; sha 5b985f6d..., ca6ecb88..., 6d230535..., 1ba5632c...),
repo data/quant_quality/wikitext2/wiki.test.raw 2 (292773 ids), bench tree 1.
Three distinct blocks are therefore available from the archive wiki alone - which is what
tools/nemochonk_benchmark_regime.py already says and does (its numbers match mine exactly).

Note the offset unit: the regime doc's wiki spans are in CHARACTERS (520072), the byte offset of
the same cut is 520871. The corpora are read as text and the engine counts tokens over UTF-8, so
report whichever unit the consumer wants, never mix them.

VALIDATION RUN (light, no GPU, no build)
python -m pytest terminal/tools/test_strata_tokenizer.py terminal/serve/test_nemochonk_tokenizer.py
  -> 23 passed, 16 skipped
  skipped ones need the pack's tokenizer.json / tekken.json, which are not on this box
python -m pytest terminal/serve/test_nemochonk_tekken.py terminal/serve/test_nemochonk_kind.py
  -> 36 passed, 4 skipped
python -m pytest terminal/serve/test_nemochonk_serve_e2e.py -> 27 passed
python -m pytest terminal/serve/test_nemochonk_{dialect,format,turns,render}.py -> 67 passed
python -m pytest tools/test_nemochonk_benchmark_regime.py -> 53 passed
python -m pytest terminal/tools/test_gguf_paths.py terminal/tools/test_gguf_reader_malformed.py
  -> 18 passed
Not run: nothing on gfx906, nothing compiled (host compiles were paused), no engine started.