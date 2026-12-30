#!/usr/bin/env python3
import json, sys
sys.path.insert(0, '/mnt/srcds/land-nemochonk/merge/tools')
import nemochonk_benchmark_regime as R

GGUF = '/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
CHUNKS = '/mnt/srcds/land-nemochonk/merge/out/window_binaries_20261227/nemochonk_regime_chunks.json'
target = int(sys.argv[1])
out = sys.argv[2]
chunks = json.load(open(CHUNKS))['chunks']
text = chunks[0]['text']
print('block0 chars', len(text), 'declared tokens', chunks[0]['tokens'], 'sha', chunks[0]['sha256'][:16])
count = R.load_tokenizer_counter(GGUF, None)
print('tokenizer source', count.source)
end = R.exact_span_end(text, 0, target, count)
print('exact_span_end ->', end)
if end is None:
    raise SystemExit('exact_span_end returned None for %d tokens' % target)
sub = text[:end]
n = count.prompt_tokens([{'role': 'user', 'content': sub}], 'none')
print('substring chars', len(sub))
print('counted prompt_tokens (chat template, reasoning none) =', n)
json.dump({'messages': [{'role': 'user', 'content': sub}],
           'max_tokens': 16, 'temperature': 0, 'seed': 1, 'stream': True,
           'reasoning_effort': 'none',
           'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'none'}},
          open(out, 'w'))
print(out, 'written')
