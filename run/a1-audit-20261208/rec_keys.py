import json, sys
for p in sys.argv[1:]:
    d = json.load(open(p))
    print('##', p)
    print('keys:', sorted(d.keys()))
    for k in ('prompt_sha256','prompt_bytes','prompt_tokens','request_sha256','req_sha256',
              'text_sha256','reply_sha256','sha256','engine_sha256','arm','trial_note',
              'max_tokens','ctx','temperature','top_p','seed','n_predict','stop'):
        if k in d:
            v = d[k]
            if isinstance(v, str) and len(v) > 120:
                v = v[:120] + '...'
            print('  %-16s %s' % (k, v))
    reqs = d.get('requests')
    if isinstance(reqs, list):
        print('  requests:', len(reqs))
        for r in reqs[:3]:
            print('   ', {k: (str(r.get(k))[:60] if r.get(k) is not None else None) for k in
                  ('sha256','prompt_sha256','prompt_tokens','elog_start','elog_end','gen_tokens','max_tokens','temperature','seed')})
