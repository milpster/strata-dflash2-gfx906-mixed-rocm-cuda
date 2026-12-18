"""Frozen request identity, separate from the archived result grader."""
import hashlib
import json
from pathlib import Path
import sys

MESSAGES_SHA = '1f07079669e01da3b66e160d5bcceeadfda78073639e17a64033728109a47581'
SPEED_BODY_SHA = 'ec98ceef55f7d9f0fc048e2a713dd81df27174acdc362a2b893498e0029806eb'
RENDERED_TOKENS = 154_734
PACK = Path('/mnt/srcds/ai/iq3xxs-ud/tokenizer')


def canonical(value):
    return json.dumps(value, sort_keys=True).encode('utf-8')


def require_messages_pin(payload):
    if not isinstance(payload.get('messages'), list) or hashlib.sha256(canonical(payload['messages'])).hexdigest() != MESSAGES_SHA:
        raise RuntimeError('REFUSE_PROMPT_MESSAGES_DIGEST: outgoing messages do not match the historical pin')


def dispatch(body, *, speed, count, send):
    wire = canonical(body)
    payload = json.loads(wire)
    require_messages_pin(payload)
    actual = hashlib.sha256(wire).hexdigest()
    if speed and actual != SPEED_BODY_SHA:
        raise RuntimeError('REFUSE_SPEED_BODY_DIGEST: outgoing speed-body bytes do not match the historical pin')
    if count(payload) != RENDERED_TOKENS:
        raise RuntimeError('REFUSE_RENDERED_TOKEN_COUNT: expected 154734 tokens from the pack tokenizer')
    require_messages_pin(json.loads(wire))
    return send(wire)


def load_pack_counter(server_root):
    """Use the pinned service's CPU-only frontend and pack tokenizer, not server.main."""
    sys.path[:0] = [str(server_root), str(server_root / 'tools')]
    from serve.frontend import ChatTemplate, mark_think_literals, openai_to_messages, unmark_think_literals
    from strata_tokenizer import Tokenizer

    vocab = json.loads((PACK / 'vocab.json').read_text(encoding='utf-8'))
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    merges = (PACK / 'merges.txt').read_text(encoding='utf-8').split('\n')
    types = json.loads((PACK / 'token_type.json').read_text(encoding='utf-8'))
    meta = json.loads((PACK / 'tokenizer.json').read_text(encoding='utf-8'))
    tokenizer = Tokenizer(tokens, merges, types, meta.get('pre') or 'qwen35', meta.get('special_ids') or None)
    template = ChatTemplate(PACK / 'chat_template.jinja')

    def count(payload):
        messages, tools, options = openai_to_messages(payload)
        marked, marked_tools, changed = mark_think_literals(messages, tools)
        prompt = template.render(marked, tools=marked_tools, **options)
        if changed:
            prompt, plain = unmark_think_literals(prompt)
            return len(tokenizer.encode(prompt, parse_special=True, plain=plain))
        return len(tokenizer.encode(prompt, parse_special=True))

    return count
