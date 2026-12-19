import urllib.request
for u in ["https://pypi.org/simple/evalplus/", "https://huggingface.co/api/models/evalplus/humanevalplus", "https://github.com"]:
    try:
        with urllib.request.urlopen(u, timeout=15) as r:
            print(u, r.status, len(r.read()))
    except Exception as e:
        print(u, "ERR", repr(e))
