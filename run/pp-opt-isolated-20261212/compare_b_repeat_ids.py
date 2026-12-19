import json

orig = json.load(open("runs/part3b_b/records/A1/leg.json"))
rep = json.load(open("runs/part3b_b_repeat/records/A1/leg.json"))

for name, d in (("orig B", orig), ("repeat B", rep)):
    m = {k: d[k] for k in ("prompt_tokens", "seconds", "completion_tokens", "http_status", "payload_sha256", "answer_sha256", "token_ids_sha256", "token_ids_count")}
    print(name, json.dumps(m))

# raw token ID comparison: count, sha, first diff index + ids
a = orig.get("token_ids") or []
b = rep.get("token_ids") or []
print()
print("token count: orig", len(a), "repeat", len(b))
print("sha orig :", orig["token_ids_sha256"])
print("sha rep  :", rep["token_ids_sha256"])
same = a == b
print("identical lists:", same)
if not same:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            print("first diff index:", i)
            print("orig id  :", a[i])
            print("repeat id:", b[i])
            lo = max(0, i - 2)
            print("orig context  :", a[lo:i+3])
            print("repeat context:", b[lo:i+3])
            break
    else:
        print("first diff index: None over common prefix; lengths differ")
        print("common prefix length:", n)
        if len(a) > n: print("orig extra ids:", a[n:n+5])
        if len(b) > n: print("repeat extra ids:", b[n:n+5])
