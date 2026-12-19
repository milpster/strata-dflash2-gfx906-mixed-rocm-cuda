import importlib.util, json, sys
# Reuse the existing comparator's walker instead of writing a new comparator.
spec = importlib.util.spec_from_file_location("ccd", "/mnt/srcds/Strata/tools/config_clone_diff.py")
ccd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccd)
prod = json.load(open("/mnt/srcds/Strata/prod-config-20261209-convfix-k1.json"))
for arm in ("A", "B"):
    clone = json.load(open(f"/mnt/srcds/Strata/run/pp-elide-window/config-{arm}.json"))
    print(f"--- prod vs config-{arm}.json (leaf-level, via config_clone_diff.walk) ---")
    pd = dict(ccd.walk(prod)); cd = dict(ccd.walk(clone))
    for k in sorted(set(pd) | set(cd)):
        if pd.get(k) != cd.get(k):
            print(f"  {k}\n    prod : {pd.get(k)}\n    clone: {cd.get(k)}")
    # structural check: same shape apart from the intended keys
    print("  top-level keys equal:", list(prod) == list(clone))
    print("  args list equal apart from cache dir:", [x for i, x in enumerate(prod["args"]) if x != clone["args"][i]].__len__(), "positions differ, len", len(prod["args"]) == len(clone["args"]))
