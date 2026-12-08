"""Builds the main table from runs/*.jsonl: mean and best validation loss over Muon lr 0.10/0.11/0.12 per method and fact count."""
import json, glob, collections, sys
def method(r):
    a = r["args"]
    if a["facts"] == 0: return None
    if any(x in r["name"] for x in ("lazy", "conf", "gate", "reset", "pos", "mix", "cen", "a0", "a03", "mlr05", "pk32", "pk96", "kmrand_", "11b")): return None
    if a["mem"] == "none": return f"moe_E{a['E']}"
    if a["mem"] == "tok": return "km_tok" if a["mwrite"] else "km_randtok"
    if a["mem"] == "vec" and a["pk"] == 64: return ("vec_km" if a["kmeans"] > 0 else "pkm") + f"_mlr{a['mlr']}"
    return None
cells = collections.defaultdict(dict)
for f in glob.glob("runs/*.jsonl"):
    for l in open(f):
        r = json.loads(l); m = method(r)
        if m and r["args"]["lr"] in (0.1, 0.11, 0.12):
            cells[(m, r["args"]["facts"])][r["args"]["lr"]] = r["val"]
for k in sorted(cells):
    v = cells[k]; print(k, {lr: round(x, 3) for lr, x in sorted(v.items())}, "mean %.3f" % (sum(v.values()) / len(v)) if len(v) == 3 else "")
