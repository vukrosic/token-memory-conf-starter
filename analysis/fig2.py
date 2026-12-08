"""Figure 2: (a) parts of the memory at N = 6,000 facts: mean validation loss over Muon lr 0.10/0.11/0.12 (bar) and each lr (dots);
(b) loss gain over the model without memory, voted tokens against random fixed tokens on the same k-means addresses.
Gradient-key rows come from the earlier version of the script (runs/predecessor/grad_keys.jsonl)."""
import json, glob, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = [json.loads(l) for f in glob.glob("runs/*.jsonl") + glob.glob("runs/predecessor/*.jsonl") for l in open(f)]
LR = {0.1: "lr 0.10", 0.11: "lr 0.11", 0.12: "lr 0.12"}
def pick(prefix, facts, names=None):
    out = {}
    for r in rows:
        a = r["args"]
        if a["facts"] != facts or a["lr"] not in LR: continue
        n = r["name"]
        ok = (n in names) if names else (n.split("_lr")[0] == prefix and "_lr" in n and not n.endswith("b"))
        if ok: out[a["lr"]] = r["val"]
    return out
base = {N: {**pick(f"f{N}_base", N), **{r["args"]["lr"]: r["val"] for r in rows if r["name"] == f"f{N}_base_lr0.11" or (r["name"] == f"f{N}_base" and r["args"]["lr"] == 0.11)}} for N in (4000, 6000, 8000)}
grad = {N: pick(None, N, {f"f{N}_tok_lr0.10", f"f{N}_tokt10k8", f"f{N}_tok_lr0.12"}) for N in (4000, 6000)}
A = [("no memory", base[6000], "#888888"),
     ("alpha starts at 0", pick("f6000_km_a0", 6000), "#c44e52"),
     ("gradient-trained keys", grad[6000], "#dd8452"),
     ("random fixed tokens", pick("f6000_kmrand2", 6000), "#8172b3"),
     ("1,024 slots", pick("f6000_km_pk32", 6000), "#4c72b0"),
     ("9,216 slots", pick("f6000_km_pk96", 6000), "#4c72b0"),
     ("ours: votes, k-means,\n4,096 slots", pick("f6000_km", 6000), "#2ca02c")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
for i, (lab, d, c) in enumerate(A):
    assert len(d) == 3, (lab, d)
    m = sum(d.values()) / 3
    ax[0].barh(i, m, color=c, alpha=0.75); ax[0].scatter(list(d.values()), [i] * 3, color="k", s=10, zorder=3)
    ax[0].text(3.01, i, f"{m:.3f}", va="center", fontsize=7, color="white", fontweight="bold")
    print(lab.replace("\n", " "), {k: round(v, 3) for k, v in sorted(d.items())}, round(m, 3))
ax[0].set_yticks(range(len(A))); ax[0].set_yticklabels([a[0] for a in A], fontsize=7.5); ax[0].invert_yaxis()
ax[0].set_xlim(3.0, 4.1); ax[0].set_xlabel("validation loss at N = 6,000 (bar: mean, dots: 3 lrs)")
ax[0].set_title("(a) what each part is worth")
Ns = [4000, 6000, 8000]
b0 = [sum(base[N].values()) / 3 for N in Ns]
ax[1].axhline(0, color="#888888", lw=0.8)
for lab, ser, c in [("random fixed tokens", {N: pick(f"f{N}_kmrand2", N) for N in Ns}, "#8172b3"),
                    ("voted tokens (ours)", {N: pick(f"f{N}_km", N) for N in Ns}, "#2ca02c")]:
    ys = [b - sum(ser[N].values()) / 3 for N, b in zip(Ns, b0)]
    ax[1].plot(Ns, ys, "o-", color=c, label=lab, lw=2.4 if "ours" in lab else 1.4)
    print(lab, [round(y, 3) for y in ys])
ax[1].set_xticks(Ns); ax[1].set_xlabel("stored facts N"); ax[1].set_ylabel("loss gain over no memory (mean of 3 lrs)")
ax[1].set_title("(b) votes against random tokens"); ax[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig("figs/fig2_parts.png", dpi=150)
