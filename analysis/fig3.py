"""Figure 3: (a) fraction of facts whose value token is the model's top prediction, mean over Muon lr 0.10/0.11/0.12, per method and fact count;
(b) validation loss at each of the 3 Muon learning rates at N = 6,000 (the spread each method's mean hides)."""
import json, glob, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("analysis/table.py").read().split("cells = ")[0])  # reuse method()
val, acc = collections.defaultdict(dict), collections.defaultdict(dict)
for f in glob.glob("runs/*.jsonl"):
    for l in open(f):
        r = json.loads(l); m = method(r)
        if m and r["args"]["lr"] in (0.1, 0.11, 0.12):
            k = (m, r["args"]["facts"]); val[k][r["args"]["lr"]] = r["val"]; acc[k][r["args"]["lr"]] = r["acc"]
M = [("moe_E8", "MoE, 8 experts (no memory)", "#888888"), ("moe_E16", "MoE, 16 experts", "#4c72b0"),
     ("pkm_mlr0.02", "PKM, 4,096 vector slots", "#dd8452"), ("pkm_mlr0.1", "PKM, memory lr x5", "#c44e52"),
     ("vec_km_mlr0.1", "k-means keys, vector values", "#8172b3"), ("km_tok", "k-means token memory (ours)", "#2ca02c")]
Ns = [4000, 6000, 8000]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for k, lab, c in M:
    ys = [sum(acc[(k, n)].values()) / 3 for n in Ns]
    ax[0].plot(Ns, ys, "o-", color=c, label=lab, lw=2.6 if "ours" in lab else 1.4)
    d = val[(k, 6000)]; lrs = sorted(d)
    ax[1].plot(lrs, [d[x] for x in lrs], "o-", color=c, lw=2.6 if "ours" in lab else 1.4)
    print(lab, "acc", [round(y, 3) for y in ys], "val@6000", {x: round(d[x], 3) for x in lrs}, "spread %.3f" % (max(d.values()) - min(d.values())))
ax[0].set_xticks(Ns); ax[0].set_xlabel("stored facts N"); ax[0].set_ylabel("facts recalled (top-1, mean of 3 lrs)")
ax[0].set_title("(a) recall accuracy"); ax[0].legend(fontsize=7, frameon=False)
ax[1].set_xticks([0.1, 0.11, 0.12]); ax[1].set_xlabel("Muon learning rate"); ax[1].set_ylabel("validation loss, N = 6,000")
ax[1].set_title("(b) the learning-rate spread under each mean")
plt.tight_layout(); plt.savefig("figs/fig3_recall_lr.png", dpi=150)
