"""Figure 1: (a) mean validation loss over 3 learning rates against the number of stored facts, per method;
(b) loss gain over the 8-expert model at 6,000 facts against the extra parameters each method adds."""
import json, glob, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, "analysis")
exec(open("analysis/table.py").read().split("cells = ")[0])  # reuse method()
cells = collections.defaultdict(dict)
for f in glob.glob("runs/*.jsonl"):
    for l in open(f):
        r = json.loads(l); m = method(r)
        if m and r["args"]["lr"] in (0.1, 0.11, 0.12): cells[(m, r["args"]["facts"])][r["args"]["lr"]] = r["val"]
mean = {k: sum(v.values()) / len(v) for k, v in cells.items() if len(v) == 3}
M = [("moe_E8", "MoE, 8 experts (no memory)", "#888888", 0), ("moe_E16", "MoE, 16 experts", "#4c72b0", 49152),
     ("pkm_mlr0.02", "PKM, 4,096 vector slots", "#dd8452", 134144), ("pkm_mlr0.1", "PKM, memory lr x5", "#c44e52", 134144),
     ("vec_km_mlr0.1", "k-means keys, vector values", "#8172b3", 132096), ("km_tok", "k-means token memory (ours)", "#2ca02c", 5120)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
Ns = [4000, 6000, 8000]
for k, lab, c, _ in M:
    ys = [mean[(k, n)] for n in Ns]
    ax[0].plot(Ns, ys, "o-", color=c, label=lab, lw=2.6 if "ours" in lab else 1.4)
ax[0].set_xlabel("stored facts N"); ax[0].set_ylabel("validation loss (mean of 3 lrs)"); ax[0].set_xticks(Ns)
ax[0].set_title("(a) loss against fact count"); ax[0].legend(fontsize=7, frameon=False)
b = mean[("moe_E8", 6000)]
for k, lab, c, p in M[1:]:
    ax[1].scatter(p / 1000, b - mean[(k, 6000)], color=c, s=60); ax[1].annotate(lab.split(" (")[0], (p / 1000, b - mean[(k, 6000)]), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax[1].axhline(0, color="#888", lw=0.8); ax[1].set_xscale("log"); ax[1].set_xlim(3, 400)
ax[1].set_xlabel("extra parameters (thousands, log)"); ax[1].set_ylabel("loss gain over 8 experts, N = 6,000")
ax[1].set_title("(b) gain per added parameter")
plt.tight_layout(); plt.savefig("figs/fig1_main.png", dpi=150)
print({k: round(v, 3) for k, v in sorted(mean.items())})
