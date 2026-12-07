import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "scaling.jsonl"
out = sys.argv[2] if len(sys.argv) > 2 else "scaling.png"

df = pd.read_json(path, lines=True)
df = df[(df["mode"] == "weak") & (df["size"] == "gpt2")]

g = df.groupby("gpus").agg(
    tok=("tok_per_s", "mean"),
    tok_std=("tok_per_s", "std"),
    step=("step_s", "mean"),
    mem=("peak_mem_GB_max_rank", "mean"),
).fillna(0).sort_index()

gpus = list(g.index)
base_n = gpus[0]
g["ideal"] = g.loc[base_n, "tok"] * g.index / base_n
g["eff"] = 100 * g["tok"] / g["ideal"]
print(g.round(3))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
a0, a1, a2 = axes

a0.errorbar(gpus, g["tok"], yerr=g["tok_std"], marker="o", capsize=3, label="measured")
a0.plot(gpus, g["ideal"], "--", color="gray", label="ideal")
a0.set_title("Throughput (tokens/s)")
a0.set_xlabel("GPUs")
a0.set_xticks(gpus)
a0.legend()

a1.bar([str(n) for n in gpus], g["eff"])
a1.axhline(100, ls="--", color="gray")
a1.set_title("Scaling efficiency (%)")
a1.set_xlabel("GPUs")
a1.set_ylim(0, 110)

a2.plot(gpus, g["step"] * 1000, marker="o")
a2.set_title("Step time (ms)")
a2.set_xlabel("GPUs")
a2.set_xticks(gpus)
a2.set_ylim(0, None)

fig.tight_layout()
fig.savefig(out, dpi=150)
print("saved", out)
