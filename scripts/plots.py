#!/usr/bin/env python3
"""plots.py -- figures and a summary table from results/*/timings.csv and lsweep.csv.

Run from the repo root:   python3 scripts/plots.py
Needs matplotlib:         pip install matplotlib
Output: results/figures/*.png and results/summary.csv (the medians behind every figure).
"""
import csv
import glob
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # run from the repo root

PHASES = ["P", "attraction", "tree", "mass", "walk"]
NAMES = {"P": "P", "attraction": "attraction", "tree": "tree (sort)", "mass": "centers\nof mass",
         "walk": "walk (Barnes-Hut)", "total": "total"}
COLORS = {"P": "tab:blue", "attraction": "tab:orange", "tree": "tab:gray", "mass": "tab:brown", "walk": "tab:green",
          "total": "black", "omp": "tab:blue", "cilk": "tab:red", "pthreads": "tab:purple"}
GRAPHS = {"k49_norm_10NN": "k49_norm_10NN", "com-Amazon": "com-Amazon", "coPapersDBLP": "coPapersDBLP"}
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)


def load(name):
    rows = []
    for f in sorted(glob.glob(f"results/*/{name}")):
        rows += list(csv.DictReader(open(f)))
    return rows


# median of each phase over the repetitions, for every (machine, version, graph, threads, L)
def medians(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["machine"], r["version"], r["graph"], int(r["threads"]), int(r["L"]))].append(r)
    med = {}
    for key, rs in groups.items():
        m = {p: statistics.median(float(r[p]) for r in rs) for p in PHASES}
        m["total"] = sum(m[p] for p in PHASES)
        m["reps"] = len(rs)
        med[key] = m
    return med


timings = medians(load("timings.csv"))
lsweep = medians(load("lsweep.csv"))

# ---------- summary.csv ----------
with open("results/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "version", "graph", "threads", "L", "reps"] + PHASES + ["total"])
    for key in sorted(timings):
        m = timings[key]
        w.writerow(list(key) + [m["reps"]] + [f"{m[p]:.5f}" for p in PHASES + ["total"]])


def seq(machine, graph, phase):
    return timings[(machine, "seq", graph, 1, 8)][phase]


def threads_of(machine, version, graph):
    return sorted(t for (m, v, g, t, L) in timings if m == machine and v == version and g == graph)


# ---------- 1. speedup per phase on the Mac (OpenMP) ----------
graphs = [g for g in GRAPHS if ("mac-m2", "seq", g, 1, 8) in timings]
fig, axes = plt.subplots(1, len(graphs), figsize=(4.6 * len(graphs), 4), sharey=True)
for ax, g in zip(axes, graphs):
    ts = threads_of("mac-m2", "omp", g)
    ax.plot(ts, ts, "k:", lw=1, label="ideal")
    for p in ["P", "attraction", "walk", "total"]:
        sp = [seq("mac-m2", g, p) / timings[("mac-m2", "omp", g, t, 8)][p] for t in ts]
        ax.plot(ts, sp, "o-", ms=3, color=COLORS[p], lw=2.2 if p == "total" else 1.5, label=NAMES[p])
    ax.axvspan(4.5, 8.5, color="0.92", zorder=0)
    ax.text(6.5, 0.4, "efficiency cores", ha="center", fontsize=8, color="0.4")
    ax.set_title(g)
    ax.set_xlabel("threads")
    ax.set_xticks(ts)
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, 8.5)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("speedup over the sequential version")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("MacBook Air M2 (4 performance + 4 efficiency cores), OpenMP")
fig.tight_layout()
fig.savefig(f"{OUT}/1-mac-speedup-per-phase.png", dpi=160)

# ---------- 2. the three models on DBLP (Mac) ----------
g = "coPapersDBLP"
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ts = threads_of("mac-m2", "omp", g)
for v in ["omp", "cilk", "pthreads"]:
    axes[0].plot(ts, [timings[("mac-m2", v, g, t, 8)]["total"] for t in ts], "o-", ms=3, color=COLORS[v], label=v)
axes[0].axhline(seq("mac-m2", g, "total"), color="k", ls="--", lw=1, label="sequential")
axes[0].set_ylabel("total time of the five phases (s)")
axes[0].set_title("total time")
x = range(len(PHASES))
width = 0.27
for k, v in enumerate(["omp", "cilk", "pthreads"]):
    axes[1].bar([i + (k - 1) * width for i in x], [timings[("mac-m2", v, g, 8, 8)][p] for p in PHASES],
                width, color=COLORS[v], label=v)
axes[1].set_xticks(list(x))
axes[1].set_xticklabels([NAMES[p] for p in PHASES], fontsize=8)
axes[1].set_ylabel("time (s)")
axes[1].set_title("each phase, 8 threads")
axes[0].set_xlabel("threads")
axes[0].set_xticks(ts)
for ax in axes:
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
fig.suptitle("coPapersDBLP on the MacBook Air M2: OpenMP, OpenCilk, Pthreads")
fig.tight_layout()
fig.savefig(f"{OUT}/2-dblp-three-models.png", dpi=160)

# ---------- 3. 2 threads: hyperthreading (Codespace) vs two real cores (Mac) ----------
g = "com-Amazon"
machines = [("codespace-2", "Codespace: 1 core, 2 hyperthreads"), ("mac-m2", "MacBook Air M2: 2 cores")]
fig, ax = plt.subplots(figsize=(6.5, 4))
show = ["P", "attraction", "walk", "total"]
for k, (m, label) in enumerate(machines):
    sp = [seq(m, g, p) / timings[(m, "omp", g, 2, 8)][p] for p in show]
    bars = ax.bar([i + (k - 0.5) * 0.38 for i in range(len(show))], sp, 0.38, label=label,
                  color=["tab:gray", "tab:blue"][k])
    for b, s in zip(bars, sp):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.03, f"{s:.2f}x", ha="center", fontsize=8)
ax.axhline(2, color="k", ls=":", lw=1, label="ideal (2x)")
ax.set_xticks(range(len(show)))
ax.set_xticklabels([NAMES[p] for p in show])
ax.set_ylabel("speedup with 2 threads")
ax.set_ylim(0, 2.75)
ax.set_title("com-Amazon, OpenMP, 2 threads")
ax.legend(fontsize=8, loc="upper center", ncol=3)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(f"{OUT}/3-hyperthreading-vs-cores.png", dpi=160)

# ---------- 4. tree depth L ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, g in zip(axes, ["k49_norm_10NN", "com-Amazon"]):
    for m, label, c in [("codespace-2", "Codespace", "tab:gray"), ("mac-m2", "MacBook Air M2", "tab:blue")]:
        Ls = sorted(L for (mm, v, gg, t, L) in lsweep if mm == m and gg == g)
        if not Ls:
            continue
        ys = [sum(lsweep[(m, "seq", g, 1, L)][p] for p in ["tree", "mass", "walk"]) for L in Ls]
        ax.plot(Ls, ys, "o-", color=c, label=label)
        best = Ls[ys.index(min(ys))]
        ax.plot([best], [min(ys)], "*", ms=14, color=c)
    ax.set_yscale("log")
    ax.set_xlabel("tree depth L  (4^L leaves)")
    ax.set_title(g)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
axes[0].set_ylabel("tree + mass + walk, sequential (s, log scale)")
fig.suptitle("Choosing the tree depth (star = fastest)")
fig.tight_layout()
fig.savefig(f"{OUT}/4-tree-depth.png", dpi=160)

print("wrote", sorted(glob.glob(f"{OUT}/*.png")), "and results/summary.csv")
