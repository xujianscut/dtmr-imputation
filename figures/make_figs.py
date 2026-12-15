"""Figures from rounds.jsonl (per-EM-round scores of the official DiffPuter runs)."""
import json, sys, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "rounds.jsonl"))]
assert rows, "rounds.jsonl is empty"
C = {"mean": "#c0504d", "draw": "#2f6db3"}
LAB = {"mean": "mean-fed (official, N=20)", "draw": "draw-fed (DTMR, N=1)"}


def curve(data, ratio, estep, key):
    g = defaultdict(list)
    for r in rows:
        if r["data"] == data and r["ratio"] == ratio and r["estep"] == estep and r[key] is not None:
            g[r["iter"]].append(r[key])
    it = sorted(g)
    assert it, (data, ratio, estep, key)
    return np.array(it), np.array([np.mean(g[i]) for i in it])


# Figure 1: Adult, 60%
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for e in ("mean", "draw"):
    x, y = curve("adult", 60, e, "cat_acc"); ax[0].plot(x, y, "o-", color=C[e], label=LAB[e], ms=3.5)
    x, y = curve("adult", 60, e, "share_rare"); ax[1].plot(x, y, "o-", color=C[e], ms=3.5)
ax[0].set_ylabel("categorical accuracy"); ax[1].set_ylabel("rare-category share ratio")
ax[1].axhline(1, color="0.6", lw=0.8, ls=":")
for a in ax: a.set_xlabel("EM round"); a.set_xticks(range(0, 6))
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(HERE, "fig_puzzle.pdf"))

# Figure 2: three datasets, rare and mid shares, 60%
datas = ["adult", "default", "shoppers"]; names = {"adult": "Adult", "default": "Default", "shoppers": "Shoppers"}
fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.8), sharex=True)
for j, d in enumerate(datas):
    for i, (key, nm) in enumerate((("share_rare", "rare share ratio"), ("share_mid", "mid share ratio"))):
        for e in ("mean", "draw"):
            try:
                x, y = curve(d, 60, e, key)
            except AssertionError:
                continue
            ax[i, j].plot(x, y, "o-", color=C[e], ms=3, label=LAB[e])
        ax[i, j].axhline(1, color="0.6", lw=0.8, ls=":"); ax[i, j].set_ylim(-0.03, 1.1)
        if j == 0: ax[i, j].set_ylabel(nm)
        if i == 0: ax[i, j].set_title(names[d])
        if i == 1: ax[i, j].set_xlabel("EM round")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(HERE, "fig_rounds.pdf"))
print("ok")

# ---------------------------------------------------------------- Fig: controlled finite-N recursion
S = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "synthN.jsonl"))]
assert len(S) == 72, len(S)
NS = (1, 2, 5, 20); cols = {1: "#2f6db3", 2: "#6a9f3a", 5: "#d08c2b", 20: "#c0504d"}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
for N in NS:
    rs = sorted({r["round"] for r in S if r["N"] == N})
    get = lambda k: [np.mean([r[k] for r in S if r["N"] == N and r["round"] == t]) for t in rs]
    sd = lambda k: [np.std([r[k] for r in S if r["N"] == N and r["round"] == t]) for t in rs]
    ax[0].errorbar(rs, get("var_ratio"), yerr=sd("var_ratio"), color=cols[N], marker="o", ms=3, lw=1.3, capsize=2, label=f"N={N}")
    ax[0].plot(rs, get("var_ratio_theory"), color=cols[N], ls="--", lw=1)
    ax[1].errorbar(rs, get("rare_decoded_ratio"), yerr=sd("rare_decoded_ratio"), color=cols[N], marker="o", ms=3, lw=1.3, capsize=2)
    ax[1].plot(rs, get("rare_vertex_theory"), color=cols[N], ls="--", lw=1)
ax[0].set_ylabel("conditional variance ratio"); ax[1].set_ylabel("least-frequent share ratio")
for a in ax:
    a.set_xlabel("round"); a.set_ylim(0, 1.15); a.axhline(1, color="0.6", lw=0.6, ls=":")
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(HERE, "fig_synth.pdf"))
print("synth ok")

# ---------------------------------------------------------------- Fig: reports from K draws (held-out, 60%)
DS_ = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "draws_scores.jsonl"))]
assert len(DS_) == 60, len(DS_)
import make_tables as _T
DS_ = _T.main_masks(DS_)
assert len(DS_) == 36, len(DS_)
Ks = [1, 5, 10, 20]; keyK = {1: "draw", 5: "mean5", 10: "mean10", 20: "mean20"}
fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True)
for j, (d, dn) in enumerate([("adult", "Adult"), ("default", "Default"), ("shoppers", "Shoppers")]):
    for tr, lab, col in (("mean", "mean-fed (official, N=20)", "#c0504d"), ("draw", "draw-fed (DTMR, N=1)", "#2f6db3")):
        v = [r for r in DS_ if r["data"] == d and r["ratio"] == 60 and r["train"] == tr]; assert len(v) == 4
        for i, met in enumerate(("share_rare", "mae")):
            ax[i, j].plot(Ks, [np.mean([r[keyK[k]][met] for r in v]) for k in Ks], marker="o", ms=3.5, lw=1.5, color=col, label=lab)
    ax[0, j].set_title(dn, fontsize=10); ax[1, j].set_xlabel("report: mean of K draws")
    ax[1, j].set_xscale("log"); ax[1, j].set_xticks(Ks); ax[1, j].set_xticklabels([str(k) for k in Ks])
    ax[0, j].set_ylim(0, 0.7)
    for a in ax[:, j]: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
ax[0, 0].set_ylabel("rare share ratio"); ax[1, 0].set_ylabel("MAE (standardised)")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(HERE, "fig_K.pdf"))
print("K ok")
