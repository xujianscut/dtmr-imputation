"""Build LaTeX table rows from: draws_scores.jsonl (held-out reports from 20 saved draws per final model),
rounds.jsonl (EM iterates), spread.jsonl (median numeric variance ratio of final fills, own masks),
frac_fill.jsonl (fractional code coordinates in the table read by the fifth fit)."""
import json, os, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def load(n):
    p = os.path.join(HERE, "..", "results", n); assert os.path.exists(p), p
    R = [json.loads(l) for l in open(p)]; assert R, n; return R
DS = [("adult", "Adult"), ("default", "Default"), ("shoppers", "Shoppers")]
FILL = [("mean", "Mean-fed (official)"), ("draw", "Draw-fed (\\method{})")]
MASKS = {("adult", 30): (0, 1), ("default", 30): (0, 2), ("shoppers", 30): (0, 1),
         ("adult", 60): (0, 1, 2, 3), ("default", 60): (0, 1, 2, 5), ("shoppers", 60): (0, 1, 2, 3)}
def main_masks(R):
    """Masks of the main held-out comparisons: two at 30% (Default: 0 and 2), four at 60% (Default: 0,1,2,5; masks 3,4 had a
    constant code bit). N in {2,5,10} enter only the finite-N (masks 0,1) and paired tables."""
    keep = lambda r: r["split"] in MASKS[(r["data"], r["ratio"])] and r.get("N", 0) in (1, 20)
    return [r for r in R if keep(r)]
def group(R, tkey):
    g = collections.defaultdict(list)
    for r in R: g[(r["data"], r["ratio"], r[tkey])].append(r)
    return g
def rows(cells, first_label=True):
    L = []
    for d, dn in DS:
        for rate in (30, 60):
            for e, en in FILL:
                vals = cells(d, rate, e)
                first = f"\\multirow{{4}}{{*}}{{{dn}}}" if (rate == 30 and e == "mean") else ""
                rcol = f"\\multirow{{2}}{{*}}{{{rate}\\%}}" if e == "mean" else ""
                L.append(f"{first} & {rcol} & {en} & " + " & ".join(vals) + " \\\\")
            if rate == 30: L.append("\\cmidrule{2-%d}" % (3 + len(vals)))
        if d != "shoppers": L.append("\\midrule")
    return "\n".join(L)

def heldout_table():
    g = group(main_masks(load("draws_scores.jsonl")), "train")
    def cells(d, rate, e):
        v = g[(d, rate, e)]; assert len(v) == len(MASKS[(d, rate)]), (d, rate, e)
        m = lambda rp, k: np.mean([x[rp][k] for x in v]); top = lambda k: np.mean([x[k] for x in v])
        return [f"{m('draw','share_rare'):.2f}", f"{m('draw','cat_tv'):.3f}", f"{m('draw','vr_med'):.2f}",
                f"{m('mean20','mae'):.3f}", f"{m('mean20','cat_acc'):.3f}", f"{m('mean20','share_rare'):.2f}",
                f"{top('crps'):.3f}", f"{top('brier'):.3f}"]
    return rows(cells)

def fedback_table():
    rounds, spread, frac = load("rounds.jsonl"), load("spread.jsonl"), load("frac_fill.jsonl")
    g = collections.defaultdict(list)
    for r in rounds:
        if r["iter"] == 5: g[(r["data"], r["ratio"], r["estep"])].append(r)
    s, f = group(spread, "estep"), group(frac, "train")
    def cells(d, rate, e):
        v, w, z = g[(d, rate, e)], s[(d, rate, e)], f[(d, rate, e)]
        assert len(v) == 2 and len(w) == 2 and len(z) == 2, (d, rate, e)
        m = lambda k: np.mean([x[k] for x in v])
        return [f"{m('share_rare'):.2f}", f"{m('share_mid'):.2f}", f"{m('extinct'):.2f}", f"{m('cat_acc'):.2f}",
                f"{np.mean([x['vr_med'] for x in w]):.2f}", f"{100*np.mean([x['frac'] for x in z]):.0f}"]
    return rows(cells)

def consistency_table():
    g = group(main_masks(load("draws_scores.jsonl")), "train"); L = []
    for rate in (30, 60):
        for e, en in FILL:
            v = g[("adult", rate, e)]; assert len(v) == len(MASKS[("adult", rate)]); m = lambda rp, k: np.mean([x[rp][k] for x in v])
            vals = [m("draw", "edu_both"), m("mean20", "edu_both"), m("cellmix", "edu_both"),
                    m("draw", "edu_cat_only"), m("mean20", "edu_cat_only"), m("draw", "edu_num_only"), m("mean20", "edu_num_only")]
            rcol = f"\\multirow{{2}}{{*}}{{{rate}\\%}}" if e == "mean" else ""
            L.append(f"{rcol} & {en} & " + " & ".join(f"{x:.2f}" for x in vals) + " \\\\")
        if rate == 30: L.append("\\midrule")
    return "\n".join(L)


def augmask_table():
    """Real tables: leakage-free reruns (aug_fix/aug2_fix: transform fitted on observed cells only); synthetic: aug/aug2."""
    import statistics as st
    A, A2 = load("aug_fix.jsonl") + [r for r in load("aug.jsonl") if r["data"] == "synth"], load("aug2_fix.jsonl") + [r for r in load("aug2.jsonl") if r["data"] == "synth"]
    rows = [("Complete data (no missingness)", A, "full"), ("Oracle draw (true values)", A, "true_mask"),
            ("Flow-matching conditional draw", A2, "cfm_mask"), ("Auxiliary Gaussian draw (AugMask)", A, "lgbm_mask"),
            ("Generator's own draw (self-training)", A2, "self_mask"), ("Column mean", A, "mean_mask")]
    L = []
    for name, R, k in rows:
        cells = []
        for d in ("bike", "california", "synth"):
            v = [r[k + "_tstr"] for r in R if r["data"] == d and r["p"] == 0.6]; assert len(v) == 3, (name, d, len(v))
            cells.append(f"{st.mean(v):.3f} $\\pm$ {st.stdev(v):.3f}")
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    return "\n".join(L)

def finiteN_table():
    """DiffPuter with N in {1,2,5,10,20} at 60%: fractional codes in the table read by the fifth fit (iter 4), variance ratio of
    the final fill (iter 5), as in fedback_table; held-out reports from draws_scores.jsonl."""
    F, D = load("fn_scores.jsonl"), load("draws_scores.jsonl")
    assert len(F) == 150 and len(D) == 60, (len(F), len(D))
    D = [r for r in D if r["split"] in (0, 1)]
    L = []
    for d, dn in DS:
        for N in (1, 2, 5, 10, 20):
            f = [r for r in F if r["data"] == d and r["N"] == N and r["iter"] == 5]
            f4 = [r for r in F if r["data"] == d and r["N"] == N and r["iter"] == 4]; assert len(f4) == 2
            h = [r for r in D if r["data"] == d and r["N"] == N and r["ratio"] == 60]
            assert len(f) == 2 and len(h) == 2, (d, N, len(f), len(h))
            mf = lambda k: np.mean([x[k] for x in f]); mh = lambda rp, k: np.mean([x[rp][k] for x in h]); top = lambda k: np.mean([x[k] for x in h])
            vals = [f"{100*np.mean([x['frac'] for x in f4]):.0f}", f"{mf('vr_med'):.2f}", f"{mh('draw','share_rare'):.2f}", f"{mh('draw','cat_tv'):.3f}",
                    f"{mh('draw','vr_med'):.2f}", f"{top('crps'):.3f}", f"{top('brier'):.3f}", f"{mh('mean20','mae'):.3f}", f"{mh('mean20','cat_acc'):.3f}"]
            first = f"\\multirow{{5}}{{*}}{{{dn}}}" if N == 1 else ""
            L.append(f"{first} & {N} & " + " & ".join(vals) + " \\\\")
        if d != "shoppers": L.append("\\midrule")
    return "\n".join(L)

def reports_table():
    """Point reports from the same 20 held-out draws (main masks): mean vs coordinatewise median (MAE), threshold-of-mean vs vote (accuracy),
    and category TV of one draw, the mean report and the vote."""
    g = group(main_masks(load("draws_scores.jsonl")), "train")
    def cells(d, rate, e):
        v = g[(d, rate, e)]; assert len(v) == len(MASKS[(d, rate)]), (d, rate, e)
        m = lambda rp, k: np.mean([x[rp][k] for x in v])
        return [f"{m('mean20','mae'):.3f}", f"{m('med_vote20','mae'):.3f}", f"{m('mean20','cat_acc'):.3f}", f"{m('med_vote20','cat_acc'):.3f}",
                f"{m('draw','cat_tv'):.3f}", f"{m('mean20','cat_tv'):.3f}", f"{m('med_vote20','cat_tv'):.3f}"]
    return rows(cells)

def paired_table():
    """Paired comparisons at 60% over all twelve masks (four per dataset): number of masks in which the first training fill is better."""
    D = [r for r in load("draws_scores.jsonl") if r["ratio"] == 60]
    idx = {((r["data"], r["split"]), r["N"]): r for r in D}
    met = [lambda r: r["crps"], lambda r: r["brier"], lambda r: r["draw"]["cat_tv"], lambda r: abs(1 - r["draw"]["vr_med"]),
           lambda r: r["mean20"]["mae"], lambda r: r["med_vote20"]["mae"], lambda r: -r["mean20"]["cat_acc"], lambda r: -r["med_vote20"]["cat_acc"]]
    L = []
    for a, b, name in ((1, 20, "$N=1$ (\\method{}) vs.\\ $N=20$"), (2, 20, "$N=2$ vs.\\ $N=20$"), (2, 1, "$N=2$ vs.\\ $N=1$")):
        ks = sorted({k for (k, N) in idx if N == a and (k, b) in idx}); assert len(ks) == 12, (a, b, len(ks))
        L.append(name + " & " + " & ".join(f"{sum(f(idx[(k, a)]) < f(idx[(k, b)]) for k in ks)}/12" for f in met) + " \\\\")
    return "\n".join(L)

if __name__ == "__main__":
    print(heldout_table()); print(); print(fedback_table()); print(); print(consistency_table()); print(); print(finiteN_table()); print(); print(reports_table()); print(); print(paired_table())
