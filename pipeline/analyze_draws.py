"""Offline scoring of saved test-row draws (draws/{data}_{ratio}_{split}_{trials}.npz, K=20 draws per final model).
Reports compared on the SAME draws: one draw (metrics averaged over the 20 draws), mean of K draws then threshold
(K=1,2,5,10,20), vote over 20 decoded draws, and a cell-mix control (each cell from an independently chosen draw:
keeps every marginal, breaks within-row coupling). Ensemble scores: CRPS (numeric, 20-draw ensemble) and Brier
(categorical, empirical probabilities of the 20 decoded draws). Also invalid-code rate, total variation of imputed vs
true category frequencies (invalid codes count as their own cell), and, on Adult, education/education-num agreement."""
import os, sys, json, glob
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
from dataset import load_dataset, mean_std
OUT = ODIR + "/draws_scores.jsonl"
files = sorted(glob.glob(ODIR + "/draws/*.npz")); assert files
out = open(OUT, "w")
for fn in files:
    d, ratio, split, trials = os.path.basename(fn)[:-4].split("_"); split = int(split)
    (train_X, test_X, tr_mask, te_mask, train_num, _, tr_cat, te_cat, tr_ext, te_ext, bin_num) = load_dataset(d, split, "MCAR", ratio)
    info = json.load(open(f"datasets/Info/{d}.json")); cols = pd.read_csv(f"datasets/{d}/train.csv", nrows=1).columns
    num_cols, cat_cols = info["num_col_idx"], info["cat_col_idx"]
    mean, std = mean_std(train_X, tr_ext); nn = train_num.shape[1]; cum = np.r_[0, np.cumsum(bin_num)]
    maps = []
    for c in cat_cols:
        b = json.load(open(f"datasets/{d}/{cols[c]}_map_bin.json")); ix = json.load(open(f"datasets/{d}/{cols[c]}_map_idx.json"))
        maps.append({b[k]: ix[k] for k in b})
    full_freq = [np.bincount(np.r_[tr_cat[:, ci], te_cat[:, ci]], minlength=len(maps[ci])) / (len(tr_cat) + len(te_cat)) for ci in range(len(cat_cols))]
    z = np.load(fn); D, Xt = z["D"].astype(np.float64), z["Xt"].astype(np.float64); K = D.shape[0]
    cm = te_mask.astype(bool); nm = cm[:, num_cols]
    def decode(Z):
        bits = Z[:, nn:] * std[nn:] + mean[nn:]; res = []
        for ci, c in enumerate(cat_cols):
            rows = cm[:, c]; B = (bits[rows, cum[ci]:cum[ci + 1]] > .5).astype(int)
            res.append(np.array([maps[ci].get("".join(map(str, r)), -1) for r in B]))
        return res
    def score(Znum, decs):
        rec = {}; dd = Znum[:, :nn][nm] - Xt[:, :nn][nm]
        rec["mae"] = float(np.abs(dd).mean()); rec["rmse"] = float(np.sqrt((dd ** 2).mean()))
        vr = [np.var(Znum[nm[:, j], j]) / np.var(Xt[nm[:, j], j]) for j in range(nn) if nm[:, j].sum() > 20 and np.var(Xt[nm[:, j], j]) > 0]
        rec["vr_mean"] = float(np.mean(vr)); rec["vr_med"] = float(np.median(vr))
        Rnc = []; R = {"rare": [], "mid": [], "common": []}; absd = {"rare": [], "mid": [], "common": []}; ext = nr = 0; acc = []; tv = []; inv = []
        for ci, c in enumerate(cat_cols):
            rows = cm[:, c]; Kc = len(maps[ci]); dec = decs[ci]; truth = te_cat[rows, ci]; nrow = rows.sum()
            acc.append(np.mean(dec == truth)); inv.append(np.mean(dec < 0))
            ts = np.bincount(truth, minlength=Kc) / nrow; im = np.bincount(dec[dec >= 0], minlength=Kc) / nrow
            tv.append(0.5 * (np.abs(ts - im).sum() + np.mean(dec < 0)))
            for kk in range(Kc):
                if ts[kk] * nrow < 5: continue
                f = full_freq[ci][kk]; bkt = "rare" if f < .01 else ("mid" if f < .05 else "common")
                R[bkt].append(im[kk] / ts[kk]); absd[bkt].append(abs(im[kk] - ts[kk]))
                if bkt == "rare" and not (d == "adult" and c == 13): Rnc.append(im[kk] / ts[kk])
                if bkt == "rare": nr += 1; ext += im[kk] == 0
        for b in R: rec[f"share_{b}"] = float(np.mean(R[b])) if R[b] else None; rec[f"absdiff_{b}"] = float(np.mean(absd[b])) if absd[b] else None
        rec["share_rare_nocountry"] = float(np.mean(Rnc)) if Rnc else None
        rec.update(extinct=ext / max(nr, 1), n_rare=nr, cat_acc=float(np.mean(acc)), cat_tv=float(np.mean(tv)), invalid=float(np.mean(inv)))
        if d == "adult":   # education (cat col 3) vs education-num (num col 4)
            ci, j = cat_cols.index(3), num_cols.index(4)
            ok = (tr_mask[:, 3] == 0) & (tr_mask[:, 4] == 0)
            enum_tr = np.round(train_X[ok, j]).astype(int); ecat_tr = tr_cat[ok, ci]
            emap = {k: np.bincount(enum_tr[ecat_tr == k]).argmax() for k in np.unique(ecat_tr)}
            cat_full = te_cat[:, ci].copy(); cat_full[cm[:, 3]] = decs[ci]
            num_full = np.round(Znum[:, j] * std[j] + mean[j]).astype(int)
            agree = np.array([emap.get(k, -99) == v for k, v in zip(cat_full, num_full)])
            for name, sel in (("both", cm[:, 3] & cm[:, 4]), ("cat_only", cm[:, 3] & ~cm[:, 4]), ("num_only", ~cm[:, 3] & cm[:, 4])):
                rec[f"edu_{name}"] = float(agree[sel].mean()); rec[f"edu_n_{name}"] = int(sel.sum())
        return rec
    DEC = [decode(D[k]) for k in range(K)]
    res = dict(data=d, ratio=int(ratio), split=split, N=int(trials), train={"20": "mean", "1": "draw"}.get(trials, "N" + trials), K=K)
    per = [score(D[k], DEC[k]) for k in range(K)]
    res["draw"] = {k: float(np.mean([p[k] for p in per if p[k] is not None])) for k in per[0] if per[0][k] is not None}
    res["draw_sd"] = {k: float(np.std([p[k] for p in per if p[k] is not None])) for k in ("mae", "rmse", "cat_acc", "share_rare", "share_mid")}
    for k in (2, 5, 10, 20):
        Zk = D[:k].mean(0); res[f"mean{k}"] = score(Zk, decode(Zk))
    votes = []
    for ci in range(len(cat_cols)):
        M = np.stack([dd[ci] for dd in DEC], 1); Kc = len(maps[ci])
        votes.append(np.array([np.bincount(r[r >= 0], minlength=Kc).argmax() if (r >= 0).any() else -1 for r in M]))
    res["vote20"] = score(D.mean(0), votes)
    res["med_vote20"] = score(np.median(D, 0), votes)       # loss-matched point report: coordinatewise median (MAE) + vote (accuracy)
    rng = np.random.default_rng(0)                         # cell-mix: independent draw index per (row, column)
    pick = rng.integers(0, K, size=(len(Xt), len(num_cols) + len(cat_cols)))
    Zmix = D[pick[:, :nn], np.arange(len(Xt))[:, None], np.arange(nn)[None, :]]
    decmix = []
    for ci, c in enumerate(cat_cols):
        rows = np.where(cm[:, c])[0]; kk = pick[rows, nn + ci]; decmix.append(np.array([DEC[k_][ci][np.searchsorted(rows, r)] for k_, r in zip(kk, rows)]))
    res["cellmix"] = score(np.c_[Zmix, D[0][:, nn:]], decmix)
    # ensemble scores
    crps = []
    for j in range(nn):
        rows = nm[:, j]; X = D[:, rows, j]; y = Xt[rows, j]
        crps.append(np.mean(np.abs(X - y).mean(0) - 0.5 * np.abs(X[:, None] - X[None]).mean((0, 1))))
    res["crps"] = float(np.mean(crps))
    brier = []; brier_pt = []
    for ci, c in enumerate(cat_cols):
        Kc = len(maps[ci]); M = np.stack([dd[ci] for dd in DEC], 1); truth = te_cat[cm[:, c], ci]
        P = np.stack([(M == k).mean(1) for k in range(Kc)], 1); Y = np.eye(Kc)[truth]
        brier.append((((P - Y) ** 2).sum(1) + (M < 0).mean(1) ** 2).mean())   # invalid codes count as an extra class
        Pm = np.eye(Kc + 1)[np.where(res and votes[ci] >= 0, votes[ci], Kc)][:, :Kc]; brier_pt.append(((Pm - Y) ** 2).sum(1).mean())
    res["brier"] = float(np.mean(brier)); res["brier_vote"] = float(np.mean(brier_pt))
    out.write(json.dumps(res) + "\n"); out.flush(); print(d, ratio, split, trials, "ok", flush=True)
