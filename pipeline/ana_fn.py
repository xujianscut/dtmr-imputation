"""Training-input diagnostics across N (number of averaged draws per fill) for Adult/Default at 60%.
For every iterate iter_k.npy (k=1..5) of runs with N in {1,2,5,10,20}: fraction of imputed binary code coordinates that are
fractional (in (0.1,0.9) after inverting the standardisation), mean squared distance of imputed bits to the nearest of {0,1},
decoded rare/mid share ratios and extinction, categorical accuracy, and the median numeric variance ratio (own masks)."""
import os, sys, json
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
from dataset import load_dataset, mean_std
out = open(ODIR + "/fn_scores.jsonl", "w")
for d in ("adult", "default", "shoppers"):
    info = json.load(open(f"datasets/Info/{d}.json")); cols = pd.read_csv(f"datasets/{d}/train.csv", nrows=1).columns
    num_cols, cat_cols = info["num_col_idx"], info["cat_col_idx"]
    for s in (0, 1):
        (X, _, mask, _, tn, _, cat_idx, _, ext, _, bin_num) = load_dataset(d, s, "MCAR", "60")
        mean, std = mean_std(X, ext); Xs = (X - mean) / std; nn = tn.shape[1]; cum = np.r_[0, np.cumsum(bin_num)]
        maps = []
        for c in cat_cols:
            b = json.load(open(f"datasets/{d}/{cols[c]}_map_bin.json")); ix = json.load(open(f"datasets/{d}/{cols[c]}_map_idx.json"))
            maps.append({b[k]: ix[k] for k in b})
        full = pd.read_csv(f"datasets/{d}/data.csv")
        ff = [full[cols[c]].astype(str).map(json.load(open(f"datasets/{d}/{cols[c]}_map_idx.json"))).value_counts(normalize=True) for c in cat_cols]
        nm = mask[:, num_cols].astype(bool); bm = ext[:, nn:].astype(bool)
        for N in (1, 2, 5, 10, 20):
            for k in range(1, 6):
                f = f"ckpt/{d}/rate60/MCAR/{s}/{N}_50/iter_{k}.npy"
                if not os.path.exists(f): continue
                Z = np.load(f); bits = Z[:, nn:] * std[nn:] + mean[nn:]; ib = bits[bm]
                rec = dict(data=d, split=s, N=N, iter=k, frac=float(np.mean((ib > .1) & (ib < .9))),
                           dist=float(np.mean(np.minimum(ib ** 2, (ib - 1) ** 2))))
                rec["vr_med"] = float(np.median([np.var(Z[nm[:, j], j]) / np.var(Xs[nm[:, j], j]) for j in range(nn) if np.var(Xs[nm[:, j], j]) > 0]))
                rec["mae"] = float(np.abs(Z[:, :nn][nm] - Xs[:, :nn][nm]).mean())
                R = {"rare": [], "mid": []}; ext_ = nr = 0; acc = []
                for ci, c in enumerate(cat_cols):
                    rows = mask[:, c].astype(bool); K = len(maps[ci])
                    B = (bits[rows, cum[ci]:cum[ci + 1]] > .5).astype(int)
                    dec = np.array([maps[ci].get("".join(map(str, r)), -1) for r in B]); truth = cat_idx[rows, ci]
                    acc.append(np.mean(dec == truth))
                    ts = np.bincount(truth, minlength=K) / rows.sum(); im = np.bincount(dec[dec >= 0], minlength=K) / rows.sum()
                    for kk in range(K):
                        if ts[kk] * rows.sum() < 5: continue
                        fq = ff[ci].get(kk, 0); bkt = "rare" if fq < .01 else ("mid" if fq < .05 else None)
                        if bkt: R[bkt].append(im[kk] / ts[kk])
                        if bkt == "rare": nr += 1; ext_ += im[kk] == 0
                rec.update(share_rare=float(np.mean(R["rare"])), share_mid=float(np.mean(R["mid"])), extinct=ext_ / max(nr, 1), cat_acc=float(np.mean(acc)))
                out.write(json.dumps(rec) + "\n"); out.flush()
            print(d, s, N, flush=True)
