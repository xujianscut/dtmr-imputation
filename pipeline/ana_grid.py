"""Score every EM iterate (iter_k.npy) of every grid run: category share ratios, extinction, accuracy, numeric MAE and variance ratio."""
import os, sys, json, glob
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter")
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
from dataset import load_dataset, mean_std
out = open(ODIR + "/rounds.jsonl", "w")
for d in ("adult", "default", "shoppers"):
    info = json.load(open(f"datasets/Info/{d}.json")); cols = pd.read_csv(f"datasets/{d}/train.csv", nrows=1).columns
    num_cols, cat_cols = info["num_col_idx"], info["cat_col_idx"]
    for ratio in ("30", "60"):
        for split in (0, 1, 2):
            for tr in ("20_50", "1_50"):
                ck = f"ckpt/{d}/rate{ratio}/MCAR/{split}/{tr}"
                files = sorted(glob.glob(f"{ck}/iter_*.npy"), key=lambda f: int(f.split("_")[-1][:-4]))
                if not files: continue
                (train_X, _, mask, _, train_num, _, cat_idx, _, ext, _, bin_num) = load_dataset(d, split, "MCAR", ratio)
                mean, std = mean_std(train_X, ext); Xs = (train_X - mean) / std
                nn = train_num.shape[1]; cum = np.r_[0, np.cumsum(bin_num)]
                maps = []
                for c in cat_cols:
                    b = json.load(open(f"datasets/{d}/{cols[c]}_map_bin.json")); ix = json.load(open(f"datasets/{d}/{cols[c]}_map_idx.json"))
                    maps.append({b[k]: ix[k] for k in b})
                full = pd.read_csv(f"datasets/{d}/data.csv")
                def score(Z, k):
                    rec = dict(data=d, ratio=int(ratio), split=split, estep="mean" if tr == "20_50" else "draw", iter=k)
                    nm = mask[:, num_cols].astype(bool)
                    dd = Z[:, :nn][nm] - Xs[:, :nn][nm]; rec["mae"] = float(np.abs(dd).mean())
                    rec["var_ratio"] = float(np.mean([np.var(Z[nm[:, j], j]) / np.var(Xs[nm[:, j], j]) for j in range(nn) if np.var(Xs[nm[:, j], j]) > 0]))
                    bits = Z[:, nn:] * std[nn:] + mean[nn:]
                    R = {"rare": [], "mid": [], "common": []}; ext_ = nr = 0; acc = []
                    for ci, c in enumerate(cat_cols):
                        rows = mask[:, c].astype(bool); K = len(maps[ci])
                        B = (bits[rows, cum[ci]:cum[ci + 1]] > .5).astype(int)
                        dec = np.array([maps[ci].get("".join(map(str, r)), -1) for r in B])
                        truth = cat_idx[rows, ci]; acc.append(np.mean(dec == truth))
                        ff = full[cols[c]].astype(str).map(json.load(open(f"datasets/{d}/{cols[c]}_map_idx.json"))).value_counts(normalize=True)
                        ts = np.bincount(truth, minlength=K) / rows.sum(); im = np.bincount(dec[dec >= 0], minlength=K) / rows.sum()
                        for kk in range(K):
                            if ts[kk] * rows.sum() < 5: continue
                            f = ff.get(kk, 0); bkt = "rare" if f < .01 else ("mid" if f < .05 else "common")
                            R[bkt].append(im[kk] / ts[kk])
                            if bkt == "rare": nr += 1; ext_ += im[kk] == 0
                    for b, v in R.items(): rec[f"share_{b}"] = float(np.mean(v)) if v else None
                    rec.update(extinct=ext_ / max(nr, 1), n_rare=nr, cat_acc=float(np.mean(acc)))
                    return rec
                recs = [score(np.where(ext, 0., Xs), 0)] + [score(np.load(f), int(f.split("_")[-1][:-4])) for f in files]
                for r in recs: out.write(json.dumps(r) + "\n"); out.flush()
                print(d, ratio, split, tr, len(files), flush=True)
