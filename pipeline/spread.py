"""Robust numeric spread of final in-sample fills (iter_5): median over columns of variance ratio and of IQR ratio
(imputed vs true on missing cells), and fraction of imputed values outside the observed range of the column."""
import os, sys, json
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np
from dataset import load_dataset, mean_std
out = open(ODIR + "/spread.jsonl", "w")
for d in ("adult", "default", "shoppers"):
    for r in ("30", "60"):
        for s in ((0, 2) if (d, r) == ("default", "30") else (0, 1)):
            (X, _, mask, _, tn, _, _, _, ext, _, _) = load_dataset(d, s, "MCAR", r)
            mu, sd = mean_std(X, ext); Xs = (X - mu) / sd; nn = tn.shape[1]; nm = mask[:, json.load(open(f"datasets/Info/{d}.json"))["num_col_idx"]].astype(bool)
            for tr in ("20_50", "1_50"):
                Z = np.load(f"ckpt/{d}/rate{r}/MCAR/{s}/{tr}/iter_5.npy")
                vr, iq, oor = [], [], []
                for j in range(nn):
                    t, z, o = Xs[nm[:, j], j], Z[nm[:, j], j], Xs[~nm[:, j], j]
                    if np.var(t) == 0: continue
                    vr.append(np.var(z) / np.var(t))
                    qt = np.subtract(*np.percentile(t, [75, 25])); qz = np.subtract(*np.percentile(z, [75, 25]))
                    if qt > 0: iq.append(qz / qt)
                    oor.append(np.mean((z < o.min()) | (z > o.max())))
                rec = dict(data=d, ratio=int(r), split=s, estep="mean" if tr == "20_50" else "draw",
                           vr_med=float(np.median(vr)), iqr_med=float(np.median(iq)), oor=float(np.mean(oor)))
                out.write(json.dumps(rec) + "\n"); print(rec, flush=True)
