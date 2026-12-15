"""Fraction of imputed binary code coordinates that are fractional, in (0.1,0.9) after inverting the standardisation,
in the training table read by the fifth fit (iter_4.npy), for mean-fed (N=20) and draw-fed (N=1) runs."""
import os, sys, json
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np
from dataset import load_dataset, mean_std
out = open(ODIR + "/frac_fill.jsonl", "w")
for d in ("adult", "default", "shoppers"):
    for r in ("30", "60"):
        for s in ((0, 2) if (d, r) == ("default", "30") else (0, 1)):
            (X, _, mask, _, tn, _, _, _, ext, _, _) = load_dataset(d, s, "MCAR", r)
            mean, std = mean_std(X, ext); nn = tn.shape[1]; bm = ext[:, nn:].astype(bool)
            for N in (20, 1):
                Z = np.load(f"ckpt/{d}/rate{r}/MCAR/{s}/{N}_50/iter_4.npy"); ib = (Z[:, nn:] * std[nn:] + mean[nn:])[bm]
                rec = dict(data=d, ratio=int(r), split=s, train="mean" if N == 20 else "draw", frac=float(np.mean((ib > .1) & (ib < .9))))
                out.write(json.dumps(rec) + "\n"); print(rec, flush=True)
