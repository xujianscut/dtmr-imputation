"""Control: impute each masked test category independently from the observed training frequencies of its column.
Category TV of one imputed table (Monte Carlo over 2000 tables, same TV definition as analyze_draws) and the
expected empirical Brier score of 20 such draws (closed form). Columns weighted equally, as in analyze_draws."""
import os, sys, json, numpy as np
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
from dataset import load_dataset
info = lambda d: json.load(open(f"datasets/Info/{d}.json"))
MASKS = {("adult", 60): (0, 1, 2, 3), ("default", 60): (0, 1, 2, 5), ("shoppers", 60): (0, 1, 2, 3),
         ("adult", 30): (0, 1), ("default", 30): (0, 2), ("shoppers", 30): (0, 1)}
rng = np.random.default_rng(0)
for (d, r), sp in MASKS.items():
    cat_cols = info(d)["cat_col_idx"]
    for s in sp:
        (_, _, tr_mask, te_mask, _, _, tr_cat, te_cat, _, _, _) = load_dataset(d, s, "MCAR", str(r))
        tvs, brs = [], []
        for ci, c in enumerate(cat_cols):
            Kc = int(max(tr_cat[:, ci].max(), te_cat[:, ci].max())) + 1
            q = np.bincount(tr_cat[tr_mask[:, c] == 0, ci], minlength=Kc).astype(float); q /= q.sum()
            truth = te_cat[te_mask[:, c].astype(bool), ci]; n = len(truth); ts = np.bincount(truth, minlength=Kc) / n
            cnt = rng.multinomial(n, q, size=2000) / n
            tvs.append(0.5 * np.abs(cnt - ts).sum(1).mean())
            brs.append(1 - 2 * q @ ts + q @ q + (1 - q @ q) / 20)
        print(json.dumps(dict(data=d, ratio=r, split=s, tv=float(np.mean(tvs)), brier=float(np.mean(brs)))), flush=True)
