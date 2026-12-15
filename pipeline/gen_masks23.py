"""Extra MCAR masks (idx 2,3) at 60% for adult/default/shoppers, same rule as generate_mask.py (uniform < p), seeded; never overwrites."""
import os, sys, numpy as np
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
from dataset import load_dataset, mean_std
for d in ("adult", "default", "shoppers"):
    base = f"datasets/{d}/masks/rate60/MCAR"
    tr0, te0 = np.load(f"{base}/train_mask_0.npy"), np.load(f"{base}/test_mask_0.npy")
    for idx in (2, 3):
        ptr, pte = f"{base}/train_mask_{idx}.npy", f"{base}/test_mask_{idx}.npy"
        assert not os.path.exists(ptr) and not os.path.exists(pte), ptr
        rng = np.random.default_rng(20261215 + 10 * idx + len(d))
        np.save(ptr, rng.random(tr0.shape) < 0.6); np.save(pte, rng.random(te0.shape) < 0.6)
        out = load_dataset(d, idx, "MCAR", "60"); X, ext = out[0], out[8]
        mean, std = mean_std(X, ext)
        print(d, idx, np.load(ptr).mean().round(4), "min std", float(np.min(std)), "nan", bool(np.isnan(std).any()), flush=True)
