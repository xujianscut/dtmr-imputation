import os, sys
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter")
os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np
from download_and_process import download_from_uci, process_default, process_shoppers, train_test_split
from generate_mask import generate_mask
for name, fn in (("default", process_default), ("shoppers", process_shoppers)):
    download_from_uci(name); fn(); train_test_split(name, ratio=0.7, mask_prob=0.3)
    for p in (0.3, 0.6):
        np.random.seed(int(p * 100))
        generate_mask(dataname=name, mask_type="MCAR", p=p, mask_num=2)
