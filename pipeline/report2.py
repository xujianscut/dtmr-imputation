"""Draw K RePaint imputations of the TEST rows from a final DiffPuter model and save all draws (no scoring here).
Same sampler, seeds and preprocessing as report.py; output: draws/{data}_{ratio}_{split}_{trials}.npz"""
import os, sys, json, argparse
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
REPO = os.environ.get("DIFFPUTER_ROOT", "DiffPuter"); os.chdir(REPO); sys.path.insert(0, REPO)
import numpy as np, torch
from dataset import load_dataset, mean_std
from model import MLPDiffusion, Model
from diffusion_utils import impute_mask
ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--ratio"); ap.add_argument("--split", type=int)
ap.add_argument("--trials", type=int); ap.add_argument("--iter", type=int, default=4)
ap.add_argument("--K", type=int, default=20); ap.add_argument("--gpu", type=int); a = ap.parse_args()
dev = f"cuda:{a.gpu}"
(train_X, test_X, tr_mask, te_mask, train_num, _, tr_cat, te_cat, tr_ext, te_ext, bin_num) = load_dataset(a.data, a.split, "MCAR", a.ratio)
mean, std = mean_std(train_X, tr_ext); dim = train_X.shape[1]
model = Model(denoise_fn=MLPDiffusion(dim, 1024).to(dev), hid_dim=dim).to(dev)
model.load_state_dict(torch.load(f"ckpt/{a.data}/rate{a.ratio}/MCAR/{a.split}/{a.trials}_50/{a.iter}/model.pt", map_location=dev, weights_only=True))
net = model.denoise_fn_D
X = torch.tensor((test_X - mean) / std / 2); m = torch.tensor(te_ext)
Xm = ((1. - m.float()) * X).to(dev); mf = m.float().to(dev); out = []
for t in range(a.K):
    torch.manual_seed(7000 + t)
    r = impute_mask(net, Xm, m, X.shape[0], dim, 50, dev)
    out.append(((r * mf + Xm * (1 - mf)) * 2).cpu().numpy().astype(np.float32))
os.makedirs(ODIR + "/draws", exist_ok=True)
np.savez_compressed(f"{ODIR}/draws/{a.data}_{a.ratio}_{a.split}_{a.trials}.npz", D=np.stack(out), Xt=(X.numpy() * 2).astype(np.float32))
print("saved", flush=True)
