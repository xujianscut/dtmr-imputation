"""AugMask channel study (Appendix B): how much of AugMask's output depends on the augmentation channel?

Flow-matching version of AugMask: missing entries are filled by a stochastic augmenter,
inputs are fully specified, the loss is applied to originally observed coordinates only.
Arms (same backbone, same steps):
  full        complete data, no missingness (upper reference)
  mean_mask   zero (= mean) fill, masked loss
  marg_mask   fill by sampling the observed marginal of the column, masked loss
  lgbm_mask   AugMask default: factorized heteroskedastic Gaussian from gradient boosting, masked loss
  lgbm_full   same augmentation, loss on all coordinates (AugFull)
  true_mask   oracle channel: hidden true value as the fill (an exact conditional draw under MCAR)
Bottleneck question: is lgbm_mask far from true_mask, relative to true_mask vs full?
"""
import argparse, json, math, time
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from sklearn.preprocessing import QuantileTransformer
from real import load, MLP, temb, sample_fm, gbm


def synth(n, rng):
    """Bimodal conditionals: x2 = +-|x1|, x4 = +-|x3|; mean-zero conditionals, strong dependence."""
    x1 = rng.standard_normal(n)
    x2 = rng.choice([-1, 1], n) * np.abs(x1) + .15 * rng.standard_normal(n)
    x3 = .6 * x1 + .8 * rng.standard_normal(n)
    x4 = rng.choice([-1, 1], n) * np.abs(x3) + .15 * rng.standard_normal(n)
    x5 = x2 * x4 / 1.5 + .3 * rng.standard_normal(n)
    x6 = rng.standard_normal(n)
    return np.stack([x1, x2, x3, x4, x5, x6], 1).astype(np.float32)


def lgbm_aug(xn, mask, seed):
    """Per column: out-of-fold mean model and log-squared-residual model (AugMask's LGBM-S)."""
    n, D = xn.shape
    mu = np.zeros((n, D), np.float32); sd = np.ones((n, D), np.float32)
    rng = np.random.default_rng(seed)
    for j in range(D):
        obs = np.where(mask[:, j])[0]; mis = np.where(~mask[:, j])[0]
        if len(mis) == 0:
            continue
        Xo = np.delete(xn, j, 1)
        fold = rng.random(len(obs)) < .5
        oof = np.zeros(len(obs))
        for f in (True, False):
            m = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(Xo[obs[fold != f]], xn[obs[fold != f], j])
            oof[fold == f] = m.predict(Xo[obs[fold == f]])
        mfull = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(Xo[obs], xn[obs, j])
        lr = np.log((xn[obs, j] - oof) ** 2 + 1e-6)
        vm = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(Xo[obs], lr)
        mu[mis, j] = mfull.predict(Xo[mis])
        sd[mis, j] = np.sqrt(np.exp(vm.predict(Xo[mis]) + 1.27))  # E[log chi2_1] = -1.27
    return mu, sd


def train(xfill_fn, mask, steps, dev, seed, D, masked=True, bs=1024):
    torch.manual_seed(seed)
    m = MLP(D + 9, D).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    M = torch.tensor(mask, device=dev).float(); n = len(M)
    for _ in range(steps):
        idx = torch.randint(n, (bs,), device=dev)
        xb = xfill_fn(idx); mb = M[idx] if masked else torch.ones_like(M[idx])
        z = torch.randn_like(xb); t = torch.rand(bs, 1, device=dev)
        loss = (((m(t * xb + (1 - t) * z, temb(t)) - (xb - z)) ** 2) * mb).sum() / mb.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data'); ap.add_argument('--p', type=float); ap.add_argument('--seed', type=int)
    ap.add_argument('--steps', type=int, default=10000); ap.add_argument('--out')
    a = ap.parse_args(); dev = 'cuda'
    rng = np.random.default_rng(a.seed)
    if a.data == 'synth':
        x = synth(25000, rng); ti = 4
        perm = rng.permutation(len(x)); tr, te = x[perm[:20000]], x[perm[20000:]]
    else:
        x, _, ti = load(a.data)
        for j in range(x.shape[1]):
            if np.allclose(x[:, j], np.round(x[:, j])):
                x[:, j] = x[:, j] + rng.uniform(-.5, .5, len(x))
        perm = rng.permutation(len(x)); ntr = int(.8 * len(x))
        tr, te = x[perm[:ntr]], x[perm[ntr:]]
    n, D = tr.shape
    mask = rng.random((n, D)) > a.p
    mask[mask.sum(1) == 0, 0] = True
    if a.data != 'synth':
        # fit the marginal transform on observed training cells only (no access to hidden values)
        qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=a.seed).fit(np.where(mask, tr, np.nan))
        tr, te = qt.transform(tr).astype(np.float32), qt.transform(te).astype(np.float32)
    assert (~mask).any()
    xn = np.where(mask, tr, np.nan)
    t0 = time.time()
    mu, sd = lgbm_aug(xn, mask, a.seed)
    res = dict(data=a.data, p=a.p, seed=a.seed, n=n, aug_fit_sec=round(time.time() - t0, 1))
    # augmenter quality on the hidden entries
    hid = ~mask
    res['lgbm_mean_r2'] = float(1 - ((mu - tr)[hid] ** 2).sum() / ((tr[hid] - tr[hid].mean()) ** 2).sum())
    res['lgbm_z_sd'] = float(np.std(((tr - mu) / sd)[hid]))  # 1 = calibrated spread

    T = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)
    TR, MU, SD, MK = T(tr), T(mu), T(sd), T(mask)
    colobs = [torch.tensor(np.where(mask[:, j])[0], device=dev) for j in range(D)]

    def fill_true(idx): return TR[idx]
    def fill_mean(idx): return TR[idx] * MK[idx]
    def fill_lgbm(idx):
        return TR[idx] * MK[idx] + (MU[idx] + SD[idx] * torch.randn_like(MU[idx])) * (1 - MK[idx])
    def fill_marg(idx):
        smp = torch.stack([TR[colobs[j][torch.randint(len(colobs[j]), (len(idx),), device=dev)], j]
                           for j in range(D)], 1)
        return TR[idx] * MK[idx] + smp * (1 - MK[idx])

    def evaluate(tag, gen):
        res[f'{tag}_tstr'] = r2_score(te[:, ti], gbm(a.seed).fit(np.delete(gen, ti, 1), gen[:, ti])
                                      .predict(np.delete(te, ti, 1)))
        k = min(len(te), len(gen))
        Z = np.concatenate([te[:k], gen[:k]]); lab = np.r_[np.zeros(k), np.ones(k)]
        res[f'{tag}_c2st'] = float(cross_val_score(HistGradientBoostingClassifier(max_iter=200, random_state=a.seed),
                                                   Z, lab, cv=5, scoring='roc_auc').mean())
        res[f'{tag}_corr_err'] = float(np.linalg.norm(np.corrcoef(gen.T) - np.corrcoef(te.T)))
        if a.data == 'synth':  # mass between the two modes of x2|x1 (truth is tiny)
            res[f'{tag}_gap'] = float(np.mean(np.abs(gen[:, 1]) < .5 * np.abs(gen[:, 0])))

    arms = [('full', fill_true, np.ones_like(mask), True), ('true_mask', fill_true, mask, True),
            ('lgbm_mask', fill_lgbm, mask, True), ('lgbm_full', fill_lgbm, mask, False),
            ('marg_mask', fill_marg, mask, True), ('mean_mask', fill_mean, mask, True)]
    for tag, fn, mk, masked in arms:
        m = train(fn, mk, a.steps, dev, a.seed, D, masked=masked)
        evaluate(tag, sample_fm(m, len(te), D, dev))
    if a.data == 'synth':
        res['truth_gap'] = float(np.mean(np.abs(te[:, 1]) < .5 * np.abs(te[:, 0])))
    res['sec'] = round(time.time() - t0, 1)
    print(json.dumps(res))
    with open(a.out, 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
