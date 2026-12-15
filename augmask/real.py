"""Shared data loaders and flow-matching utilities (load, MLP, sampler) used by aug.py and aug2.py. Originally: real tables, three column blocks A/B/C, rows see 1/2/3 blocks
with prob (q, 1-2q, q) (MCAR). Does self-masked MDFM lose the A x B -> C information
that complete rows identify? Target column sits in block C.
"""
import argparse, json, math, time, copy
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score

BLOCKS = {
    'california': (['Latitude', 'MedInc', 'HouseAge'], ['Longitude', 'AveRooms', 'AveBedrms'],
                   ['target', 'Population', 'AveOccup']),
    'bike': (['hour', 'temp', 'humidity'], ['workingday', 'weekday', 'windspeed'],
             ['count', 'month', 'weather']),
    'wine': (['alcohol', 'volatile.acidity', 'sulphates', 'pH'],
             ['density', 'residual.sugar', 'chlorides', 'citric.acid'],
             ['quality', 'fixed.acidity', 'free.sulfur.dioxide', 'total.sulfur.dioxide']),
}
TARGET = {'california': 'target', 'bike': 'count', 'wine': 'quality'}


def load(name):
    if name == 'california':
        d = fetch_california_housing(data_home='data', as_frame=True)
        df = d.frame.rename(columns={'MedHouseVal': 'target'})
    elif name == 'bike':
        df = fetch_openml('Bike_Sharing_Demand', version=2, as_frame=True, data_home='data', parser='auto').frame
        df = df.assign(workingday=(df.workingday.astype(str) == 'True').astype(float),
                       weather=df.weather.cat.codes.astype(float) if hasattr(df.weather, 'cat') else df.weather)
        for c in ['month', 'hour', 'weekday', 'count']:
            df[c] = df[c].astype(float)
    else:
        df = fetch_openml('wine_quality', version=1, as_frame=True, data_home='data', parser='auto').frame
    A, B, C = BLOCKS[name]
    cols = A + B + C
    x = df[cols].astype(float).to_numpy()
    assert np.isfinite(x).all() and len(x) > 1000, name
    blk = np.array([0] * len(A) + [1] * len(B) + [2] * len(C))
    return x, blk, cols.index(TARGET[name])


class MLP(nn.Module):
    def __init__(self, din, dout, h=512, L=4):
        super().__init__()
        layers, d = [], din
        for _ in range(L):
            layers += [nn.Linear(d, h), nn.SiLU()]; d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, dout))

    def forward(self, *xs):
        return self.net(torch.cat(xs, -1))


def temb(t):
    f = torch.arange(1, 5, device=t.device).float()
    return torch.cat([t, torch.sin(math.pi * f * t), torch.cos(math.pi * f * t)], -1)


def train_fm(x, steps, dev, seed, bs=1024):
    torch.manual_seed(seed)
    X = torch.tensor(x, device=dev, dtype=torch.float32); D = X.shape[1]
    m = MLP(D + 9, D).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        xb = X[torch.randint(len(X), (bs,), device=dev)]
        z = torch.randn_like(xb); t = torch.rand(bs, 1, device=dev)
        loss = ((m(t * xb + (1 - t) * z, temb(t)) - (xb - z)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m


@torch.no_grad()
def sample_fm(m, n, D, dev, nfe=100):
    x = torch.randn(n, D, device=dev)
    for i in range(nfe):
        x = x + m(x, temb(torch.full((n, 1), i / nfe, device=dev))) / nfe
    return x.cpu().numpy()


def cond_loss(m, xb, ctx, tgt, gen):
    z = torch.randn(xb.shape, device=xb.device, generator=gen)
    t = torch.rand(len(xb), 1, device=xb.device, generator=gen)
    v = m((t * xb + (1 - t) * z) * tgt, xb * ctx, ctx, tgt, temb(t))
    return (((v - (xb - z)) ** 2) * tgt).sum() / tgt.sum()


def train_cond(x, mask, steps, dev, seed, blk, balance=False, val=None, bs=1024):
    """Self-masked completion model. balance: equal batch share per #observed blocks.
    val: held-out complete rows; keep the checkpoint with best A,B -> C loss."""
    torch.manual_seed(seed)
    X = torch.tensor(np.nan_to_num(x * mask), device=dev, dtype=torch.float32)
    M = torch.tensor(mask, device=dev).float(); D = X.shape[1]
    m = MLP(4 * D + 9, D).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    nb = torch.tensor(np.stack([mask[:, blk == b].all(1) for b in range(3)], 1).sum(1), device=dev)
    w = (M.sum(1) > 0).float()  # rows with nothing visible never enter training
    if balance:
        for c in (1, 2, 3):
            if (nb == c).any():
                w[nb == c] = 1. / (nb == c).sum()
    if val is not None:
        V = torch.tensor(val, device=dev, dtype=torch.float32)
        vt = torch.tensor(blk == 2, device=dev).float().expand_as(V); vc = 1 - vt
        best, best_state, best_step = 1e9, None, 0
    for step in range(steps):
        idx = torch.multinomial(w, bs, replacement=True)
        xb, mb = X[idx], M[idx]
        tgt = mb * (torch.rand_like(mb) < .5).float()
        empty = tgt.sum(1) == 0
        tgt[empty] = tgt[empty].scatter(1, torch.multinomial(mb[empty], 1), 1.)
        ctx = mb - tgt
        z = torch.randn_like(xb); t = torch.rand(bs, 1, device=dev)
        v = m((t * xb + (1 - t) * z) * tgt, xb * ctx, ctx, tgt, temb(t))
        loss = (((v - (xb - z)) ** 2) * tgt).sum() / tgt.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if val is not None and (step + 1) % 250 == 0:
            g = torch.Generator(device=dev).manual_seed(0)
            with torch.no_grad():
                vl = np.mean([cond_loss(m, V, vc, vt, g).item() for _ in range(8)])
            if vl < best:
                best, best_state, best_step = vl, copy.deepcopy(m.state_dict()), step + 1
    if val is not None:
        m.load_state_dict(best_state)
        return m, best_step
    return m, steps


@torch.no_grad()
def impute(m, x, mask, dev, nfe=50, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(np.nan_to_num(x * mask), device=dev, dtype=torch.float32)
    ctx = torch.tensor(mask, device=dev).float(); tgt = 1 - ctx
    y = torch.randn_like(X) * tgt
    for i in range(nfe):
        y = y + m(y, X * ctx, ctx, tgt, temb(torch.full((len(X), 1), i / nfe, device=dev))) / nfe * tgt
    return (X * ctx + y * tgt).cpu().numpy()


def gbm(seed):
    return HistGradientBoostingRegressor(max_iter=300, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data'); ap.add_argument('--q', type=float); ap.add_argument('--seed', type=int)
    ap.add_argument('--steps', type=int, default=10000); ap.add_argument('--out')
    a = ap.parse_args(); dev = 'cuda'
    rng = np.random.default_rng(a.seed)
    x, blk, ti = load(a.data)
    # dequantize integer-valued columns, then Gaussianize with train-fitted quantiles
    for j in range(x.shape[1]):
        if np.allclose(x[:, j], np.round(x[:, j])):
            x[:, j] = x[:, j] + rng.uniform(-.5, .5, len(x))
    perm = rng.permutation(len(x)); ntr = int(.8 * len(x))
    tr, te = x[perm[:ntr]], x[perm[ntr:]]
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=a.seed).fit(tr)
    tr, te = qt.transform(tr).astype(np.float32), qt.transform(te).astype(np.float32)
    D = tr.shape[1]
    k = rng.choice([1, 2, 3], ntr, p=[a.q, 1 - 2 * a.q, a.q])
    bmask = rng.random((ntr, 3)).argsort(1) < k[:, None]
    mask = bmask[:, blk]
    full = bmask.all(1); ab_only = bmask[:, 0] & bmask[:, 1] & ~bmask[:, 2]
    AB = blk < 2
    res = dict(data=a.data, q=a.q, seed=a.seed, n_train=ntr, n_full=int(full.sum()))

    # References for the A,B -> target conditional, evaluated on the AB-only rows' hidden truth
    yt = tr[ab_only, ti]
    ho = np.ones(ntr, bool); ho[ab_only] = False
    res['ref_oracle_gbm_ho'] = r2_score(yt, gbm(a.seed).fit(tr[ho][:, AB], tr[ho, ti]).predict(tr[ab_only][:, AB]))
    cc = gbm(a.seed).fit(tr[full][:, AB], tr[full, ti])
    res['ref_cc_gbm'] = r2_score(yt, cc.predict(tr[ab_only][:, AB]))
    nA, nB = int((blk == 0).sum()), int((blk == 1).sum())
    add = HistGradientBoostingRegressor(max_iter=300, random_state=a.seed,
                                        interaction_cst=[list(range(nA)), list(range(nA, nA + nB))])
    res['ref_additive_gbm_ho'] = r2_score(yt, add.fit(tr[ho][:, AB], tr[ho, ti]).predict(tr[ab_only][:, AB]))

    def evaluate(tag, gen):
        res[f'{tag}_tstr'] = r2_score(te[:, ti], gbm(a.seed).fit(np.delete(gen, ti, 1), gen[:, ti])
                                      .predict(np.delete(te, ti, 1)))
        n = min(len(te), len(gen))
        Z = np.concatenate([te[:n], gen[:n]]); lab = np.r_[np.zeros(n), np.ones(n)]
        res[f'{tag}_c2st'] = float(cross_val_score(HistGradientBoostingClassifier(max_iter=200, random_state=a.seed),
                                                   Z, lab, cv=5, scoring='roc_auc').mean())

    t0 = time.time()
    if a.q == 0.02:
        evaluate('oracle_fm', sample_fm(train_fm(tr, a.steps, dev, a.seed), len(te), D, dev))
    evaluate('cc_fm', sample_fm(train_fm(tr[full], a.steps, dev, a.seed), len(te), D, dev))
    fidx = np.where(full)[0]; vsel = rng.permutation(fidx)[:max(10, len(fidx) // 5)]
    mask_v = mask.copy(); mask_v[vsel] = False  # validation rows invisible to the conditioner
    for tag, kw in [('mdfm', {}), ('mdfm_bal', dict(balance=True)),
                    ('mdfm_bal_es', dict(balance=True, val=tr[vsel])),
                    ('mdfm_es', dict(val=tr[vsel]))]:
        mm = mask_v if 'val' in kw else mask
        m, used = train_cond(tr, mm, a.steps, dev, a.seed, blk, **kw)
        draws = [impute(m, tr, mask, dev, seed=s) for s in range(5)]
        res[f'{tag}_imp_r2'] = r2_score(yt, np.mean([d[ab_only, ti] for d in draws], 0))
        res[f'{tag}_steps'] = used
        evaluate(tag, sample_fm(train_fm(draws[0], a.steps, dev, a.seed), len(te), D, dev))
    res['sec'] = round(time.time() - t0, 1)
    print(json.dumps(res))
    with open(a.out, 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
