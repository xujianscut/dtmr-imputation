"""AugMask channel study, stronger channels (Appendix B): can a stronger channel close the AugMask gap, and does
self-augmentation (own conditional samples as context, loss on observed coords only) help?

Arms: true_mask (oracle channel), lgbm_mask (AugMask default),
      cfm_mask  (MDFM-style conditional flow imputer as the channel, masked loss),
      cfm_full  (same completions, loss on all coords = MDFM pipeline),
      self_mask (warm start from LGBM, refresh fills from the model's own inpainting, masked loss),
      self_full (same refresh, loss on all coords = DiffPuter-style self-training).
"""
import argparse, json, time
import numpy as np, torch
from sklearn.preprocessing import QuantileTransformer
from real import load, MLP, temb, sample_fm, train_cond, impute
from aug import synth, lgbm_aug
import aug as A


@torch.no_grad()
def inpaint(m, xo, mk, nfe=100, U=3, bs=8192):
    """RePaint-style conditional sampling from an unconditional flow; observed coords
    are drawn from the forward kernel x_t = t x + (1-t) eps at every step."""
    outs = []
    for s in range(0, len(xo), bs):
        X, M = xo[s:s + bs], mk[s:s + bs]
        x = torch.randn_like(X); dt = 1. / nfe
        for i in range(nfe):
            t = i * dt
            for u in range(U):
                x = M * (t * X + (1 - t) * torch.randn_like(X)) + (1 - M) * x
                xn = x + m(x, temb(torch.full((len(X), 1), t, device=X.device))) * dt
                if u < U - 1:
                    r = t / (t + dt)
                    sig = np.sqrt(max((1 - t) ** 2 - (r * (1 - t - dt)) ** 2, 0.))
                    x = r * xn + sig * torch.randn_like(xn)
                else:
                    x = xn
        outs.append(M * X + (1 - M) * x)
    return torch.cat(outs)


def train_self(TR, MK, init_fill, steps, dev, seed, D, masked, bs=1024):
    refresh = max(steps // 5, 1)
    torch.manual_seed(seed)
    m = MLP(D + 9, D).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    fill = init_fill.clone(); n = len(TR)
    for step in range(steps):
        if step > 0 and step % refresh == 0:
            m.eval(); fill = inpaint(m, TR * MK, MK); m.train()
        idx = torch.randint(n, (bs,), device=dev)
        xb = TR[idx] * MK[idx] + fill[idx] * (1 - MK[idx])
        mb = MK[idx] if masked else torch.ones_like(MK[idx])
        z = torch.randn_like(xb); t = torch.rand(bs, 1, device=dev)
        loss = (((m(t * xb + (1 - t) * z, temb(t)) - (xb - z)) ** 2) * mb).sum() / mb.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval(); final = inpaint(m, TR * MK, MK)
    return m, final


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
    hid = ~mask
    assert hid.any()
    t0 = time.time()
    mu, sd = lgbm_aug(np.where(mask, tr, np.nan), mask, a.seed)
    res = dict(data=a.data, p=a.p, seed=a.seed, n=n)

    T = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)
    TR, MU, SD, MK = T(tr), T(mu), T(sd), T(mask)

    def r2(fill):  # channel quality on hidden entries (fill: numpy, one or mean of draws)
        return float(1 - ((fill - tr)[hid] ** 2).sum() / ((tr[hid] - tr[hid].mean()) ** 2).sum())

    # conditional flow imputer (MDFM channel), 5 offline draws, one picked per batch
    cm, _ = train_cond(tr, mask, a.steps, dev, a.seed, np.zeros(D, int))
    draws = np.stack([impute(cm, tr, mask, dev, seed=s) for s in range(5)])
    res['ch_lgbm_r2'] = r2(mu); res['ch_cfm_r2'] = r2(draws.mean(0))
    DR = T(draws)

    def fill_lgbm(idx):
        return TR[idx] * MK[idx] + (MU[idx] + SD[idx] * torch.randn_like(MU[idx])) * (1 - MK[idx])
    def fill_cfm(idx):
        return DR[torch.randint(5, (len(idx),), device=dev), idx]

    # A.evaluate needs closure state; rebuild a small evaluator here
    from sklearn.metrics import r2_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    def evaluate(tag, gen):
        res[f'{tag}_tstr'] = r2_score(te[:, ti], A.gbm(a.seed).fit(np.delete(gen, ti, 1), gen[:, ti])
                                      .predict(np.delete(te, ti, 1)))
        k = min(len(te), len(gen))
        Z = np.concatenate([te[:k], gen[:k]]); lab = np.r_[np.zeros(k), np.ones(k)]
        res[f'{tag}_c2st'] = float(cross_val_score(HistGradientBoostingClassifier(max_iter=200, random_state=a.seed),
                                                   Z, lab, cv=5, scoring='roc_auc').mean())
        res[f'{tag}_corr_err'] = float(np.linalg.norm(np.corrcoef(gen.T) - np.corrcoef(te.T)))
        if a.data == 'synth':
            res[f'{tag}_gap'] = float(np.mean(np.abs(gen[:, 1]) < .5 * np.abs(gen[:, 0])))

    for tag, fn, masked in [('true_mask', lambda idx: TR[idx], True), ('lgbm_mask', fill_lgbm, True),
                            ('cfm_mask', fill_cfm, True), ('cfm_full', fill_cfm, False)]:
        m = A.train(fn, mask, a.steps, dev, a.seed, D, masked=masked)
        evaluate(tag, sample_fm(m, len(te), D, dev))
    init = MU + SD * torch.randn_like(MU)
    for tag, masked in [('self_mask', True), ('self_full', False)]:
        m, final = train_self(TR, MK, init, a.steps, dev, a.seed, D, masked)
        res[f'ch_{tag}_r2'] = r2(final.cpu().numpy())  # single draw
        evaluate(tag, sample_fm(m, len(te), D, dev))
    res['ch_lgbm_draw_r2'] = r2((MU + SD * torch.randn_like(MU)).cpu().numpy())
    res['ch_cfm_draw_r2'] = r2(draws[0])
    if a.data == 'synth':
        res['truth_gap'] = float(np.mean(np.abs(te[:, 1]) < .5 * np.abs(te[:, 0])))
    res['sec'] = round(time.time() - t0, 1)
    print(json.dumps(res))
    with open(a.out, 'a') as f:
        f.write(json.dumps(res) + '\n')


if __name__ == '__main__':
    main()
