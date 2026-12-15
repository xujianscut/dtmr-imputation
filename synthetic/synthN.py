"""Controlled test of the finite-N feedback recursion (one missing block, learned conditional model).
U ~ N(0,1) always observed. Block Y = (y, b1, b2): y | U bimodal with known conditional variance; category c | U in {0,1,2,3}
with softmax probabilities (category 3 least frequent, 1.16% under U ~ N(0,1)), binary code (b1,b2). The whole block is missing with prob rho.
Loop: round 0 fills missing blocks with the observed mean; each round fits a conditional flow-matching model q(Y|U) from
scratch on the completed table and refills missing blocks with the average of N draws (no decoding, as in DiffPuter).
We record, for draws of each fitted model on a fresh grid of U: conditional variance of y (vs truth) and mass of draws
near the rare vertex (1,1) (vs truth), plus the theory recursion V_{t+1}=(1-rho)V+(rho/N)V_t+rho(1-rho)(mu_t-mu)^2."""
import json, sys, numpy as np, torch, torch.nn as nn
ODIR = os.environ.get("DTMR_OUT", os.path.dirname(os.path.abspath(__file__)))  # outputs and saved draws
dev = "cuda:%s" % sys.argv[1]; out = open(ODIR + "/synthN/synthN.jsonl", "a")
RHO, n, T, STEPS = 0.6, 20000, 6, 4000
W = np.array([[0., 0.], [1.2, 0.3], [-1.2, 0.3], [0.8, -3.0]])   # logits a*U + b per category
CODES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
def probs(u): z = u[:, None] * W[:, 0] + W[:, 1]; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
def sample_true(u, rng):
    s = rng.choice([-1., 1.], len(u)); y = np.sin(2 * u) + 0.8 * s + 0.3 * rng.standard_normal(len(u))
    P = probs(u); c = (rng.random(len(u))[:, None] > np.cumsum(P, 1)).sum(1); return np.c_[y, CODES[c]]
TRUE_VAR_Y = 0.64 + 0.09; MU_Y = lambda u: np.sin(2 * u)
class Net(nn.Module):
    def __init__(s, d=3):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d + 2, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, d))
    def forward(s, x, t, u): return s.f(torch.cat([x, t, u], 1))
def fit(Y, U, seed):
    torch.manual_seed(seed); net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    Y, U = torch.tensor(Y, dtype=torch.float32, device=dev), torch.tensor(U[:, None], dtype=torch.float32, device=dev)
    for it in range(STEPS):
        i = torch.randint(0, len(Y), (2048,), device=dev); x1 = Y[i]; x0 = torch.randn_like(x1); t = torch.rand(len(i), 1, device=dev)
        loss = ((net((1 - t) * x0 + t * x1, t, U[i]) - (x1 - x0)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net
@torch.no_grad()
def draw(net, U, gen):
    U = torch.tensor(U[:, None], dtype=torch.float32, device=dev); x = torch.randn(len(U), 3, device=dev, generator=gen); h = 1 / 50
    for k in range(50): x = x + h * net(x, torch.full((len(U), 1), k * h, device=dev), U)
    return x.cpu().numpy()
for seed in (0, 1, 2):
    for N in (1, 2, 5, 20):
        rng = np.random.default_rng(seed); U = rng.standard_normal(n); Y = sample_true(U, rng); miss = rng.random(n) < RHO
        Ug = np.repeat(np.linspace(-1.5, 1.5, 31), 400)            # evaluation grid: 31 contexts x 400 draws
        p_rare = probs(np.linspace(-1.5, 1.5, 31))[:, 3]
        Yc = Y.copy(); Yc[miss] = Y[~miss].mean(0)                # round-0 completion: observed mean
        gen = torch.Generator(device=dev); gen.manual_seed(1000 + seed)
        V_th, mu_err = None, None
        for t in range(1, T + 1):
            net = fit(Yc, U, 100 * seed + t)
            G = draw(net, Ug, gen).reshape(31, 400, 3)
            vy = G[:, :, 0].var(1)                                  # conditional variance of y at each context
            near = (np.abs(G[:, :, 1:] - 1).max(2) < 0.15).mean(1)  # mass of draws near the rare vertex (1,1)
            dec = ((G[:, :, 1:] > .5).all(2)).mean(1)               # rare share after thresholding a single draw
            # theory: Q_1 = (1-rho)P + rho*delta(m0); V_{t+1} = (1-rho)V + (rho/N)V_t + rho(1-rho)(mu_t-mu)^2
            ug = np.linspace(-1.5, 1.5, 31); m0 = Y[~miss, 0].mean()
            if t == 1:
                mu_t = (1 - RHO) * MU_Y(ug) + RHO * m0; V_th = (1 - RHO) * TRUE_VAR_Y + RHO * (1 - RHO) * (m0 - MU_Y(ug)) ** 2
                w_th = (1 - RHO) * p_rare
            else:
                V_th = (1 - RHO) * TRUE_VAR_Y + (RHO / N) * V_th + RHO * (1 - RHO) * (mu_t - MU_Y(ug)) ** 2
                mu_t = (1 - RHO) * MU_Y(ug) + RHO * mu_t; w_th = (1 - RHO) * p_rare + RHO * w_th ** N
            rec = dict(seed=seed, N=N, round=t, var_ratio=float(vy.mean() / TRUE_VAR_Y), var_ratio_theory=float(V_th.mean() / TRUE_VAR_Y),
                       rare_vertex_ratio=float(near.sum() / p_rare.sum()), rare_vertex_theory=float(w_th.sum() / p_rare.sum()),
                       rare_decoded_ratio=float(dec.sum() / p_rare.sum()), limit=(1 - RHO) / (1 - RHO / N))
            out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
            # refill missing blocks with the average of N draws from the current model
            Dm = np.mean([draw(net, U[miss], gen) for _ in range(N)], 0); Yc = Y.copy(); Yc[miss] = Dm
