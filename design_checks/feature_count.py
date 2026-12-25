"""Design check: does a token's own value drown when it has many features?

The same made-up "languages" and weighted sum as in fusion.py, now with 3, 8 or 16 features per label.
Twins are labels with identical features, so only their own value can tell them apart.

  sum       every feature counts fully
  root      features are divided by the square root of their number
  average   features are divided by their number
Usage: python feature_count.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(2)
D, VAL, SYM = 64, 4, 3                                     # every feature has 4 possible values
def world(n, seed):
    g = torch.Generator().manual_seed(seed)
    while True:
        c = torch.randint(0, VAL, (32, n), generator=g)
        if len(torch.unique(c, dim=0)) == 32 and all(set(c[24:, i].tolist()) <= set(c[:24, i].tolist()) for i in range(n)): break
    return torch.cat([c[:24], c[:6], c[24:]]) + torch.arange(n) * VAL, g
def texts(f, y, g, L=32):
    n, NL, B = f.shape[1], len(f), len(y); src = torch.rand(B, L, generator=g); s = torch.randint(0, SYM, (B, L), generator=g)
    a = f[y].gather(1, torch.randint(0, n, (B, L), generator=g)); noise = torch.randint(0, (n * VAL + NL) * SYM, (B, L), generator=g)
    return torch.where(src < .45, a * SYM + s, torch.where(src < .6, (n * VAL + y[:, None]) * SYM + s, noise))
def one(n, how, seed, steps=1500, S=30):
    f, g = world(n, seed); NL = len(f); torch.manual_seed(seed); e = lambda k: nn.Parameter(torch.randn(k, D) * D ** -.5)
    K, V, O, X = e(n + 1), e(n * VAL), e(NL), e((n * VAL + NL) * SYM); read = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    scale = dict(sum=1, root=n ** -.5, average=1 / n)[how]
    def labels(own): return F.normalize(K[0] + O * own[:, None] + scale * F.normalize(K[1:] + V[f], dim=-1).sum(1), dim=-1)
    def text(x): return F.normalize(read(X[x].mean(1) * x.shape[1] ** .5), dim=-1)
    o = torch.optim.AdamW([K, V, O, X, *read.parameters()], 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); sim = text(texts(f, y, g)) @ labels((torch.rand(NL, generator=g) >= .3).float())[:S].T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); own = torch.ones(NL); own[S:] = 0
    with torch.no_grad():
        def acc(ys): y = ys[torch.randint(0, len(ys), (4000,), generator=ge)]; return 100 * ((text(texts(f, y, ge)) @ labels(own).T).argmax(1) == y).float().mean().item()
        return acc(torch.arange(S)), acc(torch.tensor([*range(6), *range(24, 30)])), acc(torch.arange(S, NL))
if __name__ == "__main__":
    print("mean of 5 seeds (lowest-highest), values hidden in 30% of training")
    for n in (3, 8, 16):
        for how in ("sum", "root", "average"):
            R = [one(n, how, s) for s in range(5)]
            print(f"{n:2} features {how:8} | " + " | ".join(f"{k} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for k, v in zip(("known", "twins", "new"), zip(*R))), flush=True)
