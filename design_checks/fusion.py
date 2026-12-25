"""Design check: how do key, value and features merge into one vector?

Made-up "languages": each label has three features (family, script, order) and a signature of its own.
A text shows symbols of the label's features and a few of its own. The answer is the nearest label vector.
Eight labels are never seen in training. They are described by features only, in new combinations.

  none       key + value, no features (control)
  sum        key + value + weighted sum of the features
  gate       three learned scalars per token, for key, value and summed features
  attention  key + value, plus attention over the features
  network    a small network over key, value and mean feature
"hide" = share of training steps in which a label's own value is left out, so the features have to carry it.
Usage: python fusion.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(2)
D, SIZES, SYM = 64, (6, 4, 4), 3
OFF = (0, 6, 10); NF = sum(SIZES)

def world(seed):
    g = torch.Generator().manual_seed(seed)
    allc = torch.cartesian_prod(*[torch.arange(n) for n in SIZES])
    while True:
        c = allc[torch.randperm(len(allc), generator=g)[:32]]; seen, new = c[:24], c[24:]
        if all(set(new[:, i].tolist()) <= set(seen[:, i].tolist()) for i in range(3)): break
    combos = torch.cat([seen, seen[:6], new])              # labels 24-29 are twins: same features as 0-5
    return combos + torch.tensor(OFF), g                   # 30 seen labels, then 8 new ones
def texts(feat, y, g, n=24):
    # vocabulary: symbols of every feature value, symbols of every label, noise
    NL = len(feat); B = len(y); src = torch.rand(B, n, generator=g); s = torch.randint(0, SYM, (B, n), generator=g)
    which = torch.randint(0, 3, (B, n), generator=g); f = feat[y].gather(1, which)
    noise = torch.randint(0, (NF + NL) * SYM, (B, n), generator=g)
    return torch.where(src < .45, f * SYM + s, torch.where(src < .6, (NF + y[:, None]) * SYM + s, noise))
class Model(nn.Module):
    def __init__(s, how, NL):
        super().__init__(); s.how = how; e = lambda n: nn.Embedding(n, D)
        s.K = e(4); s.V = e(NF); s.L = e(NL); s.X = e((NF + NL) * SYM)
        for m in (s.K, s.V, s.L, s.X): nn.init.normal_(m.weight, std=D ** -.5)       # every symbol starts at length ~1
        s.read = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        s.q, s.k, s.v = (nn.Linear(D, D) for _ in range(3)); s.g = nn.Linear(3 * D, 3); s.wk, s.wv, s.wf = (nn.Linear(D, D, bias=False) for _ in range(3))
        with torch.no_grad():
            s.g.bias.copy_(torch.tensor([1., 1., -1.]))
            for w in (s.wk, s.wv, s.wf, s.v): w.weight.copy_(torch.eye(D))    # start as a plain sum or average
            s.v.bias.zero_()
        s.net = nn.Sequential(nn.Linear(3 * D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def feats(s, f):                                        # a feature's value is itself a token: key + value
        kid = torch.tensor([1] * 6 + [2] * 4 + [3] * 4)[f]; return F.normalize(s.K(kid) + s.V(f), dim=-1)
    def fuse(s, key, val, fe, w):                           # fe: tokens x features x D, w: declared weights
        fe = fe * w[..., None]; tot = fe.sum(1)
        if s.how == "none": o = key + val
        elif s.how == "sum": o = key + val + tot
        elif s.how == "gate":
            g = torch.sigmoid(s.g(torch.cat([key, val, tot], -1))); o = g[:, :1] * s.wk(key) + g[:, 1:2] * s.wv(val) + g[:, 2:] * s.wf(tot)
        elif s.how == "attention":
            b = key + val; a = torch.softmax((s.q(b)[:, None] * s.k(fe)).sum(-1) / D ** .5, 1); o = b + (a[..., None] * s.v(fe)).sum(1)
        else: o = s.net(torch.cat([key, val, tot / 3], -1))
        return F.normalize(o, dim=-1)
    def labels(s, feat, own):                               # own: 1 keeps a label's value, 0 leaves it out
        n = len(feat); return s.fuse(s.K.weight[:1].expand(n, D), s.L.weight[:n] * own[:, None], s.feats(feat), torch.ones(n, 3))
    def text(s, x): return F.normalize(s.read(s.X(x).mean(1) * x.shape[1] ** .5), dim=-1)
def spear(a, b):
    r = lambda t: t.argsort().argsort().float(); a, b = r(a), r(b); return torch.corrcoef(torch.stack([a, b]))[0, 1].item()
def one(how, hide, seed, steps=1500):
    feat, g = world(seed); torch.manual_seed(seed); m = Model(how, len(feat)); NL = len(feat); S = 30
    i, j = torch.triu_indices(NL, NL, 1); over = (feat[i] == feat[j]).float().sum(1)
    with torch.no_grad(): T = m.labels(feat, torch.ones(NL)); start = spear((T[i] * T[j]).sum(1), over + 1e-3 * torch.rand(len(i)))
    o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); own = (torch.rand(S, generator=g) >= hide).float()
        sim = m.text(texts(feat, y, g)) @ m.labels(feat[:S], own).T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    m.eval(); ge = torch.Generator().manual_seed(7)
    with torch.no_grad():
        def acc(ys, own):
            y = ys[torch.randint(0, len(ys), (4000,), generator=ge)]; return 100 * ((m.text(texts(feat, y, ge)) @ m.labels(feat, own).T).argmax(1) == y).float().mean().item()
        out = torch.ones(NL); out[S:] = 0
        r = dict(seen=acc(torch.arange(S), out), twins=acc(torch.tensor([*range(6), *range(24, 30)]), out),
                 new=acc(torch.arange(S, NL), out), new_random_value=acc(torch.arange(S, NL), torch.ones(NL)))
        # do declared weights survive? one token with two families, weights w and 1-w
        W = torch.linspace(0, 1, 11); dev = []
        for a in range(6):
            for b in range(6):
                if a == b: continue
                fe = m.feats(torch.tensor([[a, b]] * 11)); t = m.fuse(m.K.weight[:1].expand(11, D), torch.zeros(11, D), fe, torch.stack([W, 1 - W], 1))
                d = (t * fe[:, 0]).sum(1) - (t * fe[:, 1]).sum(1); dev.append((d[1:] > d[:-1]).float().mean().item())
        r["weights"] = 100 * st.mean(dev)
    r["start"] = start; return r
if __name__ == "__main__":
    import sys; only = sys.argv[1:]
    print("mean of 5 seeds (lowest-highest). guessing: 1 in 38 = 3%")
    for how, hide in [("none", 0), ("sum", 0), ("gate", 0), ("attention", 0), ("network", 0), ("sum", .3), ("gate", .3), ("attention", .3), ("network", .3)]:
        if only and how not in only: continue
        R = [one(how, hide, s) for s in range(5)]
        print(f"{how:9} hide {hide:3} | " + " | ".join(f"{k} {st.mean(v):.{2 if k=='start' else 0}f} ({min(v):.{2 if k=='start' else 0}f}-{max(v):.{2 if k=='start' else 0}f})" for k in R[0] for v in [[r[k] for r in R]]), flush=True)
