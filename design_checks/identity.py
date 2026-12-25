"""Design check: how do a token's key and value form its identity?

Three label sets (key: language, nationality, topic), 20 known and 6 new labels each, three features per label.
A text shows symbols of one label from every set. The question names a key: "which language?".
The key's vector is the same in the question and in the labels. Values come from one table per key.

  sum       key + value
  value     value only. The key is only known through the table that the value comes from
  is_a      value, and the key as a feature: is_a concept:language, rotated and gated like other features
  joined    first half of the vector from the key, second half from the value
  network   a small network over key and value
"own set": compared with labels of the asked set. "all sets": compared with all 78 labels, never trained.
Usage: python identity.py [nofeatures]
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1)
D, KEYS, S, NEW, SYM, SZ = 64, 3, 20, 6, 3, (5, 4, 4)
L = S + NEW; NF = sum(SZ); OFF = torch.tensor([0, 5, 9])
def world(seed):
    g = torch.Generator().manual_seed(seed); allc = torch.cartesian_prod(*[torch.arange(n) for n in SZ]); F_ = []
    while len(F_) < KEYS:
        c = allc[torch.randperm(len(allc), generator=g)[:L]]
        if all(set(c[S:, i].tolist()) <= set(c[:S, i].tolist()) for i in range(3)): F_.append(c + OFF)
    return torch.stack(F_), g                                           # key x label x feature
NSYM = KEYS * (NF + L) * SYM
def texts(f, y, g, n=16):                                               # y: batch x key
    B = len(y); out = []
    for k in range(KEYS):
        src = torch.rand(B, n, generator=g); s = torch.randint(0, SYM, (B, n), generator=g); base = k * (NF + L)
        a = f[k][y[:, k]].gather(1, torch.randint(0, 3, (B, n), generator=g)); noise = torch.randint(0, NSYM, (B, n), generator=g)
        out.append(torch.where(src < .55, (base + a) * SYM + s, torch.where(src < .7, (base + NF + y[:, k:k+1]) * SYM + s, noise)))
    return torch.cat(out, 1)
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; s.use = 0. if "nofeatures" in sys.argv else 1.; e = lambda *n: nn.Parameter(torch.randn(*n, D) * D ** -.5)
        s.K, s.V, s.FK, s.FV, s.X = e(KEYS), e(KEYS, L), e(KEYS, 3), e(KEYS, NF), e(NSYM); s.a = nn.Parameter(.1 * torch.randn(2, D // 2)); s.g = nn.Parameter(torch.zeros(KEYS, 4))
        s.net = nn.Sequential(nn.Linear(2 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)); s.read = nn.Sequential(nn.Linear(2 * D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def rot(s, x, r): u, v = x.chunk(2, -1); c, t = s.a[r].cos(), s.a[r].sin(); return torch.cat([u * c - v * t, u * t + v * c], -1)
    def labels(s, f, own):
        k = s.K[:, None].expand(KEYS, L, D); v = s.V * own[..., None]; kid = torch.tensor([0] * 5 + [1] * 4 + [2] * 4)
        idx = torch.arange(KEYS)[:, None, None]; ft = s.rot(F.normalize(s.FK[idx, kid[f]] + s.FV[idx, f], dim=-1), 0); g = torch.sigmoid(s.g)[:, None]
        i = {"sum": lambda: k + v, "value": lambda: v, "is_a": lambda: v + g[..., 3:] * s.rot(k, 1), "joined": lambda: 2 ** .5 * torch.cat([k[..., :D // 2], v[..., D // 2:]], -1), "network": lambda: s.net(torch.cat([k, v], -1))}[s.how]()
        return F.normalize(i + (g[..., :3, None] * ft).sum(2) * s.use, dim=-1)
    def ask(s, x, k): return F.normalize(s.read(torch.cat([s.X[x].mean(1) * x.shape[1] ** .5, s.K[k]], -1)), dim=-1)
def one(how, seed, steps=2500):
    f, g = world(seed); torch.manual_seed(seed); m = Model(how); o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64, KEYS), generator=g); k = torch.randint(0, KEYS, (64,), generator=g); T = m.labels(f, (torch.rand(KEYS, L, generator=g) >= .3 * m.use).float())[:, :S]
        sim = (T[k] @ m.ask(texts(f, y, g), k)[..., None]).squeeze(-1); t = y.gather(1, k[:, None]); l = (sim - sim.gather(1, t) + .2).clamp(min=0).scatter(1, t, 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); own = torch.ones(KEYS, L); own[:, S:] = 0; r = []
    with torch.no_grad():
        T = m.labels(f, own)
        for lo, hi in ((0, S), (S, L)):
            y = torch.randint(lo, hi, (4000, KEYS), generator=ge); k = torch.randint(0, KEYS, (4000,), generator=ge); q = m.ask(texts(f, y, ge), k); t = y.gather(1, k[:, None])[:, 0]
            r += [100 * ((T[k] @ q[..., None]).squeeze(-1).argmax(1) == t).float().mean().item(), 100 * ((q @ T.view(-1, D).T).argmax(1) == k * L + t).float().mean().item()]
    return r
if __name__ == "__main__":
    print("mean of 5 seeds (lowest-highest). guessing: 4% in the own set")
    for how in ("sum", "value", "is_a", "joined", "network"):
        R = [one(how, s) for s in range(5)]; print(f"{how:8}| " + " | ".join(f"{n} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for n, v in zip(("known, own set", "known, all sets", "new, own set", "new, all sets"), zip(*R))), flush=True)
