"""Design check: features grouped by role and key, averaged per group, then gated.

Made-up "languages" with five groups of features (role, key):
  has family | has script | has founder | similar_to language (1 to 4, weighted) | borrows_from language (1 to 4, weighted)
A text shows symbols of the groups, a few of the label's own, and noise. Two worlds:
  equal     every group shows up equally often
  unequal   family a lot, script and similar_to a little, founder and borrows_from never
Eight of 56 labels are never seen in training and are described by features only.

  sum          weighted sum of all features, no groups
  one gate     the earlier design: sum of all features, gates for key, value and that sum
  groups       weighted average per group, then a plain sum of the groups
  gate: type   groups, with one gate per group. The gate sees the kinds only: token key, role, feature key
  gate: all    the same, but the gate also sees the token's own value and the content of the group
  gate: wide   like "type", but with a separate gate for every number in the vector
  table: wide  a gate for every number, stored as one row per kind of group (nothing is shared between kinds)
  graph       a small graph network (R-GCN): one matrix per kind of group and one for the token itself, no gates
Every version except graph rotates features by role. All hide a label's own value in 30% of the steps.
Usage: python groups.py [equal|unequal ...] [labels=48] [only=graph,...] [norotation=1] [hide=0.3]
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1)
ARG = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
D, G, M, SYM, S, NEW = 64, 5, 4, 3, int(ARG.get("labels", 48)), 8
SIZE = (6, 4, 4, 8, 8); ROLE = torch.tensor([0, 0, 0, 1, 2]); KEY = torch.tensor([1, 2, 3, 0, 0])   # languages are values of the token's own key
OFF = torch.tensor([0, 6, 10, 14, 14]); NV = 22                       # similar_to and borrows_from point to the same eight languages
TXT = torch.tensor([0, 6, 10, 14, 22]); NT = 30                       # but leave different symbols in the text
SHARE = dict(equal=[.12] * 5, unequal=[.40, .10, 0., .10, 0.])
def world(seed):
    g = torch.Generator().manual_seed(seed); L = S + NEW; v = torch.zeros(L, G, M).long(); w = torch.zeros(L, G, M)
    for i in range(3): v[:, i, 0] = torch.randint(0, SIZE[i], (L,), generator=g); w[:, i, 0] = 1
    for l in range(L):
        for i in (3, 4):
            n = int(torch.randint(1, M + 1, (1,), generator=g)); v[l, i, :n] = torch.randperm(8, generator=g)[:n]; w[l, i, :n] = .2 + .8 * torch.rand(n, generator=g)
    return v, w, g
def texts(v, w, y, g, share, n=32):
    B = len(y); p = torch.tensor([*share, .1, max(0., .9 - sum(share))]); src = torch.multinomial(p, B * n, True, generator=g).view(B, n)
    grp = src.clamp(max=G - 1); mem = torch.multinomial(w[y].view(-1, M), n, True, generator=g).view(B, G, n).gather(1, grp[:, None]).squeeze(1)
    val = v[y].view(B, -1).gather(1, grp * M + mem) + TXT[grp]; s = torch.randint(0, SYM, (B, n), generator=g)
    noise = torch.randint(0, (NT + S + NEW) * SYM, (B, n), generator=g)
    return torch.where(src < G, val * SYM + s, torch.where(src == G, (NT + y[:, None]) * SYM + s, noise))
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; e = lambda n: nn.Parameter(torch.randn(n, D) * D ** -.5)
        s.K, s.V, s.O, s.X, s.R = e(4), e(NV), e(S + NEW), e((NT + S + NEW) * SYM), e(3); s.a = nn.Parameter(.1 * torch.randn(3, D // 2))
        s.read = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        out = D if how == "gate: wide" else 1; s.gt, s.gv, s.ga = nn.Linear(3 * D, out), nn.Linear(D, out), nn.Linear(5 * D, 1); s.g3 = nn.Linear(3 * D, 3)
        s.tab = nn.Parameter(torch.zeros(G, D)); s.W = nn.Parameter(torch.eye(D).repeat(G + 1, 1, 1) + .01 * torch.randn(G + 1, D, D))
        for l in (s.gt, s.gv, s.ga, s.g3): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)        # every gate starts at one half
    def labels(s, v, w, own):
        L = len(v); key = s.K[:1].expand(L, D); val = s.O[:L] * own[:, None]
        f = F.normalize(s.K[KEY][None, :, None] + s.V[v + OFF[None, :, None]], dim=-1); ang = s.a * (0. if "norotation=1" in sys.argv else 1.); c, t = ang[ROLE].cos()[:, None], ang[ROLE].sin()[:, None]
        if s.how == "graph": z = (f * w[..., None]).sum(2) / w.sum(2, keepdim=True); return F.normalize((key + val) @ s.W[G] + torch.einsum("lgd,gde->le", z, s.W[:G]), dim=-1)
        x, y = f.chunk(2, -1); f = torch.cat([x * c - y * t, x * t + y * c], -1) * w[..., None]
        if s.how in ("sum", "one gate"):
            tot = f.sum((1, 2))
            if s.how == "sum": return F.normalize(key + val + tot, dim=-1)
            g = torch.sigmoid(s.g3(torch.cat([key, val, tot], -1))); return F.normalize(g[:, :1] * key + g[:, 1:2] * val + g[:, 2:] * tot, dim=-1)
        z = f.sum(2) / w.sum(2, keepdim=True).clamp(min=1e-9)          # a dropped group has no weight and adds nothing
        if s.how == "groups": return F.normalize(key + val + z.sum(1), dim=-1)
        kinds = torch.cat([key[:, None].expand(L, G, D), s.R[ROLE].expand(L, G, D), s.K[KEY].expand(L, G, D)], -1)
        if s.how == "table: wide": return F.normalize(.5 * key + torch.sigmoid(s.gv(key)) * val + (torch.sigmoid(s.tab) * z).sum(1), dim=-1)
        g = torch.sigmoid(s.ga(torch.cat([kinds, val[:, None].expand(L, G, D), z], -1)) if s.how == "gate: all" else s.gt(kinds) )
        s.last = g.mean(-1).detach(); return F.normalize(.5 * key + torch.sigmoid(s.gv(key)) * val + (g * z).sum(1), dim=-1)
    def text(s, x): return F.normalize(s.read(s.X[x].mean(1) * x.shape[1] ** .5), dim=-1)
def one(how, share, seed, steps=1500):
    v, w, g = world(seed); torch.manual_seed(seed); m = Model(how); o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); sim = m.text(texts(v, w, y, g, share)) @ m.labels(v[:S], w[:S], (torch.rand(S, generator=g) >= float(ARG.get("hide", .3))).float()).T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); L = S + NEW; own = torch.ones(L); own[S:] = 0
    with torch.no_grad():
        def acc(lo, hi, own): y = torch.randint(lo, hi, (4000,), generator=ge); return 100 * ((m.text(texts(v, w, y, ge, share)) @ m.labels(v, w, own).T).argmax(1) == y).float().mean().item()
        r = acc(0, S, own), acc(S, L, own), acc(S, L, torch.ones(L)); return r, (m.last.mean(0).tolist() if hasattr(m, "last") else None)
if __name__ == "__main__":
    print(f"mean of 5 seeds (lowest-highest). guessing: 1 in {S + NEW}")
    for wd in [a for a in sys.argv[1:] if "=" not in a] or SHARE:
        for how in ARG["only"].split(",") if "only" in ARG else ("sum", "one gate", "groups", "gate: type", "gate: all", "gate: wide", "table: wide", "graph"):
            R = [one(how, SHARE[wd], s) for s in range(5)]; gs = [r[1] for r in R]
            print(f"{wd:8} {how:11}| " + " | ".join(f"{k} {st.mean(x):.0f} ({min(x):.0f}-{max(x):.0f})" for k, x in zip(("known", "new", "new, random value"), zip(*[r[0] for r in R]))) + (" | gates " + " ".join(f"{st.mean(x):.2f}" for x in zip(*gs)) if gs[0] else ""), flush=True)
