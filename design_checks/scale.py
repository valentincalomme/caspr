"""Design check: how can features be merged without changing the scale of a vector?

Part 1, no training. A token x and n groups of features a, each a random vector of length 1. Gates g between 0 and 1.
  add             x + sum(g * a)
  add, unit       the same, scaled to length 1 (the current design)
  average         (x + sum(g * a)) / (1 + sum(g)), number by number: a weighted average with weight 1 for x
  average, own    the average, scaled back to the length that x had
  half            goes half the way from x to the average, so x always keeps at least half of the weight
Then the same on a dense graph with loops, merged again and again.

Part 2, training. Labels with none to five groups of features, as in groups.py. New labels have at least three.
Labels and texts are compared by distance. "unit" also scales the text vector to length 1, the others leave it free.
"box" keeps every number between two limits with tanh, for labels and texts, with random points spread evenly over that range:
  box, add; box, average; box, own    merged as above, then squashed.   box, inside    squashed first, then averaged
  box, pick     like box, average, but the token has a gate too, and only the share of each gate in their sum counts. No scaling
  box, picky    the same, starting with random gates that each favor a few numbers, instead of equal ones
  average, band   like "average, own", with the length of x kept between 0.5 and 1.5
Part 3, lengths: how long labels and texts get in training, and how much of a number comes from its biggest source.
Usage: python scale.py [geometry] [lengths] [equal|unequal ...] [only=...;...] [apart=1]
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F, statistics as st
from multiprocessing import Pool
torch.set_num_threads(1)
D, S, NEW, SYM, M = 64, 48, 8, 3, 4; L = S + NEW
SIZE = (6, 4, 4, 8, 8); G = len(SIZE); OFF = torch.tensor([0, 6, 10, 14, 22]); NV = 30
APART = float(next((a[6:] for a in sys.argv if a.startswith("apart=")), 1)); SHARE = dict(equal=[.18] * 5, unequal=[.55, .175, 0., .175, 0.])
B = (3 / D) ** .5                                         # half the width of the box, so that a random point in it has length 1
squash = lambda u: B * torch.tanh(u / B)
def merge(how, x, a, g, own=1.):                                    # x: (tokens, D), a and g: (tokens, groups, D). An absent group has gate 0
    if how.startswith("box, pick"): return squash((own * x + (g * a).sum(1)) / (own + g.sum(1)))   # the token has a gate of its own
    if how.startswith("box"):                               # "box, inside" averages points in the box. The others merge first and squash last
        if how == "box, inside": return merge("average", squash(x), squash(a), g)
        return squash(merge({"box, add": "add", "box, average": "average", "box, own": "average, own"}[how], x, a, g))
    t = x + (g * a).sum(1); own = x.norm(dim=-1, keepdim=True)
    if how.startswith("average"): t = t / (1 + g.sum(1))
    if how.startswith("half"): t = x + .5 * (g * (a - x[:, None])).sum(1) / (1 + g.sum(1))
    if how.endswith("unit"): return F.normalize(t, dim=-1)
    return F.normalize(t, dim=-1) * own if how.endswith(("own", "band")) else t
def geometry():
    g = torch.Generator().manual_seed(0); u = lambda *s: F.normalize(torch.randn(*s, D, generator=g), dim=-1); T = 2000
    x = u(T); gate = torch.rand(T, 1, D, generator=g); hows = ("add", "add, unit", "average", "average, own", "half", "half, own")
    print("length of the result, and (similarity to x), by number of unrelated groups. last: distance moved if every feature equals x")
    for how in hows:
        row = []
        for n in (0, 1, 4, 16, 64):
            t = merge(how, x, u(T, n), gate.expand(T, 1, D).repeat(1, n, 1)); row.append(f"{n}: {t.norm(dim=-1).mean():.2f} ({F.cosine_similarity(t, x).mean():.2f})")
        same = merge(how, x, x[:, None].repeat(1, 4, 1), torch.rand(T, 4, D, generator=g)); print(f"{how:13}| " + " | ".join(row) + f" | same {(same - x).norm(dim=-1).mean():.2f}")
    print("box: numbers between -1 and 1. length by number of unrelated groups, and distance moved if the features differ but their gated average is x")
    pt = lambda *s: B * torch.atanh(1.98 * torch.rand(*s, D, generator=g) - .99); y = pt(T)
    for how in ("box, add", "box, average", "box, own", "box, inside"):
        row = [f"{n}: {(merge(how, y, pt(T, n), torch.rand(T, 1, D, generator=g).repeat(1, n, 1)) / B).norm(dim=-1).mean():.2f}" for n in (0, 1, 4, 16, 64)]
        w, a = torch.rand(T, 4, D, generator=g), pt(T, 4); z = squash(a) if how == "box, inside" else a; z = (w * z).sum(1) / w.sum(1)
        if how == "box, inside": z = B * torch.atanh((z / B).clamp(-.999999, .999999))
        print(f"{how:13}| " + " | ".join(row) + f" | explained {((merge(how, z, a, w) - squash(z)) / B).norm(dim=-1).mean():.2f}")
    print("the same average, by number of groups, with gates that pick: length")
    for name in ("random gates", "one open group per number, x has weight 1", "one source per number, x can be it"):
        row = []
        for n in (1, 4, 16, 64):
            hot = lambda k: F.one_hot(torch.randint(0, k, (T, D), generator=g), k).transpose(1, 2).float(); own = 1.
            if name[0] == "r": k = torch.rand(T, n, D, generator=g)
            elif "weight" in name: k = hot(n)
            else: k = hot(n + 1); own, k = k[:, 0], k[:, 1:]
            row.append(f"{n}: {(merge('box, pick', y, pt(T, n), k, own) / B).norm(dim=-1).mean():.2f}")
        print(f"{name:42}| " + " | ".join(row))
    print("dense graph: 200 tokens, 8 random neighbors each, gates 0.5. length, and (average similarity between two tokens), by level")
    x = u(200); x = x - x.mean(0); nb = torch.randint(0, 200, (200, 8), generator=g); half = torch.full((200, 8, D), .5)
    for keep in (True, False):                             # keep: every level starts from the identity again. Otherwise from the level before
        for how in hows:
            h, row = x, []
            for lv in range(1, 65):
                h = merge(how, x if keep else h, h[nb], half)
                if lv in (1, 2, 8, 64): n = F.normalize(h, dim=-1); row.append(f"{lv}: {h.norm(dim=-1).mean():.3g} ({((n @ n.T).sum() - 200) / (200 * 199):.2f})")
            print(f"{'from identity' if keep else 'from last level':16}{how:13}| " + " | ".join(row))
def world(seed):
    g = torch.Generator().manual_seed(seed); v = torch.zeros(L, G, M).long(); w = torch.zeros(L, G, M)
    for l in range(L):
        n = int(torch.randint(3 if l >= S else 0, G + 1, (1,), generator=g))
        for i in torch.randperm(G, generator=g)[:n].tolist():
            m = int(torch.randint(1, M + 1, (1,), generator=g)) if i > 2 else 1; v[l, i, :m] = torch.randperm(SIZE[i], generator=g)[:m]; w[l, i, :m] = .2 + .8 * torch.rand(m, generator=g)
    return v, w, g
def texts(v, w, y, g, share, n=32):                        # what an absent group would have shown is noise
    B = len(y); p = torch.tensor(share) * (w[y].sum(2) > 0); p = torch.cat([p, torch.full((B, 1), .1)], 1); p = torch.cat([p, 1 - p.sum(1, keepdim=True)], 1).clamp(min=0)
    src = torch.multinomial(p, n, True, generator=g); grp = src.clamp(max=G - 1)
    mem = torch.multinomial(w[y].view(-1, M) + 1e-9, n, True, generator=g).view(B, G, n).gather(1, grp[:, None]).squeeze(1)
    val = v[y].view(B, -1).gather(1, grp * M + mem) + OFF[grp]; s = torch.randint(0, SYM, (B, n), generator=g); noise = torch.randint(0, (NV + L) * SYM, (B, n), generator=g)
    return torch.where(src < G, val * SYM + s, torch.where(src == G, (NV + y[:, None]) * SYM + s, noise))
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; H = D // 2; box = lambda n, d: B * torch.atanh(1.98 * torch.rand(n, d) - .99)
        e = lambda n, d: nn.Parameter(box(n, d) if how.startswith("box") else torch.randn(n, d) * D ** -.5)
        s.K, s.V, s.O, s.X = e(G + 1, H), e(NV, H), e(L, H), e((NV + L) * SYM, D); spread = 3. if "picky" in how else 0.; s.gate, s.mine = nn.Parameter(spread * torch.randn(G, D)), nn.Parameter(spread * torch.randn(D)); s.fixed = box(NEW, H) if how.startswith("box") else torch.randn(NEW, H) * D ** -.5; s.read = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def labels(s, v, w):                                   # a new label has the average of the known values, plus a fixed part of its own unless apart=0
        own = torch.cat([s.O[:S], s.O[:S].mean(0, keepdim=True) + APART * s.fixed]); x = torch.cat([s.K[G:].expand(L, -1), own], -1)
        if s.how.endswith("band"): n = x.norm(dim=-1, keepdim=True); x = x * n.clamp(.5, 1.5) / n
        a = torch.cat([s.K[:G][None].expand(L, G, -1), ((w / w.sum(2, keepdim=True).clamp(min=1e-9))[..., None] * s.V[v + OFF[None, :, None]]).sum(2)], -1)
        if "pick" in s.how: return merge(s.how, x, a, torch.exp(s.gate) * (w.sum(2) > 0)[..., None], torch.exp(s.mine))
        return merge(s.how, x, a, torch.sigmoid(s.gate) * (w.sum(2) > 0)[..., None])
    def text(s, x): t = s.read(s.X[x].mean(1) * x.shape[1] ** .5); return F.normalize(t, dim=-1) if s.how.endswith("unit") else squash(t) if s.how.startswith("box") else t
def near(t, l): return -.5 * ((t[:, None] - l[None]) ** 2).sum(-1)      # for length 1 this ranks and trains exactly like similarity
def one(arg, steps=1500):
    how, share, seed = arg; v, w, g = world(seed); torch.manual_seed(seed); m = Model(how); o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); sim = near(m.text(texts(v, w, y, g, share)), m.labels(v, w)[:S]); pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); n = (w.sum(2) > 0).sum(1)
    with torch.no_grad():
        T = m.labels(v, w); ln = T.norm(dim=-1)
        def acc(ids): y = ids[torch.randint(0, len(ids), (4000,), generator=ge)]; return 100 * (near(m.text(texts(v, w, y, ge, share)), T).argmax(1) == y).float().mean().item()
        k = torch.arange(S); return acc(k), acc(k[n[:S] <= 1]), acc(torch.arange(S, L)), 100 * ln[:S][n[:S] <= 1].mean().item(), 100 * ln[:S][n[:S] >= 4].mean().item()
MARKS = (0, 1500, 4000)
def look(arg):                                             # lengths and gates during training, in units where a box goes from -1 to 1
    how, share, seed = arg; v, w, g = world(seed); torch.manual_seed(seed); m = Model(how); o = torch.optim.AdamW(m.parameters(), 2e-3); n = (w.sum(2) > 0).sum(1)[:S]; out = []
    for i in range(MARKS[-1] + 1):
        if i in MARKS:
            with torch.no_grad():
                t = m.labels(v, w)[:S] / B; l = t.norm(dim=-1); x = m.text(texts(v, w, torch.arange(S).repeat(20), torch.Generator().manual_seed(1), share)) / B
                k = torch.cat([m.mine[None], m.gate]).exp() if "pick" in how else torch.cat([torch.ones(1, D), torch.sigmoid(m.gate)]); far = lambda z: 100 * (z.abs() > .9).float().mean().item()
                out.append([l.mean().item(), l.std().item(), l[n <= 1].mean().item(), l[n >= 4].mean().item(), far(t), x.norm(dim=-1).mean().item(), far(x), 100 * (k / k.sum(0)).max(0).values.mean().item()])
        y = torch.randint(0, S, (64,), generator=g); sim = near(m.text(texts(v, w, y, g, share)), m.labels(v, w)[:S]); pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    return out
if __name__ == "__main__":
    A = sys.argv[1:]; only = [a[5:].split(";") for a in A if a.startswith("only=")]; run = [a for a in A if "=" not in a] or ["geometry", *SHARE]
    if "geometry" in run: geometry()
    with Pool() as p:
        for how in (only[0] if only else ("average, own", "box, average", "box, own", "box, pick", "box, picky")) if "lengths" in run else ():
            R = p.map(look, [(how, SHARE["unequal"], s) for s in range(6)], 1)
            for j, k in enumerate(MARKS): print(f"{how:14}step {k:4} | " + " | ".join(f"{a} {st.mean(r[j][q] for r in R):.2f}" for q, a in enumerate(("label length", "spread", "0-1 groups", "4-5 groups", "% beyond .9", "text length", "% beyond .9", "biggest share of one gate, %"))), flush=True)
        for wd in [r for r in run if r in SHARE]:
            for how in only[0] if only else ("add", "add, unit", "average", "average, unit", "average, own", "average, band", "half", "half, unit", "half, own"):
                R = p.map(one, [(how, SHARE[wd], s) for s in range(10)], 1)
                print(f"{wd:8}{how:14}| " + " | ".join(f"{k} {st.mean(x):.0f} ({min(x):.0f}-{max(x):.0f})" for k, x in zip(("known", "known, 0-1 groups", "new", "length x100, 0-1 groups", "4-5 groups"), zip(*R))), flush=True)
