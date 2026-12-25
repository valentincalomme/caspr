"""Design check: how many levels of features?

Features are tokens with features of their own: a language has a family, the family is part_of a branch and has a sound type.
Languages of the same family are also similar_to each other, so the graph has loops.
Eight new languages belong to four NEW families. Nothing is known about a new family except its own features.

Every token starts as its plain identity (level 0). At each level, every token is merged again from its identity and
the vectors that its neighbors had one level earlier. The same roles and gates are used at every level.
Usage: python depth.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1)
D, S, NEW, SYM = 64, 48, 8, 3; L = S + NEW
B0, T0, F0, R0 = L, L + 4, L + 8, L + 24; N = L + 28       # nodes: languages, 4 branches, 4 sound types, 16 families, 4 scripts
def world(seed):
    g = torch.Generator().manual_seed(seed)
    while True:
        p = torch.randperm(16, generator=g); new = p[12:]
        if len(set((new // 4).tolist())) > 1 and all(len(set((p[:12] // 4).tolist())) == 4 and len(set((p[:12] % 4).tolist())) == 4 for _ in [0]): break
    fam = torch.cat([p[:12].repeat(4), new.repeat_interleave(2)]); scr = torch.randint(0, 4, (L,), generator=g)
    for i in range(S, L, 2): scr[i:i + 2] = torch.randperm(4, generator=g)[:2]
    E = []                                                  # edges: from, to, kind, share. kinds: has family, has script, similar_to, part_of branch, has type
    for l in range(L):
        E += [(l, F0 + int(fam[l]), 0, 1.), (l, R0 + int(scr[l]), 1, 1.)]; near = [x for x in range(L) if fam[x] == fam[l] and x != l and (x < S or l >= S)][:2]
        E += [(l, x, 2, 1 / len(near)) for x in near]
    for f in range(16): E += [(F0 + f, B0 + f // 4, 3, 1.), (F0 + f, T0 + f % 4, 4, 1.)]
    a, b, k, w = zip(*E); return fam, scr, new, (torch.tensor(a), torch.tensor(b), torch.tensor(k), torch.tensor(w)), g
def texts(fam, scr, y, g, n=32):
    B = len(y); src = torch.multinomial(torch.tensor([.15, .15, .15, .1, .1, .35]), B * n, True, generator=g).view(B, n); f = fam[y][:, None]
    node = torch.stack([(B0 + f // 4), (T0 + f % 4), (R0 + scr[y][:, None]), (F0 + f), y[:, None]], 1).squeeze(-1).gather(1, src.clamp(max=4)); s = torch.randint(0, SYM, (B, n), generator=g)
    return torch.where(src < 5, node * SYM + s, torch.randint(0, N * SYM, (B, n), generator=g))
def one(depth, seed, steps=2000):
    fam, scr, new, (a, b, k, w), g = world(seed); torch.manual_seed(seed); e = lambda n: nn.Parameter(torch.randn(n, D) * D ** -.5); K, V, X = e(5), e(N), e(N * SYM)
    kid = torch.tensor([0] * L + [1] * 4 + [2] * 4 + [3] * 16 + [4] * 4); ang, gate = nn.Parameter(.1 * torch.randn(2, D // 2)), nn.Parameter(torch.zeros(5)); read = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    role = torch.tensor([0, 0, -1, 1, 0])[k]                # has, part_of. similar_to is not rotated
    def labels(own):
        i = K[kid] + V * own[:, None]; h = F.normalize(i, dim=-1); th = torch.where(role[:, None] >= 0, ang[role.clamp(min=0)], torch.zeros(1)); c, s = th.cos(), th.sin(); m = (w * torch.sigmoid(gate)[k])[:, None]
        for _ in range(depth): u, v = h[b].chunk(2, -1); h = F.normalize(i.index_add(0, a, m * torch.cat([u * c - v * s, u * s + v * c], -1)), dim=-1)
        return h
    text = lambda x: F.normalize(read(X[x].mean(1) * x.shape[1] ** .5), dim=-1); o = torch.optim.AdamW([K, V, X, ang, gate, *read.parameters()], 2e-3)
    known = torch.ones(N); known[S:L] = 0; known[F0 + new] = 0
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); hide = torch.rand(N, generator=g) < .3; sim = text(texts(fam, scr, y, g)) @ labels(known * (~hide).float())[:S].T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7)
    with torch.no_grad():
        T = labels(known)[:L]
        def acc(lo, hi): y = torch.randint(lo, hi, (4000,), generator=ge); return 100 * ((text(texts(fam, scr, y, ge)) @ T.T).argmax(1) == y).float().mean().item()
        c = (T[:S] @ T[:S].T); return acc(0, S), acc(S, L), ((c.sum() - S) / (S * S - S)).item() * 100
if __name__ == "__main__":
    print("mean of 5 seeds (lowest-highest). guessing: 1 in 56 = 2%")
    for d in (0, 1, 2, 3, 4, 6):
        R = [one(d, s) for s in range(5)]; print(f"levels {d} | " + " | ".join(f"{n} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for n, v in zip(("known", "new, in a new family", "average similarity x100"), zip(*R))), flush=True)
