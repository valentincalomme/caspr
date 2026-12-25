"""Design check: can two things that are expected be combined without having been trained together?

Made-up languages. 40 concepts, 4 languages, a word per concept and language, and a plural ending per language.
The task token has up to two features: expects language, expects number. The input text has its language as a feature.
Trained: translate a word (language only), make a word plural or singular (number only).
  never     language and number are never asked together
  others    they are asked together, but never for the last language
Test: translate a singular word into the last language AND make it plural. Every single word was seen, the combination was not.
two steps: the same model, translating first and then making the result plural.
Characters are produced one by one. Usage: python combine.py 4000
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
from query import Att, ang, D
torch.set_num_threads(1); A, C, L, END, NO = 20, 40, 4, 20, 21; K, N = 8, 7
class Model(nn.Module):
    def __init__(s):
        super().__init__(); s.E = nn.Embedding(22, D); s.lang = nn.Embedding(L + 1, D); s.num = nn.Embedding(3, D); s.g = nn.Parameter(torch.zeros(3, D)); s.T = nn.Parameter(torch.randn(D) * .1); s.enc = nn.ModuleList([Att(), Att()]); s.sa = nn.ModuleList([Att(), Att()]); s.ca = nn.ModuleList([Att(), Att()]); s.n = nn.LayerNorm(D)
    def forward(s, x, src, tl, tn, seen):                      # tl = L and tn = 2 mean: nothing declared
        B = len(x); G = torch.sigmoid(s.g); keep = (x != END)[:, None, None]; p = torch.arange(N).float()[None].expand(B, N); a = ang(p, p + 1); h = s.E(x) + (G[0] * s.lang(src))[:, None]
        for l in s.enc: h = l(h, h, a, a, keep)
        t = F.layer_norm(s.T + G[1] * s.lang(tl) * (tl != L)[:, None] + G[2] * s.num(tn) * (tn != 2)[:, None], (D,))
        k = seen.shape[1]; q = (N + torch.arange(k)).float()[None].expand(B, k); q = ang(q, q + 1); z = t[:, None] + s.E(seen); mask = torch.ones(k, k).bool().tril()
        for sa, ca in zip(s.sa, s.ca): z = ca(sa(z, z, q, q, mask), h, q, a, keep)
        return s.n(z) @ s.E.weight[:21].T
def words(seed):
    g = torch.Generator().manual_seed(seed); r = lambda a, b: torch.randint(0, A, (int(torch.randint(a, b + 1, (1,), generator=g)),), generator=g).tolist(); stem = [[r(3, 5) for _ in range(L)] for _ in range(C)]; end = [r(2, 2) for _ in range(L)]
    W = torch.full((C, L, 2, K), END)
    for c in range(C):
        for l in range(L):
            for n in range(2): w = stem[c][l] + end[l] * n; W[c, l, n, :len(w)] = torch.tensor(w)
    return W
def say(m, x, src, tl, tn):
    y = torch.full((len(x), 1), NO)
    for _ in range(K): y = torch.cat([y, m(x, src, tl, tn, y)[:, -1:].argmax(-1)], 1)
    y = y[:, 1:]; return torch.where((y == END).cumsum(1) > 0, END, y)
def one(kind, steps, seed):
    W = words(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(); o = torch.optim.AdamW(m.parameters(), 1.5e-3); sch = torch.optim.lr_scheduler.OneCycleLR(o, 1.5e-3, total_steps=steps); B = 128; R = lambda n: torch.randint(0, n, (B,), generator=g)
    for _ in range(steps):
        c, src, n, tl, tn, k = R(C), R(L), R(2), R(L), R(2), R(2 if kind == "never" else 3)
        k = torch.where((k == 2) & (tl == L - 1), 0, k); dl, dn = k != 1, k != 0
        y = W[c, torch.where(dl, tl, src), torch.where(dn, tn, n)]; out = m(W[c, src, n][:, :N], src, torch.where(dl, tl, L), torch.where(dn, tn, 2), torch.cat([torch.full((B, 1), NO), y[:, :-1]], 1))
        l = F.cross_entropy(out.transpose(1, 2), y); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step(); sch.step()
    m.eval()
    with torch.no_grad():
        c, src = torch.meshgrid(torch.arange(C), torch.arange(L - 1), indexing="ij"); c, src = c.flatten(), src.flatten(); tl, one_ = torch.full_like(c, L - 1), torch.ones_like(c); x = W[c, src, 0][:, :N]; ok = lambda y, t: 100 * (y == t).all(1).float().mean().item()
        a = say(m, x, src, tl, one_ * 2); b = say(m, x, src, one_ * L, one_); both = say(m, x, src, tl, one_); two = say(m, a[:, :N], tl, one_ * L, one_)
        return ok(a, W[c, tl, 0]), ok(b, W[c, src, 1]), ok(both, W[c, tl, 1]), ok(two, W[c, tl, 1])
if __name__ == "__main__":
    steps = int(sys.argv[1]); print("whole words right, mean of 3 seeds (lowest-highest)")
    for kind in ("never", "others"):
        R = [one(kind, steps, s) for s in range(3)]; print(f"{kind:7} | " + " | ".join(f"{h} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for h, v in zip(("translate", "plural", "both at once", "two steps"), zip(*R))), flush=True)
