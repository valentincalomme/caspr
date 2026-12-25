"""Design check: is "not" needed in a question, and how should it be expressed?

Twenty labels. A text shows equally strong evidence for the right label X and for a wrong one, Z.
The task token carries hints as features (role: expects), and the model has to use them:
  none         no hint. Best possible: 50%
  X or Y       two positive hints, Y is a random other label
  not Z        one negative hint
  both         X or Y, and not Z
  all but Z    nineteen positive hints, one for every label except Z

Ways to express "not":
  ignored      negative hints are left out
  minus        the feature is subtracted (polarity -1), same role, same gates
  role         a role of its own (expects_not) with its own gates per number, between 0 and 1
  rotated      a role of its own that rotates the feature by learned angles (a rotation of 180 degrees is a minus)
  mark         minus, plus one learned vector that says "something is excluded here"
Labels 15 to 19 do appear as Z in training texts, but are never named in a negative hint. Then the hint excludes
some other label and doesn't help. In the test they are excluded for the first time ("new").
"removed": no hint, but Z is taken out of the list of possible answers.
Usage: python negation.py [option ...]
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1)
D, N, SYM, OLD = 64, 20, 4, 15; H = ("none", "X or Y", "not Z", "both", "all but Z")
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; e = lambda *n: nn.Parameter(torch.randn(*n, D) * D ** -.5)
        s.L, s.X, s.t, s.R, s.m = e(N), e(N * SYM), e(1), e(2), e(1); s.g = nn.Linear(D, D); nn.init.zeros_(s.g.weight); nn.init.zeros_(s.g.bias)
        s.a = nn.Parameter(torch.randn(D // 2) * .5); s.read = nn.Sequential(nn.Linear(2 * D, 4 * D), nn.GELU(), nn.Linear(4 * D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(s, x, pos, neg):
        lab = F.normalize(s.L, dim=-1); g = torch.sigmoid(s.g(s.R)); avg = lambda w: (w @ lab) / w.sum(1, keepdim=True).clamp(min=1); has = (neg.sum(1, keepdim=True) > 0).float()
        if s.how in ("minus", "mark"): h = g[0] * ((pos - neg) @ lab) / (pos + neg).sum(1, keepdim=True).clamp(min=1) + (has * s.m if s.how == "mark" else 0)
        else:
            n = avg(neg)
            if s.how == "rotated": u, v = n.chunk(2, -1); c, q = s.a.cos(), s.a.sin(); n = torch.cat([u * c - v * q, u * q + v * c], -1)
            h = g[0] * avg(pos) + (0 if s.how == "ignored" else g[1] * n)
        q = F.normalize(s.t + h, dim=-1); return F.normalize(s.read(torch.cat([s.X[x].mean(1) * x.shape[1] ** .5, q * 2], -1)), dim=-1) @ lab.T
def batch(B, g, hint=None, zs=(0, N)):
    y = torch.randint(0, N, (B,), generator=g); z = torch.randint(*zs, (B,), generator=g); z = torch.where(z == y, zs[0] + (z - zs[0] + 1) % (zs[1] - zs[0]), z); o = torch.randint(0, N, (B,), generator=g)
    o = torch.where((o == z) | (o == y), (z + 1) % N, o); src = torch.rand(B, 24, generator=g); s = torch.randint(0, SYM, (B, 24), generator=g)
    x = torch.where(src < .35, y[:, None] * SYM + s, torch.where(src < .7, z[:, None] * SYM + s, torch.randint(0, N * SYM, (B, 24), generator=g)))
    text_z = z
    if hint is None: w = torch.randint(0, OLD, (B,), generator=g); w = torch.where(w == y, (w + 1) % OLD, w); z = torch.where(z >= OLD, w, z)
    k = torch.randint(0, 5, (B,), generator=g) if hint is None else torch.full((B,), hint); one = lambda i: F.one_hot(i, N).float(); on = lambda *a: sum((k == i).float() for i in a)[:, None]
    return x, on(1, 3) * (one(y) + one(o)).clamp(max=1) + on(4) * (1 - one(z)), on(2, 3) * one(z), text_z, y
def run(how, seed, steps=4000):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(how); o = torch.optim.AdamW(m.parameters(), 1e-3)
    for _ in range(steps):
        *a, _, y = batch(128, g); s = m(*a); l = (s - s.gather(1, y[:, None]) + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); r = []
    with torch.no_grad():
        for h, zs in [(0, (0, OLD)), (1, (0, OLD)), (2, (0, OLD)), (3, (0, OLD)), (4, (0, OLD)), (2, (OLD, N)), (4, (OLD, N))]: *a, z, y = batch(4000, ge, h, zs); r.append(100 * (m(*a).argmax(1) == y).float().mean().item())
        *a, z, y = batch(4000, ge, 0); r.append(100 * (m(*a).scatter(1, z[:, None], -9).argmax(1) == y).float().mean().item())
    return r
if __name__ == "__main__":
    import sys
    print("accuracy, mean of 5 seeds (lowest-highest)")
    for how in sys.argv[1:] or ("ignored", "minus", "role", "rotated", "mark"):
        R = [run(how, s) for s in range(5)]; print(f"{how:8}| " + " | ".join(f"{n} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for n, v in zip((*H, "not Z, new", "all but Z, new", "removed"), zip(*R))), flush=True)
