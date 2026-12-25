"""Design check: how does a role reach the merged vector?

Labels are pairs such as (source French, target Dutch): two features from the same set, told apart by role only.
The first half of a text shows symbols of the source, the second half symbols of the target.
A quarter of the pairs is never seen in training. Features are merged with a plain sum.

  ignored    the role is not used
  added      a role vector is added to the feature
  multiplied the feature is multiplied, number by number, with a role vector
  rotated    the feature is rotated by a learned angle per role
  gated      no change to the feature, but one learned gate per role
  wide gate  one learned gate per role for every number in the vector, between 0 and 1
  gated+rot  a gate per role, and the rotation
  matrix     the feature goes through one matrix per role, starting close to "no change"
Usage: python roles.py [option ...]
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(2)
D, N, SYM = 64, 8, 4
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; s.K = nn.Parameter(torch.randn(D) * D ** -.5); s.V = nn.Parameter(torch.randn(N, D) * D ** -.5)
        s.X = nn.Embedding(2 * N * SYM, D); s.read = nn.Sequential(nn.Linear(2 * D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        s.r = nn.Parameter(torch.randn(2, D) * D ** -.5 if how == "added" else 1 + .1 * torch.randn(2, D)); s.a = nn.Parameter(.1 * torch.randn(2, D // 2))
        s.G = nn.Parameter(torch.zeros(2))
        s.W = nn.Parameter(.1 * torch.randn(2, D))
        s.M = nn.Parameter(torch.eye(D).repeat(2, 1, 1) + .01 * torch.randn(2, D, D))
    def role(s, x, r):
        if s.how == "added": return x + s.r[r]
        if s.how == "multiplied": return x * s.r[r]
        if s.how == "gated": return x * torch.sigmoid(s.G[r])
        if s.how == "wide gate": return x * torch.sigmoid(s.W[r])
        if s.how in ("rotated", "gated+rot"): u, v = x.chunk(2, -1); c, t = s.a[r].cos(), s.a[r].sin(); x = torch.cat([u * c - v * t, u * t + v * c], -1); return x if s.how == "rotated" else x * torch.sigmoid(s.G[r])
        if s.how == "matrix": return x @ s.M[r]
        return x
    def labels(s, p):
        v = F.normalize(s.K + s.V, dim=-1); return F.normalize(s.K + s.role(v[p[:, 0]], 0) + s.role(v[p[:, 1]], 1), dim=-1)
    def text(s, x): e = s.X(x); h = x.shape[1] // 2; return F.normalize(s.read(torch.cat([e[:, :h].mean(1), e[:, h:].mean(1)], -1) * h ** .5), dim=-1)
def one(how, seed, steps=1500):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); m = Model(how)
    P = torch.tensor([(a, b) for a in range(N) for b in range(N) if a != b]); P = P[torch.randperm(len(P), generator=g)]; S = 42
    def texts(y, g):
        B = len(y); v = P[y].repeat_interleave(8, 1); sig = v * SYM + torch.randint(0, SYM, (B, 16), generator=g)
        return torch.where(torch.rand(B, 16, generator=g) < .6, sig, torch.randint(0, 2 * N * SYM, (B, 16), generator=g))
    o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); sim = m.text(texts(y, g)) @ m.labels(P[:S]).T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7)
    with torch.no_grad():
        def acc(lo, hi): y = torch.randint(lo, hi, (4000,), generator=ge); return 100 * ((m.text(texts(y, ge)) @ m.labels(P).T).argmax(1) == y).float().mean().item()
        return acc(0, S), acc(S, len(P))
if __name__ == "__main__":
    import sys
    print("mean of 5 seeds (lowest-highest). guessing: 1 in 56 = 2%")
    for how in sys.argv[1:] or ("ignored", "added", "gated", "wide gate", "multiplied", "rotated", "gated+rot", "matrix"):
        R = [one(how, s) for s in range(5)]; print(f"{how:10} | " + " | ".join(f"{k} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for k, v in zip(("seen pairs", "new pairs"), zip(*R))), flush=True)
