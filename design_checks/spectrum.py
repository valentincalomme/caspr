"""Design check: one feature on a spectrum, or separate features?

Five sentiment labels: -1, -0.5, 0, 0.5, 1. A text mixes positive and negative symbols in that proportion.
Training only uses three of them (-1, 0, 1). The labels -0.5 and 0.5 are new.
  names      every label has only its own value
  two        two features, positive and negative, each with a polarity from 0 to 1
  one        one feature, positive, with a polarity from -1 to 1 that multiplies the whole vector
  one half   the same, but the polarity only multiplies the value half and leaves the key half alone
Usage: python spectrum.py
"""
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1); D, P = 32, torch.tensor([-1., -.5, 0., .5, 1.]); H = D // 2; OLD = torch.tensor([0, 2, 4])
def texts(y, g, n=60):
    t = P[y][:, None]; u = torch.rand(len(y), n, generator=g); s = torch.randint(0, 10, (len(y), n), generator=g)
    return torch.where(u < .3 * (1 + t), s, torch.where(u < .6, 10 + s, 20 + s))
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; e = lambda *n: nn.Parameter(torch.randn(*n) * H ** -.5); s.key, s.val, s.names, s.X = e(H), e(2, H), e(5, H), e(30, D); s.g = nn.Parameter(torch.zeros(D)); s.read = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))
    def labels(s):
        k = s.key.expand(5, H); base = torch.cat([k, s.names if s.how == "names" else 0 * k], 1); g = torch.sigmoid(s.g); pos, neg = (torch.cat([s.key, v]) for v in s.val)
        f = {"names": lambda: 0, "two": lambda: P.clamp(min=0)[:, None] * pos + (-P).clamp(min=0)[:, None] * neg, "one": lambda: P[:, None] * pos, "one half": lambda: torch.cat([k, P[:, None] * s.val[0]], 1)}[s.how]()
        return F.normalize(base + g * f, dim=-1)
    def text(s, x): return F.normalize(s.read(s.X[x].mean(1) * x.shape[1] ** .5), dim=-1)
def one(how, n, seed, steps=800):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(how); Y = OLD.repeat_interleave(n); X = texts(Y, g); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05)
    for _ in range(steps):
        i = torch.randint(0, len(Y), (48,), generator=g); t = (Y[i] // 2)[:, None]; sim = m.text(X[i]) @ m.labels()[OLD].T; l = (sim - sim.gather(1, t) + .2).clamp(min=0).scatter(1, t, 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); y = torch.randint(0, 5, (5000,), generator=ge)
    with torch.no_grad(): p = (m.text(texts(y, ge)) @ m.labels().T).argmax(1)
    new = (y == 1) | (y == 3); return 100 * (p == y)[~new].float().mean().item(), 100 * (p == y)[new].float().mean().item(), (P[p] - P[y]).abs().mean().item()
if __name__ == "__main__":
    print("known: -1, 0, 1. new: -0.5, 0.5. five labels to choose from. mean of 10 seeds (lowest-highest)")
    for n in (3, 30, 300):
        for how in ("names", "two", "one", "one half"):
            R = [one(how, n, s) for s in range(10)]; k, w, d = zip(*R); print(f"{n:3} texts per label, {how:8} | known {st.mean(k):.0f} ({min(k):.0f}-{max(k):.0f}) | new {st.mean(w):.0f} ({min(w):.0f}-{max(w):.0f}) | average distance {st.mean(d):.2f}", flush=True)
