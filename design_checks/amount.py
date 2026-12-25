"""Design check: do features matter less when there is more training data?

The made-up "languages" of fusion.py: 30 known labels, three features each. Now with a fixed number of training
texts per label instead of an endless supply. Two versions of the same model: with features, and key + value only.
Usage: python amount.py
"""
import torch, torch.nn.functional as F, statistics as st
from fusion import Model, world, texts
def one(use, n, seed, steps=800, S=30):
    feat, g = world(seed); torch.manual_seed(seed); m = Model("sum" if use else "none", len(feat)); Y = torch.arange(S).repeat_interleave(n); X = texts(feat, Y, g)
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05)
    for _ in range(steps):
        i = torch.randint(0, len(Y), (64,), generator=g); own = (torch.rand(S, generator=g) >= (.3 if use else 0)).float(); sim = m.text(X[i]) @ m.labels(feat[:S], own).T; pos = sim.gather(1, Y[i, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, Y[i, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); y = torch.randint(0, S, (4000,), generator=ge)
    with torch.no_grad(): return 100 * ((m.text(texts(feat, y, ge)) @ m.labels(feat[:S], torch.ones(S)).T).argmax(1) == y).float().mean().item()
if __name__ == "__main__":
    print("accuracy on known labels, mean of 5 seeds (lowest-highest). guessing 3%")
    for n in (1, 3, 10, 30, 100, 300, 1000):
        R = [[one(u, n, s) for s in range(5)] for u in (True, False)]; print(f"{n:4} texts per label | " + " | ".join(f"{k} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for k, v in zip(("with features", "without"), R)), flush=True)
