"""Design check: dropping whole groups of features at random during training.

The made-up "languages" of groups.py with the number gate and no rotation. Two ways to make training more varied:
  drop   every step, each group of each label is left out with this chance
  hide   every step, the label's own value is left out with this chance
Tested with complete features, and with features missing.
Usage: python dropout.py [equal|unequal] [hide,drop ...]
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
world_name = sys.argv[1] if len(sys.argv) > 1 else "equal"
PAIRS = [tuple(map(float, a.split(","))) for a in sys.argv[2:]] or [(h, d) for h in (0, .3, .5) for d in (0, .1, .3, .5)]
sys.argv = [sys.argv[0], "norotation=1"]
import torch, statistics as st
from groups import Model, world, texts, SHARE, S, NEW, G
torch.set_num_threads(1); L = S + NEW
def one(drop, hide, share, seed, steps=1500):
    v, w, g = world(seed); torch.manual_seed(seed); m = Model("gate: wide"); o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        y = torch.randint(0, S, (64,), generator=g); keep = (torch.rand(S, G, 1, generator=g) >= drop).float(); own = (torch.rand(S, generator=g) >= hide).float()
        sim = m.text(texts(v, w, y, g, share)) @ m.labels(v[:S], w[:S] * keep, own).T; pos = sim.gather(1, y[:, None])
        l = (sim - pos + .2).clamp(min=0).scatter(1, y[:, None], 0).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    ge = torch.Generator().manual_seed(7); own = torch.ones(L); own[S:] = 0; order = torch.rand(L, G, generator=ge).argsort(1).argsort(1)[..., None]; r = []
    with torch.no_grad():
        for lo, hi, k in [(0, S, 5), (0, S, 3), (0, S, 0), (S, L, 5), (S, L, 4), (S, L, 3)]:       # k: number of groups that are declared
            y = torch.randint(lo, hi, (4000,), generator=ge); T = m.labels(v, w * (order < k).float(), own); r.append(100 * ((m.text(texts(v, w, y, ge, share)) @ T.T).argmax(1) == y).float().mean().item())
    return r
if __name__ == "__main__":
    print(world_name, "mean of 5 seeds (lowest-highest)")
    for hide, drop in PAIRS:
        R = [one(drop, hide, SHARE[world_name], s) for s in range(5)]
        print(f"hide {hide} drop {drop} | " + " | ".join(f"{n} {st.mean(x):.0f} ({min(x):.0f}-{max(x):.0f})" for n, x in zip(("known", "known, 2 missing", "known, none", "new", "new, 1 missing", "new, 2 missing"), zip(*R))), flush=True)
