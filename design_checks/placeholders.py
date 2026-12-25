"""Design check: how long should a placeholder be?

A text is a row of six items: filler words, and slots that hold a word of some category (a name, a city, ...).
Half of the items follow each other without a space.
Training on templates: slots are placeholders, one token without characters, and the questions are
"which category is the slot before / after this one?". Training on real text: other questions only.
The test asks the before / after questions about real text, with words of 2 to 12 characters.

  zero      start = end
  one       every placeholder is 1 long
  average   every placeholder is 7 long, the average word
  sampled   a new length each time, drawn from the lengths of real words
  real      control: before / after questions trained on real text directly
Usage: python placeholders.py 500 [length ...]
"""
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
from query import Att, ang, D
torch.set_num_threads(2)
A, C, I, MAX = 20, 8, 6, 12            # characters, categories, items per text, longest word
SPACE, WORD, HOLD = A + C, A + C + 1, A + C + 2
Q = dict(before=0, after=1, own=2, first=3)

def batch(B, g, kind, qs, lens=(2, 12), sep=.5):
    slot = torch.rand(B, I, generator=g) < .7; cat = torch.randint(0, C, (B, I), generator=g)
    real = torch.randint(lens[0], lens[1] + 1, (B, I), generator=g); ln = real.clone(); tmpl = kind != "real"
    if tmpl:
        p = dict(zero=torch.zeros_like(real), one=torch.ones_like(real), average=torch.full_like(real, 7), sampled=real)[kind]; ln = torch.where(slot, p, real)
    sp = (torch.rand(B, I, generator=g) < sep).long(); end = (ln + sp).cumsum(1) - sp; start = end - ln
    ch = torch.randint(0, A, (B, I, MAX), generator=g); j = torch.arange(MAX).expand(B, I, MAX)
    has = j < ln[..., None]
    if tmpl: has = has & ~slot[..., None]
    cs = start[..., None] + j
    ids = torch.cat([ch.flatten(1), torch.full((B, I), SPACE), torch.where(slot & torch.tensor(tmpl), HOLD, WORD)], 1)
    st = torch.cat([cs.flatten(1), end, start], 1).float(); en = torch.cat([cs.flatten(1) + 1, end + 1, end], 1).float()
    feat = torch.cat([torch.full((B, I * MAX + I), -1), torch.where(slot, cat, -1)], 1)
    keep = torch.cat([has.flatten(1), sp.bool(), torch.ones(B, I).bool()], 1)
    q = torch.tensor(qs)[torch.randint(0, len(qs), (B, I), generator=g)]
    prev, nxt = torch.full((B, I), -100), torch.full((B, I), -100); last = torch.full((B,), -100)
    for i in range(I): prev[:, i] = last; last = torch.where(slot[:, i], A + cat[:, i], last)
    last = torch.full((B,), -100)
    for i in reversed(range(I)): nxt[:, i] = last; last = torch.where(slot[:, i], A + cat[:, i], last)
    y = torch.stack([prev, nxt, A + cat, torch.where(has[..., 0], ch[..., 0], -100)], 2).gather(2, q[..., None]).squeeze(2)
    return ids, feat, st, en, keep, q, start.float(), end.float(), torch.where(slot | (q == 3), y, -100)
class Model(nn.Module):
    def __init__(s):
        super().__init__(); s.E = nn.Embedding(A + C + 3, D); s.T = nn.Embedding(4, D); s.enc = nn.ModuleList([Att(), Att()]); s.x = Att(); s.n = nn.LayerNorm(D)
    def forward(s, ids, feat, st, en, keep, q, qa, qb):
        x = s.E(ids) + s.E(A + feat.clamp(min=0)) * (feat >= 0)[..., None]; a = ang(st, en); m = keep[:, None, None]
        for l in s.enc: x = l(x, x, a, a, m)
        return s.n(s.x(s.T(q), x, ang(qa, qb), a, m)) @ s.E.weight[:A + C].T
@torch.no_grad()
def test(m, kind, **k):
    *x, y = batch(1500, torch.Generator().manual_seed(99), kind, [0, 1], **k); return round(((m(*x).argmax(-1) == y)[y >= 0]).float().mean().item() * 100, 1)
if __name__ == "__main__":
    steps = int(sys.argv[1]); print("accuracy on before / after questions, guessing 12.5%")
    for kind in sys.argv[2:] or ("zero", "one", "average", "sampled", "real"):
        for seed in range(3):
            t = time.time(); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model()
            o = torch.optim.AdamW(m.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps)
            for _ in range(steps):
                l = 0
                for k, qs in ((kind, [0, 1, 2]), ("real", [2, 3])):
                    *x, y = batch(32, g, k, qs); l = l + F.cross_entropy(m(*x).flatten(0, 1), y.flatten(), ignore_index=-100)
                o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step(); sch.step()
            print(f"{kind:8} seed {seed} | templates {test(m, kind)}, with spaces {test(m, kind, sep=1.)} | real text {test(m, 'real')}, with spaces {test(m, 'real', sep=1.)}, short words {test(m, 'real', lens=(2, 4))}, long words {test(m, 'real', lens=(10, 12))} | {time.time()-t:.0f}s", flush=True)
