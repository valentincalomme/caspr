"""Design check: do words have to be declared as tokens to ask questions about them?

A text is eight words from a made-up lexicon of 60 words of 3 to 7 characters, with spaces in between.
Every word has a category. The questions are placed on a word:
  own       which category is this word?         (needs all its characters)
  next      which category is the next word?     (needs to find where the next word is)
  two       which category is the second word of this stretch?  (placed on two words together)
What the encoder gets:
  characters   only characters
  words        characters, plus a token for every word that says nothing except where the word is
  features     characters, plus word tokens that declare the category (control, the answer is given)
With "nospaces" the words follow each other directly, so characters alone don't show where a word ends.
Usage: python spans.py [nospaces] 50 100 300      (training steps)
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
from query import Att, ang, D
torch.set_num_threads(1); A, C, LEX, W, MAX = 20, 8, 60, 8, 7; SPACE, WORD = A + C, A + C + 1
def lexicon(seed):
    g = torch.Generator().manual_seed(seed); return torch.randint(0, A, (LEX, MAX), generator=g), torch.randint(3, MAX + 1, (LEX,), generator=g), torch.randint(0, C, (LEX,), generator=g)
def batch(B, g, lex, how, q=None):
    ch, ln, cat = lex; w = torch.randint(0, LEX, (B, W), generator=g); l = ln[w]; GAP = 0 if "nospaces" in sys.argv else 1; end = (l + GAP).cumsum(1) - GAP; start = end - l; j = torch.arange(MAX).expand(B, W, MAX)
    cs = start[..., None] + j; keep = [(j < l[..., None]).flatten(1), torch.full((B, W), GAP == 1)]; ids = [ch[w].flatten(1), torch.full((B, W), SPACE)]; s = [cs.flatten(1), end]; e = [cs.flatten(1) + 1, end + 1]; f = [torch.zeros(B, W * MAX + W).long() - 1]
    if how != "characters": ids.append(torch.full((B, W), WORD)); s.append(start); e.append(end); keep.append(torch.ones(B, W).bool()); f.append(cat[w] if how == "features" else torch.full((B, W), -1))
    k = torch.randint(0, 3, (B, W - 1), generator=g) if q is None else torch.full((B, W - 1), q); a, b = start[:, :-1], torch.where(k == 2, end[:, 1:], end[:, :-1]); y = torch.where(k == 0, cat[w[:, :-1]], cat[w[:, 1:]])
    c = lambda t: torch.cat(t, 1); return c(ids), c(f), c(s).float(), c(e).float(), c(keep), k, a.float(), b.float(), y
class Model(nn.Module):
    def __init__(s):
        super().__init__(); s.E = nn.Embedding(A + C + 2, D); s.T = nn.Embedding(3, D); s.enc = nn.ModuleList([Att(), Att()]); s.x = Att(); s.n = nn.LayerNorm(D)
    def forward(s, ids, f, a, b, keep, k, qa, qb):
        x = s.E(ids) + s.E(A + f.clamp(min=0)) * (f >= 0)[..., None]; p = ang(a, b); m = keep[:, None, None]
        for l in s.enc: x = l(x, x, p, p, m)
        return s.n(s.x(s.T(k), x, ang(qa, qb), p, m)) @ s.E.weight[A:A + C].T
def one(how, steps, seed):
    lex = lexicon(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(); o = torch.optim.AdamW(m.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps)
    for _ in range(steps):
        *x, y = batch(32, g, lex, how); l = F.cross_entropy(m(*x).flatten(0, 1), y.flatten()); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step(); sch.step()
    with torch.no_grad(): return [100 * (m(*x).argmax(-1) == y).float().mean().item() for q in range(3) for *x, y in [batch(500, torch.Generator().manual_seed(99), lex, how, q)]]
if __name__ == "__main__":
    print("accuracy, mean of 3 seeds (lowest-highest), guessing 12.5%")
    for steps in map(int, [a for a in sys.argv[1:] if a != "nospaces"] or (50, 100, 300)):
        for how in ("characters", "words", "features"):
            if how == "features" and steps > 300: continue
            R = [one(how, steps, s) for s in range(3)]; print(f"{steps} steps {how:10} | " + " | ".join(f"{n} {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for n, v in zip(("own", "next", "two"), zip(*R))), flush=True)
