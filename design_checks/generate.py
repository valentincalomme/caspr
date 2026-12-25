"""Design check: how are characters produced?

Made-up translation. A text is a row of words from a lexicon of 40. Every word has TWO correct translations, and the
training texts use either one at random. Output characters are asked for with questions placed after the input.
  at once      one question per position, all answered together, questions can see each other
  one by one   each question also sees the characters produced before it
  rounds       all at once, then the least certain characters are asked again, seeing the others (10 rounds)
Score: share of output words that are one of the two correct translations of the word at that place.
For rounds, a second line gives as many rounds as there are characters.
Trained on texts of 1 to 6 words. Usage: python generate.py 3000 [single]
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F, statistics as st
from query import Att, ang, D
torch.set_num_threads(1); A, LEX, SP, END, HOLE = 20, 40, 20, 21, 22
def lexicon(seed):
    g = torch.Generator().manual_seed(seed); w = lambda: torch.randint(0, A, (int(torch.randint(3, 7, (1,), generator=g)),), generator=g).tolist(); return [(w(), (w(), w())) for _ in range(LEX)]
ONE = "single" in sys.argv        # control: every word has a single correct translation
def batch(B, g, lex, lo, hi):
    X, Y, W = [], [], []
    for _ in range(B):
        ws = torch.randint(0, LEX, (int(torch.randint(lo, hi + 1, (1,), generator=g)),), generator=g).tolist(); c = [0] * len(ws) if ONE else torch.randint(0, 2, (len(ws),), generator=g).tolist(); x, y = [], []
        for w, k in zip(ws, c): x += lex[w][0] + [SP]; y += lex[w][1][k] + [SP]
        X.append(x[:-1]); Y.append(y[:-1]); W.append(ws)
    n = max(map(len, X)); K = max(map(len, Y)) + 3; ln = torch.tensor([len(x) for x in X]); return torch.tensor([x + [SP] * (n - len(x)) for x in X]), torch.arange(n)[None] < ln[:, None], ln, torch.tensor([y + [END] * (K - len(y)) for y in Y]), W
class Model(nn.Module):
    def __init__(s):
        super().__init__(); s.E = nn.Embedding(23, D); s.T = nn.Parameter(torch.randn(D) * .1); s.enc = nn.ModuleList([Att(), Att()]); s.sa = nn.ModuleList([Att(), Att()]); s.ca = nn.ModuleList([Att(), Att()]); s.n = nn.LayerNorm(D)
    def read(s, x, keep): a = ang(torch.arange(x.shape[1]).float()[None].expand(x.shape), torch.arange(1, x.shape[1] + 1).float()[None].expand(x.shape)); h = s.E(x); m = keep[:, None, None]; [h := l(h, h, a, a, m) for l in s.enc]; return h, a, m
    def ask(s, mem, ln, seen, causal):                          # seen: B x K, the character each question sees (HOLE: nothing)
        h, a, m = mem; K = seen.shape[1]; p = (ln[:, None] + 1 + torch.arange(K)[None]).float(); q = ang(p, p + 1); z = s.T + s.E(seen); mask = torch.ones(K, K).bool().tril() if causal else None
        for sa, ca in zip(s.sa, s.ca): z = ca(sa(z, z, q, q, mask), h, q, a, m)
        return s.n(z) @ s.E.weight[:22].T
def shift(y): return torch.cat([torch.full((len(y), 1), HOLE), y[:, :-1]], 1)
def produce(m, how, x, keep, ln, K, R=10):
    mem = m.read(x, keep); B = len(x); y = torch.full((B, K), HOLE)
    if how == "at once": return m.ask(mem, ln, y, False).argmax(-1)
    if how == "one by one":
        for i in range(K): y[:, i] = m.ask(mem, ln, shift(y[:, :i + 1]), True)[:, i].argmax(-1)
        return y
    for r in range(R):
        c, v = m.ask(mem, ln, y, False).softmax(-1).max(-1); known = y != HOLE; v = torch.where(known, y, v); c = c if r == 0 else torch.where(known, conf, c); conf = c; n = int(K * (R - 1 - r) / R)
        if n == 0: return v
        y = v.clone(); y.scatter_(1, c.topk(n, largest=False)[1], HOLE)
def score(lex, W, Y):
    ok = tot = 0
    for ws, y in zip(W, Y.tolist()):
        y = y[:y.index(END)] if END in y else y; parts, cur = [], []
        for c in y + [SP]:
            if c == SP: parts.append(cur); cur = []
            else: cur.append(c)
        tot += len(ws); ok += sum(i < len(parts) and parts[i] in lex[w][1] for i, w in enumerate(ws))
    return 100 * ok / tot
def one(how, steps, seed):
    lex = lexicon(seed); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(); o = torch.optim.AdamW(m.parameters(), 1.5e-3); sch = torch.optim.lr_scheduler.OneCycleLR(o, 1.5e-3, total_steps=steps)
    for _ in range(steps):
        x, keep, ln, y, _w = batch(32, g, lex, 1, 6)
        if how == "one by one": seen = shift(y); w = torch.ones(y.shape)
        elif how == "at once": seen = torch.full(y.shape, HOLE); w = torch.ones(y.shape)
        else: hide = torch.rand(y.shape, generator=g) < torch.rand(len(y), 1, generator=g).clamp(min=.1); seen = torch.where(hide, HOLE, y); w = hide.float()
        l = (F.cross_entropy(m.ask(m.read(x, keep), ln, seen, how == "one by one").transpose(1, 2), y, reduction="none") * w).sum() / w.sum().clamp(min=1); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step(); sch.step()
    m.eval(); r, e = [], []
    with torch.no_grad():
        for n in (1, 3, 6, 9): x, keep, ln, y, W = batch(200, torch.Generator().manual_seed(99), lex, n, n); K = max(y.shape[1] + 6, 40); r.append(score(lex, W, produce(m, how, x, keep, ln, K))); e.append(score(lex, W, produce(m, how, x, keep, ln, K, K)) if how == "rounds" else 0)
    return r + e if how == "rounds" else r
if __name__ == "__main__":
    steps = int(sys.argv[1]); print("words translated correctly, mean of 3 seeds (lowest-highest)")
    show = lambda name, R: print(f"{name:14} | " + " | ".join(f"{n} words {st.mean(v):.0f} ({min(v):.0f}-{max(v):.0f})" for n, v in zip((1, 3, 6, 9), zip(*R))), flush=True)
    for how in ("at once", "one by one", "rounds"):
        R = [one(how, steps, s) for s in range(3)]; show(how, [r[:4] for r in R])
        if how == "rounds": show("  many rounds", [r[4:] for r in R])
