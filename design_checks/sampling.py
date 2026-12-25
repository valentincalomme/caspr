"""Design check: does adaptive mixing of tasks speed up training, and does it hurt any task?

Twelve made-up tasks share one small network. A task is a token added to the input. Every task asks for one of four labels.
  6 easy   the label depends on two inputs in a simple way
  4 hard   the label depends on a combination of inputs that only works together (parity of three)
  2 noisy  80% of the labels are random, so they can never be solved well
After every 50 steps the same 64 held-out texts per task go through the model. How often a task is drawn depends on:
  equal       every task equally often
  movement    how much the projections of those texts moved since the last look (tasks that stand still are drawn less)
  sharp       the same, but squared twice, so that differences between tasks count more
  flips       how many of those texts got another answer than at the last look
  error       how many of those texts are answered wrongly
  both        movement times error
Every adaptive version gives each task at least a third of an equal share.
Reported: steps until the easy and the hard tasks reach 90% on average, and the accuracy at the end.
Usage: python sampling.py 6000
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F, statistics as st
torch.set_num_threads(1); T, D, H = 12, 24, 128; KIND = ["easy"] * 6 + ["hard"] * 4 + ["noisy"] * 2
def rules(g): return [torch.randperm(D, generator=g)[:6].tolist() for _ in range(T)]
def data(t, n, R, g, clean=False):
    x = torch.randint(0, 2, (n, D), generator=g).float() * 2 - 1; a, b, c, d, e, f = R[t]; y = (x[:, a] > 0).long() * 2 + (x[:, b] > 0).long() if KIND[t] != "hard" else (x[:, a] * x[:, b] * x[:, c] > 0).long() * 2 + (x[:, d] * x[:, e] * x[:, f] > 0).long()
    if KIND[t] == "noisy" and not clean: y = torch.where(torch.rand(n, generator=g) < .8, torch.randint(0, 4, (n,), generator=g), y)
    return x, y
class Net(nn.Module):
    def __init__(s): super().__init__(); s.i = nn.Linear(D, H); s.t = nn.Embedding(T, H); s.a = nn.Linear(H, H); s.b = nn.Linear(H, H); s.o = nn.Linear(H, 32); s.L = nn.Parameter(torch.randn(T, 4, 32) * .3)
    def forward(s, x, t): h = s.i(x) * (1 + s.t(t)); h = F.gelu(s.a(F.gelu(h))) + h; h = F.gelu(s.b(h)) + h; return F.normalize(s.o(h), dim=-1)
    def score(s, z, t): return 10 * torch.einsum("nd,nkd->nk", z, F.normalize(s.L[t], dim=-1))
def one(how, steps, seed):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); R = rules(g); m = Net(); o = torch.optim.AdamW(m.parameters(), 1e-3); B = 48
    P = [data(t, 64, R, g) for t in range(T)]; E = [data(t, 400, R, g, True) for t in range(T)]; px, py = torch.stack([p[0] for p in P]), torch.stack([p[1] for p in P]); ex, ey = torch.stack([e[0] for e in E]), torch.stack([e[1] for e in E])
    tid = lambda n: torch.arange(T).repeat_interleave(n); p = torch.ones(T) / T; old = None; fl = torch.ones(T); mv = torch.ones(T); er = torch.ones(T); reach = {"easy": None, "hard": None}; share = torch.zeros(T)
    for s in range(steps):
        t = torch.multinomial(p, B, True, generator=g); share += torch.bincount(t, minlength=T); X, Y = zip(*[data(i, int(n), R, g) for i, n in enumerate(torch.bincount(t, minlength=T)) if n]); tt = torch.sort(t)[0]
        l = F.cross_entropy(m.score(m(torch.cat(X), tt), tt), torch.cat(Y)); o.zero_grad(); l.backward(); o.step()
        if (s + 1) % 50 == 0:
            with torch.no_grad():
                z = m(px.view(-1, D), tid(64)); pr = m.score(z, tid(64)).argmax(-1); e = (pr != py.view(-1)).float().view(T, 64).mean(1); z = z.view(T, 64, -1)
                if old is not None: fl = .5 * fl + .5 * (pr != opr).float().view(T, 64).mean(1); mv = .5 * mv + .5 * (1 - (z * old).sum(-1)).mean(1).sqrt()
                er = .5 * er + .5 * e; old, opr = z, pr; w = {"equal": torch.ones(T), "movement": mv, "sharp": mv ** 4, "flips": fl, "error": er, "both": mv * er}[how] + 1e-6; p = w / w.sum() if how == "equal" else (1 / 3) / T + (2 / 3) * w / w.sum()
                acc = (m.score(m(ex.view(-1, D), tid(400)), tid(400)).argmax(-1) == ey.view(-1)).float().view(T, 400).mean(1)
                for k in reach:
                    if reach[k] is None and acc[[i for i in range(T) if KIND[i] == k]].mean() >= .9: reach[k] = s + 1
    sel = lambda v, k: 100 * v[[i for i in range(T) if KIND[i] == k]].mean().item(); return reach, {k: sel(acc, k) for k in ("easy", "hard", "noisy")}, {k: sel(share / share.sum(), k) * KIND.count(k) for k in ("easy", "hard", "noisy")}
if __name__ == "__main__":
    steps = int(sys.argv[1])
    for how in sys.argv[2:] or ("equal", "movement", "sharp", "flips", "error", "both"):
        r = [one(how, steps, s) for s in range(5)]; f = lambda k: [x[0][k] or steps for x in r]
        print(f"{how:9} steps to 90%: easy {st.mean(f('easy')):.0f} ({min(f('easy'))}-{max(f('easy'))}), hard {st.mean(f('hard')):.0f} ({min(f('hard'))}-{max(f('hard'))}), not reached {sum(x[0]['hard'] is None for x in r)}/5 | end: " + ", ".join(f"{k} {st.mean(x[1][k] for x in r):.0f} ({min(x[1][k] for x in r):.0f}-{max(x[1][k] for x in r):.0f})" for k in ("easy", "hard", "noisy")) + " | share: " + ", ".join(f"{k} {st.mean(x[2][k] for x in r):.0f}%" for k in ("easy", "hard", "noisy")), flush=True)
