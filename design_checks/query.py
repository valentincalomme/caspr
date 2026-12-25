"""Design check: how do the task and the anchor combine into a query?

Made-up text with characters, phrases and segments. The encoder runs once and never sees the question.
Questions are asked about an anchor (a character, phrase or segment).

  add        query = task + encoded anchor,           cross-attention without positions
  concat     query = linear(task ; encoded anchor),   cross-attention without positions
  place      query = task, placed at the anchor's start and end (rotary cross-attention)
  both       query = linear(task ; encoded anchor), placed at the anchor's start and end
  task only  query = task, no anchor at all (control)
Usage: python query.py place 400 150   (option, training steps, steps for the new question)
"""
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
A, LB = 20, 8                       # characters, labels per kind
QS = ["phrase", "segment", "after", "first", "last", "before"]   # "before" is held out, learned later
D, H = 96, 4

def batch(B, L, g, qs, free=False, nq=16):
    NP, NS = 5, 3
    C = torch.randint(0, A, (B, L), generator=g)
    slot = L // NP
    ln = torch.randint(1, slot, (B, NP), generator=g)
    ps = torch.arange(NP) * slot + (torch.rand(B, NP, generator=g) * (slot - ln + 1)).long(); pe = ps + ln
    cuts = torch.stack([torch.randperm(L - 1, generator=g)[:NS - 1].sort().values + 1 for _ in range(B)])
    ss = torch.cat([torch.zeros(B, 1).long(), cuts], 1); se = torch.cat([cuts, torch.full((B, 1), L)], 1)
    pl = torch.randint(0, LB, (B, NP), generator=g); sl = torch.randint(0, LB, (B, NS), generator=g)
    pos = torch.arange(L).expand(B, L)
    st = torch.cat([pos, ps, ss], 1); en = torch.cat([pos + 1, pe, se], 1)
    ids = torch.cat([C, A + pl, A + LB + sl], 1)
    # anchors: characters, phrases and segments equally often
    kind = torch.randint(0, 3, (B, nq), generator=g); r = torch.rand(B, nq, generator=g)
    an = torch.where(kind == 0, (r * L).long(), torch.where(kind == 1, L + (r * NP).long(), L + NP + (r * NS).long()))
    qa, qb = st.gather(1, an), en.gather(1, an)
    if free:                        # intervals that no token in the input has declared
        qa = torch.randint(0, L - 8, (B, nq), generator=g); qb = qa + torch.randint(2, 8, (B, nq), generator=g)
    q = torch.tensor(qs)[torch.randint(0, len(qs), (B, nq), generator=g)]
    def inside(s, e, lab, off):
        m = (qa[..., None] >= s[:, None]) & (qa[..., None] < e[:, None])
        return torch.where(m.any(2), off + lab.gather(1, m.float().argmax(2)), -100)
    ch = lambda i: torch.where((i >= 0) & (i < L), C.gather(1, i.clamp(0, L - 1)), -100)
    ys = torch.stack([inside(ps, pe, pl, A), inside(ss, se, sl, A + LB), ch(qb), ch(qa), ch(qb - 1), ch(qa - 1)], 2)
    return ids, st.float(), en.float(), q, an, qa.float(), qb.float(), ys.gather(2, q[..., None]).squeeze(2)

def ang(s, e):
    k = D // H // 4; w = 10000.0 ** (-torch.arange(k) / k)
    return torch.cat([s[..., None] * w, e[..., None] * w], -1)
def rot(x, a):
    a = a[:, None]; u, v = x.chunk(2, -1)
    return torch.cat([u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()], -1)
class Att(nn.Module):
    def __init__(s):
        super().__init__(); s.q = nn.Linear(D, D); s.kv = nn.Linear(D, 2 * D); s.o = nn.Linear(D, D)
        s.a, s.c, s.b = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        s.f = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(s, x, m, ax=None, am=None, mask=None):
        sp = lambda t: t.view(t.shape[0], t.shape[1], H, -1).transpose(1, 2)
        q = sp(s.q(s.a(x))); k, v = map(sp, s.kv(s.c(m)).chunk(2, -1))
        if ax is not None: q, k = rot(q, ax), rot(k, am)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2)); return x + s.f(s.b(x))
class Model(nn.Module):
    def __init__(s, how):
        super().__init__(); s.how = how; s.E = nn.Embedding(A + 2 * LB, D); s.T = nn.Embedding(len(QS), D)
        s.enc = nn.ModuleList([Att(), Att()]); s.mix = nn.Linear(2 * D, D); s.x = Att(); s.n = nn.LayerNorm(D)
    def forward(s, ids, st, en, q, an, qa, qb):
        x = s.E(ids); a = ang(st, en)
        for l in s.enc: x = l(x, x, a, a)
        t = s.T(q); anc = x.gather(1, an[..., None].expand(-1, -1, D))
        z = {"add": t + anc, "place": t, "task only": t}.get(s.how)
        if z is None: z = s.mix(torch.cat([t, anc], -1))
        p = (ang(qa, qb), a) if s.how in ("place", "both") else (None, None)
        return s.n(s.x(z, x, *p)) @ s.E.weight.T       # compared with the same symbols as the input uses
def run(m, steps, qs, g, params, L=60):
    o = torch.optim.AdamW(params, 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps)
    for _ in range(steps):
        *x, y = batch(48, L, g, qs); l = F.cross_entropy(m(*x).flatten(0, 1), y.flatten(), ignore_index=-100)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); o.step(); sch.step()
@torch.no_grad()
def test(m, q, L=60, free=False):
    *x, y = batch(300, L, torch.Generator().manual_seed(99), [q], free); return round(((m(*x).argmax(-1) == y)[y >= 0]).float().mean().item() * 100, 1)
if __name__ == "__main__":
    how, steps, later = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for seed in (0, 1):
        t0 = time.time(); torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Model(how)
        run(m, steps, [0, 1, 2, 3, 4], g, m.parameters())
        old = [test(m, i) for i in range(5)]
        fr = [test(m, i, free=True) for i in (0, 1, 2, 3, 4)] if how == "place" else None
        long = [test(m, i, 100) for i in range(5)]
        # later: a new question. The encoder stays frozen, only the new task token is trained.
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        for p in m.parameters(): p.requires_grad_(False)
        m.T.weight.requires_grad_(True); run(m, later, [5], g, [m.T.weight]); tok = test(m, 5)
        m.load_state_dict(sd)
        for p in list(m.x.parameters()) + list(m.mix.parameters()): p.requires_grad_(True)
        run(m, later, [5], g, [m.T.weight, *m.x.parameters(), *m.mix.parameters()]); prj = test(m, 5)
        print(f"{how:9} seed {seed} steps {steps} {dict(zip(QS, old))} len100 {long} free {fr} | before: token only {tok}, token+projection {prj} | {time.time()-t0:.0f}s", flush=True)
