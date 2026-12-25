"""CASPr pilot: can a small character model, trained from scratch, learn NLI on SICK? And how fast is this machine?

One file on purpose. It is meant to be thrown away once the real code exists.

What it has of CASPr: characters and segments as key:value tokens (half key, half value), a start and an end per token
(rotary attention), an encoder that never sees the task, a task token placed on the whole input, and the nearest label
wins (margin loss). What it doesn't have yet: features and the merge.

  python pilot.py                        one run, about 1M parameters, English
  python pilot.py --speed                only measure speed and memory for a few sizes (a few minutes)
  python pilot.py --lang nl              Dutch, the same sentence pairs
  python pilot.py --see hypothesis       control: hide the first sentence. Should not beat guessing by much
  python pilot.py --layout separator     a separator character instead of segment:premise and segment:hypothesis
  python pilot.py --train 1000 --seed 1  fewer training pairs, another seed
"""
import argparse, csv, math, os, random, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F

URL = "https://raw.githubusercontent.com/gijswijnholds/sick_nl/master/data/tasks/sick_nl/SICK_NL.txt"   # English and Dutch in one file
LABELS = ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]


def load(lang, path):
    if not os.path.exists(path): urllib.request.urlretrieve(URL, path)
    cols = {"en": ("sentence_A_original", "sentence_B_original"), "nl": ("sentence_A", "sentence_B")}[lang]
    sets = {"TRAIN": [], "TRIAL": [], "TEST": []}
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        sets[r["SemEval_set"].strip()].append((r[cols[0]].lower().strip(), r[cols[1]].lower().strip(), LABELS.index(r["entailment_label"].strip().upper())))
    return sets


class Symbols:
    """One table for all symbols. A token is a pair of them: key and value."""
    def __init__(s, texts):
        s.i = {x: n for n, x in enumerate(["pad", "character", "segment", "premise", "hypothesis", "separator", "task", "entailment", "relation", *LABELS])}
        for c in sorted({c for t in texts for c in t}): s.i.setdefault("char " + c, len(s.i))
        s.i["char unknown"] = len(s.i)
    def char(s, c): return s.i.get("char " + c, s.i["char unknown"])


def encode(pair, sym, layout, see):
    """The tokens of one input: (key, value, start, end)."""
    a, b = ("" if see == "hypothesis" else pair[0]), pair[1]; I = sym.i
    mid = [(I["character"], I["separator"], len(a), len(a) + 1)] if layout == "separator" else []
    off = len(a) + len(mid)
    toks = [(I["character"], sym.char(c), i, i + 1) for i, c in enumerate(a)] + mid + [(I["character"], sym.char(c), off + i, off + i + 1) for i, c in enumerate(b)]
    if layout == "segments": toks += [(I["segment"], I["premise"], 0, max(len(a), 1)), (I["segment"], I["hypothesis"], off, off + len(b))]
    return toks


def batches(data, sym, size, layout, see, dev, rng=None):
    """Sorts by length inside large chunks, so that little is wasted on padding."""
    order = list(range(len(data)))
    if rng: rng.shuffle(order)
    out = []
    for c in range(0, len(order), size * 20):
        chunk = sorted(order[c:c + size * 20], key=lambda i: len(data[i][0]) + len(data[i][1])); out += [chunk[k:k + size] for k in range(0, len(chunk), size)]
    if rng: rng.shuffle(out)
    for ids in out:
        rows = [encode(data[i], sym, layout, see) for i in ids]; n = max(map(len, rows))
        t = torch.tensor([r + [(0, 0, 0, 0)] * (n - len(r)) for r in rows]).to(dev, non_blocking=True)
        yield t, torch.tensor([data[i][2] for i in ids]).to(dev), ids


def angles(start, end, dim):
    """Half of the rotary dimensions turn with the start, the other half with the end."""
    f = 1.0 / 1000 ** (torch.arange(dim // 4, device=start.device).float() / (dim // 4))
    return torch.cat([start[..., None].float() * f, end[..., None].float() * f], -1)[:, None]

def rotate(x, a):
    u, v = x.chunk(2, -1); return torch.cat([u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()], -1).to(x.dtype)


class Block(nn.Module):
    def __init__(s, d, heads, drop):
        super().__init__(); s.h, s.p = heads, drop
        s.nq, s.nm, s.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d); s.q, s.kv, s.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d)); s.d = nn.Dropout(drop)
    def forward(s, x, mem, ax, am, mask):
        split = lambda t: t.view(t.shape[0], t.shape[1], s.h, -1).transpose(1, 2); m = s.nm(mem) if mem is not x else s.nq(x)
        k, v = s.kv(m).chunk(2, -1); q, k = rotate(split(s.q(s.nq(x))), ax), rotate(split(k), am)
        y = F.scaled_dot_product_attention(q, k, split(v), attn_mask=mask, dropout_p=s.p if s.training else 0.0)
        x = x + s.d(s.o(y.transpose(1, 2).flatten(2))); return x + s.d(s.ff(s.nf(x)))


class Model(nn.Module):
    def __init__(s, n_symbols, d, layers, heads, drop):
        super().__init__(); s.E = nn.Embedding(n_symbols, d // 2); nn.init.normal_(s.E.weight, std=0.5); s.dh = d // heads
        s.enc = nn.ModuleList(Block(d, heads, drop) for _ in range(layers)); s.read = nn.ModuleList(Block(d, heads, drop) for _ in range(2))
        s.out = nn.Linear(d, d); s.nx = nn.LayerNorm(d); s.drop = nn.Dropout(drop)
    def token(s, key, value): return torch.cat([s.E(key), s.E(value)], -1)          # half key, half value
    def forward(s, t, task, labels):
        """t: tokens. task: (key, value). labels: (key, value) per candidate. Returns the distance to every candidate."""
        key, val, start, end = t.unbind(-1); mask = (key != 0)[:, None, None]; a = angles(start, end, s.dh)
        h = s.drop(s.token(key, val))
        for b in s.enc: h = b(h, h, a, a, mask)
        z = s.token(task[0], task[1]).expand(len(t), 1, -1); q = angles(torch.zeros(len(t), 1, device=t.device), end.amax(1, keepdim=True), s.dh)   # placed on the whole input
        for b in s.read: z = b(z, h, q, a, mask)
        z = F.normalize(s.out(s.nx(z[:, 0])).float(), dim=-1); c = F.normalize(s.token(labels[:, 0], labels[:, 1]).float(), dim=-1)
        return torch.cdist(z[None], c[None])[0]


def margin_loss(dist, y, m):
    right = dist.gather(1, y[:, None]); wrong = (right - dist + m).clamp(min=0); return (wrong.sum(1) - m).mean() / (dist.shape[1] - 1)   # the right answer itself always adds m


def run(o, sets, sym, dev, quiet=False):
    torch.manual_seed(o.seed); rng = random.Random(o.seed); I = sym.i; amp = dev == "cuda"
    train = sets["TRAIN"][:]; random.Random(0).shuffle(train); train = train[:o.train] if o.train else train
    m = Model(len(I), o.dim, o.layers, o.heads, o.drop).to(dev); opt = torch.optim.AdamW(m.parameters(), o.lr, weight_decay=0.05)
    per_epoch = math.ceil(len(train) / o.batch); total = o.epochs * per_epoch; sch = torch.optim.lr_scheduler.OneCycleLR(opt, o.lr, total_steps=total + 1, pct_start=0.1)
    task = (torch.tensor([[I["task"]]], device=dev), torch.tensor([[I["entailment"]]], device=dev)); labels = torch.tensor([[I["relation"], I[x]] for x in LABELS], device=dev)
    def score(data):
        m.eval(); ok = 0
        with torch.no_grad(), torch.autocast(dev, enabled=amp):
            for t, y, _ in batches(data, sym, 256, o.layout, o.see, dev): ok += (m(t, task, labels).argmin(1) == y).sum().item()
        return 100 * ok / len(data)
    scaler = torch.amp.GradScaler(dev, enabled=amp); best = (0, 0, 0); t0 = time.time(); seen = 0; step = 0
    for ep in range(1, o.epochs + 1):
        m.train()
        for t, y, _ in batches(train, sym, o.batch, o.layout, o.see, dev, rng):
            with torch.autocast(dev, enabled=amp): loss = margin_loss(m(t, task, labels), y, o.margin)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); seen += len(y); step += 1
            if o.steps and step >= o.steps: break
        if o.steps and step >= o.steps: break
        if ep % o.every == 0 or ep == o.epochs:
            dv = score(sets["TRIAL"]); best = max(best, (dv, ep, 0)[:2] + (score(sets["TEST"]),))
            if not quiet: print(f"epoch {ep:3}  train {score(train[:1000]):5.1f}  dev {dv:5.1f}  best dev {best[0]:.1f} (epoch {best[1]}, test {best[2]:.1f})  {time.time() - t0:5.0f}s", flush=True)
    if dev == "cuda": torch.cuda.synchronize()
    return best, sum(p.numel() for p in m.parameters()), seen / (time.time() - t0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--lang", default="en"); A("--see", default="both"); A("--layout", default="segments"); A("--train", type=int, default=0); A("--seed", type=int, default=0); A("--data", default="SICK_NL.txt")
    A("--dim", type=int, default=128); A("--layers", type=int, default=4); A("--heads", type=int, default=4); A("--drop", type=float, default=0.2); A("--lr", type=float, default=1e-3)
    A("--batch", type=int, default=32); A("--epochs", type=int, default=40); A("--every", type=int, default=5); A("--margin", type=float, default=0.2); A("--speed", action="store_true"); A("--steps", type=int, default=0)
    o = p.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda": g = torch.cuda.get_device_properties(0); print(f"{g.name}, {g.total_memory / 2**30:.1f} GB")
    else: print("No graphics card found, using the processor. Install the CUDA version of PyTorch to use the card.")
    sets = load(o.lang, o.data); sym = Symbols([x for a, b, _ in sets["TRAIN"] for x in (a, b)]); T = sets["TEST"]
    print(f"{o.lang}: " + ", ".join(f"{k.lower()} {len(v)}" for k, v in sets.items()) + f" | always guessing the most common label: {100 * max(sum(y == k for *_, y in T) for k in range(3)) / len(T):.1f} on test | {sum(len(a) + len(b) for a, b, _ in T) / len(T):.0f} characters per pair")
    if o.speed:
        for d, l in ((128, 4), (256, 4), (256, 8), (384, 8), (512, 12)):
            o.dim, o.layers, o.steps, o.epochs = d, l, 60 if dev == "cuda" else 12, 1
            try:
                if dev == "cuda": torch.cuda.reset_peak_memory_stats()
                _, n, v = run(o, sets, sym, dev, True); mem = f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else "-"
                print(f"size {d:3} x {l:2} layers  {n / 1e6:5.1f}M parameters  {v:6.0f} pairs/s  {mem:>7}  40 rounds of SICK: {40 * len(sets['TRAIN']) / v / 60:5.1f} min", flush=True)
            except torch.cuda.OutOfMemoryError: print(f"size {d} x {l}: does not fit"); torch.cuda.empty_cache()
    else:
        best, n, v = run(o, sets, sym, dev); print(f"RESULT {o.lang} see={o.see} layout={o.layout} train={o.train or 'all'} seed={o.seed} size={o.dim}x{o.layers} ({n / 1e6:.1f}M): dev {best[0]:.1f}, test {best[2]:.1f} at epoch {best[1]}, {v:.0f} pairs/s")
