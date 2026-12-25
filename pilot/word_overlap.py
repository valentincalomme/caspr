"""A reference for the pilot: how far does comparing words get on SICK, without any neural network?
Features: how many words the two sentences share, their lengths, and whether one of them contains a negation."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import load, LABELS
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
NEG = {"en": {"no", "not", "nobody", "nothing", "none", "without", "n't", "isn't"}, "nl": {"geen", "niet", "niemand", "niets", "zonder"}}
def f(a, b, l):
    x, y = set(a.split()), set(b.split()); c = len(x & y); nx, ny = bool(x & NEG[l]), bool(y & NEG[l])
    return [c / len(x), c / len(y), c / len(x | y), len(x), len(y), len(x - y), len(y - x), nx, ny, nx != ny, (nx != ny) * c / len(x | y)]
for l in ("en", "nl"):
    s = load(l, "SICK_NL.txt"); tr, te = s["TRAIN"], s["TEST"]; m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit([f(a, b, l) for a, b, _ in tr], [y for *_, y in tr]); p = m.predict([f(a, b, l) for a, b, _ in te])
    print(l, f"test {100 * sum(int(i == y) for i, (*_, y) in zip(p, te)) / len(te):.1f}", {LABELS[k]: f"{100 * sum(int(i == y) for i, (*_, y) in zip(p, te) if y == k) / sum(y == k for *_, y in te):.0f}" for k in range(3)})
