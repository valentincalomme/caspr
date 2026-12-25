"""Checks the sections of the paper: does every citation have a row in literature/references.md, does every figure
exist, and is the text free of em dashes?

  python paper/check_citations.py
"""
import glob, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
rows = open(HERE + "/../literature/references.md", encoding="utf-8").read().split("\n")
cited, problems = set(), []
for path in sorted(glob.glob(HERE + "/[0-9]-*.md")):
    name, text = os.path.basename(path), open(path, encoding="utf-8").read()
    for group in re.findall(r"\(([^()]*\b(?:19|20)\d\d[a-z]?[^()]*)\)", text):                      # (Kula, 2015; Su et al., 2021)
        for part in group.split(";"):
            m = re.match(r"\s*([A-ZÜ][^\d]*?)(?: et al\.)?,? ((?:19|20)\d\d)([a-z]?)\s*$", part)
            if m: cited.add((m[1].split(" and ")[0].strip(" ,"), m[2]))
    for m in re.finditer(r"([A-ZÜ][\w\-üöšćżéíØøğć]+)(?: et al\.| and [A-Z][\wüöú]+)? \(((?:19|20)\d\d)", text):   # Kula (2015)
        cited.add((m[1], m[2]))
    problems += [f"{name}: figure {f} is missing" for f in re.findall(r"\]\((figures/[^)]+)\)", text) if not os.path.exists(f"{HERE}/{f}")]
    if "—" in text: problems.append(f"{name}: {text.count('—')} em dashes")
problems += [f"no row in references.md for {a}, {y}" for a, y in sorted(cited) if not any(a in r and y in r for r in rows)]
print(f"{len(cited)} sources cited")
print("\n".join(problems) or "no problems")
sys.exit(bool(problems))
