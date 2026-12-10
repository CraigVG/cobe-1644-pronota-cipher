#!/usr/bin/env python3
"""Recover the key again from the signs of page A, test it on pages B and C, and extend it without hand-set values.
Needs numpy, a C++ compiler and three public-domain texts from Project Gutenberg (plain text):
  53054 and 55171 (Grimmelshausen), 59081 (Guericke).
    python3 code/fit/refit.py pg53054.txt pg55171.txt pg59081.txt
Takes a few minutes. The annealing path depends on the C++ library; the best solution should not."""
import collections, csv, itertools, json, math, pathlib, random, re, subprocess, sys, tempfile
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; FOLD = {"9:": "9", "r:": "r", "c:": "c", "i:": "i", "m:": "m", "2.": "2"}
tmp = pathlib.Path(tempfile.mkdtemp()); A26 = [chr(97 + i) for i in range(26)]
# ---- letter model: orders 1-5, Witten-Bell, no word spaces, u/v and i/j merged
t = ""
for f in sys.argv[1:4]:
    x = open(f, encoding="utf8").read(); a, b = x.find("*** START"), x.find("*** END"); t += (x[a:b] if a >= 0 else x) + "\n"
t = t.lower()
for a, b in (("ä", "a"), ("ö", "o"), ("ü", "u"), ("ß", "ss"), ("j", "i"), ("é", "e"), ("è", "e"), ("à", "a"), ("ë", "e"), ("v", "u")): t = t.replace(a, b)
s = np.array([ord(c) - 97 for c in re.sub(r"[^a-z]", "", t)], dtype=np.int64); P = np.full(26, 1 / 26); T = [None]
for n in range(1, 6):
    ix = np.zeros(len(s) - n + 1, dtype=np.int64)
    for k in range(n): ix = ix * 26 + s[k:len(s) - n + 1 + k]
    c = np.bincount(ix, minlength=26 ** n).astype(float).reshape(-1, 26); N = c.sum(1, keepdims=True); D = (c > 0).sum(1, keepdims=True)
    low = np.tile(P.reshape(-1, 26), (26, 1)) if n > 1 else np.full((1, 26), 1 / 26); lam = np.where(N > 0, N / np.maximum(N + D, 1), 0)
    P = (lam * (c / np.maximum(N, 1)) + (1 - lam) * low).reshape(-1); q = np.log(P).astype(np.float32); q.tofile(tmp / f"lm.{n}"); T.append(q.tolist())
print("letters in the model:", len(s))
# ---- sign sequences; codes, clear text and unread signs break the context
def seq(lines, first=True):
    o = []
    for r in csv.DictReader(open(R / "transcription.tsv", encoding="utf8"), delimiter="\t"):
        if not lines(r["line"]) or r["kind"] == "point": continue
        k = r["first_reading"] if first and r["first_reading"] else r["token"]
        if r["kind"] == "sign" and k != "?": o.append(FOLD.get(k, k))
        elif o and o[-1] is not None: o.append(None)
    return o
PA, PB, ALL = seq(lambda l: l[0] == "A"), seq(lambda l: l[0] != "A"), seq(lambda l: True); V = sorted({x for x in ALL if x}); num = {x: i for i, x in enumerate(V)}
(tmp / "A.txt").write_text(" ".join("-1" if x is None else str(num[x]) for x in PA))
subprocess.run(["c++", "-O3", "-std=c++17", "-o", str(tmp / "solve"), str(R / "code/fit/solve.cpp")], check=True)
run = [subprocess.Popen([str(tmp / "solve"), str(tmp / "lm"), str(tmp / "A.txt"), str(len(V)), "8", "2000000", str(seed), "1"], stdout=subprocess.PIPE, text=True) for seed in (11, 12, 13, 14)]
best = max((l.split() for p in run for l in p.communicate()[0].splitlines()), key=lambda l: float(l[0]))
key = {v: "" if int(k) == 26 else A26[int(k)] for v, k in zip(V, best[1:]) if int(k) >= 0}; old = json.load(open(R / "tests/page_A_key.json", encoding="utf8"))
print("best of 32 runs on page A: %s; values that differ from tests/page_A_key.json: %s" % (best[0], {k: (key.get(k), old[k]) for k in old if key.get(k) != old[k]}))
U = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "v": "u", "y": "i", "j": "i"}); sq = lambda z: re.sub(r"(.)\1+", r"\1", z.translate(U))
rows = lambda p: list(csv.DictReader(open(R / p, encoding="utf8"), delimiter="\t"))
def words_and_gloss(k):
    w = [r for r in rows("words.tsv") if r["line"][0] != "A"]; ok = sum("letters not in the signs" not in r["why_not"] and "".join(k.get(FOLD.get(x, x), "?") for x in r["signs"].split()) == r["word"].translate(U) for r in w)
    g = [(r["sign"], "" if r["gloss_letters"] == "(none)" else r["gloss_letters"]) for r in rows("gloss_113_9.tsv") if r["shape_certain"] == "yes"]
    return "%d of %d words on pages B+C; %d of %d glossed signs in D 4 Nr. 113/9" % (ok, len(w), sum(x in k and (sq(k[x]) == sq(y) or (y == "ei" and k[x] == "e")) for x, y in g), len(g))
print("  tests/page_A_key.json (the key fixed first):", words_and_gloss(old)); print("  best key of this run:", words_and_gloss(key))
def lp(k, S):
    L = 0.0; n = ctx = ln = 0
    for x in S:
        if x is None: ctx = ln = 0; continue
        for ch in k.get(x) or "":
            c = ord(ch) - 97; L += T[ln + 1][ctx * 26 + c]; n += 1
            if ln < 4: ctx = ctx * 26 + c; ln += 1
            else: ctx = (ctx % 17576) * 26 + c
    return L, n
a, b = lp(old, PA), lp(old, PB); rnd = random.Random(1); ls = [x for x in old if old[x]]; c = []
for _ in range(2000):
    v = [old[x] for x in ls]; rnd.shuffle(v); z = lp({**old, **dict(zip(ls, v))}, PB); c.append(z[0] / z[1])
print("log-probability per letter: page A %.2f, pages B+C %.2f; the same values dealt at random on B+C: mean %.2f, best of 2000 %.2f" % (a[0] / a[1], b[0] / b[1], np.mean(c), max(c)))
# ---- extension over the whole text: coordinate ascent, nulls and doubled letters allowed, no value set by hand
OPT = [""] + A26 + ["ll", "nn", "tt", "ss", "ff", "mm", "rr", "pp", "dd", "ee", "ch", "ck", "sch", "st", "tz", "sz", "ei", "ie", "au", "ae", "und", "er", "en"]
cnt = collections.Counter(x for x in ALL if x); tot = sum(cnt.values())
def score(k):
    L = lp(k, ALL)[0]; g = collections.Counter()
    for x, n in cnt.items(): g[k[x]] += n
    L += sum(n * math.log(n / g[k[x]]) for x, n in cnt.items()); n0 = g[""]; m = sum(v for x, v in g.items() if len(x) > 1)
    return L + sum(n * math.log(n / tot) for n in (n0, tot - n0 - m) if n) + sum(v * math.log(v / tot) for x, v in g.items() if len(x) > 1)
k = {x: old.get(x, "") for x in cnt}; cur = score(k); top = sorted(cnt, key=lambda z: -cnt[z])
for _ in range(6):
    ch = 0
    for x in top:
        v, o = max((score({**k, x: o}), o) for o in OPT)
        if v > cur + 1e-6: k[x] = o; cur = v; ch += 1
    pair = max((score({**k, x: o, y: p}), x, o, y, p) for x in top[:26] for y in top[:26] if x < y and "" in (k[x], k[y]) for o in "chsenitdr" for p in "chsenitdr")
    if pair[0] > cur + 1e-6: cur = pair[0]; k[pair[1]], k[pair[3]] = pair[2], pair[4]; ch += 1
    if not ch: break
au = json.load(open(R / "tests/automatic_key.json", encoding="utf8")); print("extension: values that differ from tests/automatic_key.json:", {x: (k[x], au[x]) for x in au if k.get(x) != au[x]})
# ---- the published groups of 22 November 1643, against random keys with the same freedom of choice
KEY = {r["sign"]: "" if r["value"] == "(null)" else r["value"] for r in csv.DictReader(open(R / "key.tsv", encoding="utf8"), delimiter="\t")}; KEY["qlong"] = "a"; KEY = {a: b.translate(U) for a, b in KEY.items()}
LAB = {"r": "r hook", "z": "2 W", "b": "b 6", "g": "g 9", "o": "o c", "ö": "o c:", "v": "tri hook2", "w": "W orb", "4": "4 +", "[tri]": "tri", "[dag]": "dblbar", "[crs]": "+", "[hash]": "hash", "[q]": "qlong"}
for x in "678321tnmficelpa": LAB.setdefault(x, x)
G = [r["published_signs"].replace("_", "").split() for r in csv.DictReader(open(R / "comparison_22nov1643.tsv", encoding="utf8"), delimiter="\t")]
def fit(kk):
    L = n = 0
    for g in G:
        o = [sorted({kk[x] for x in LAB.get(z, "").split() if x in kk}) or [None] for z in g]; bst = None
        for c in itertools.product(*o):
            z = lp(dict(enumerate(c)), [None if x is None else i for i, x in enumerate(c)])
            if z[1] and (bst is None or z[0] / z[1] > bst[0] / bst[1]): bst = z
        if bst: L += bst[0]; n += bst[1]
    return L / n
true = fit(KEY); us = sorted({x for g in G for z in g for x in LAB.get(z, "").split() if KEY.get(x)}); rnd = random.Random(5); c = []
for _ in range(5000):
    v = [KEY[x] for x in us]; rnd.shuffle(v); c.append(fit({**KEY, **dict(zip(us, v))}))
print("22 November 1643, per letter: this key %.2f; 5000 random deals: mean %.2f, best %.2f, as good: %d" % (true, np.mean(c), max(c), sum(x >= true for x in c)))
