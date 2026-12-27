"""Trains the guesser for words that are not in the list: every letter gets a small group of sounds.  guesser.py WORDS_DIR OUT [minutes]
Data: the word lists that dist/ also has (from the CMU Pronouncing Dictionary). Two accents in one network. Can be stopped and started again."""
import sys, re, os, json, time, random, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1); torch.manual_seed(1); random.seed(1); D, OUT = sys.argv[1:3]; MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 60; W = OUT + ".train/"; os.makedirs(W, exist_ok=True)
UNIT = re.compile(r"[ˈˌ]?(?:tʃ|dʒ|aɪə|aʊə|eɪ|aɪ|ɔɪ|oʊ|əʊ|aʊ|ɪə|ɛə|ʊə|.)[ː̩]?"); ABC = "abcdefghijklmnopqrstuvwxyz'"
def read(d):
    o = {}
    for n in ("lexicon.tsv", "override.public.tsv"):
        for l in open(f"{D}/{d}{n}", encoding="utf8"):
            p = l.rstrip("\n").split("\t")
            if len(p) > 1 and l[0] != "#" and re.fullmatch(r"[a-z][a-z']*", p[0]) and len(p[0]) > 1 and " " not in p[1]: o[p[0]] = p[1]
    return o
def align(items):
    """Viterbi training: each letter makes 0, 1 or 2 units."""
    from collections import Counter; import math
    prob = None; vow = set("aeiouyæɑɔəɛɜɪʊʌɚɐɒᵻ")
    def score(c, g):
        if prob is not None: return prob.get((c, g), -14.0)
        if not g: return -2.5
        v = (g[0].strip("ˈˌ")[0] in vow) == (c in "aeiouy"); return (-1.0 if v else -5.0) * len(g) - (1.0 if len(g) > 1 else 0) - (0 if g[0].strip("ˈˌ")[0] == c else 1)
    for it in range(5):
        cnt = Counter(); out = []
        for w, u in items:
            n, m = len(w), len(u); B = [[-1e9] * (m + 1) for _ in range(n + 1)]; K = [[0] * (m + 1) for _ in range(n + 1)]; B[0][0] = 0
            for i in range(n):
                for j in range(max(0, m - 2 * (n - i)), min(m, 2 * i) + 1):
                    b = B[i][j]
                    if b < -1e8: continue
                    for k in (0, 1, 2):
                        if j + k <= m:
                            s = b + score(w[i], u[j:j + k])
                            if s > B[i + 1][j + k]: B[i + 1][j + k] = s; K[i + 1][j + k] = k
            if B[n][m] < -1e8: out.append(None); continue
            g = []; j = m
            for i in range(n, 0, -1): k = K[i][j]; g.append(u[j - k:j]); j -= k
            g.reverse(); out.append(g); cnt.update(zip(w, g))
        tot = Counter()
        for (c, g), v in cnt.items(): tot[c] += v
        prob = {k: math.log(v / tot[k[0]]) for k, v in cnt.items()}; print("alignment", it, sum(o is None for o in out), "left out, groups", len({g for _, g in cnt}), flush=True)
    return out
F = W + "data.json"
if not os.path.exists(F):
    data = []
    for a, d in ((0, ""), (1, "en-gb/")):
        L = sorted(read(d).items()); items = [(w, tuple(UNIT.findall(p))) for w, p in L]; al = align(items); data += [(w, a, ["".join(x) for x in g], p) for (w, p), g in zip(L, al) if g]
    json.dump(data, open(F, "w"))
data = json.load(open(F)); from collections import Counter
cnt = Counter(g for _, _, G, _ in data for g in G); GR = [g for g, c in cnt.most_common() if c >= 8]; gi = {g: i for i, g in enumerate(GR)}; data = [d for d in data if all(g in gi for g in d[2])]
test = lambda w: hash_(w) % 25 == 0
def hash_(w):
    h = 7
    for c in w: h = (h * 31 + ord(c)) & 0xffffffff
    return h
TR = [d for d in data if not test(d[0])]; TE = [d for d in data if test(d[0])]; print(len(TR), "to learn,", len(TE), "to test,", len(GR), "groups", flush=True)
class Net(nn.Module):
    def __init__(s, e=40, h=128): super().__init__(); s.em = nn.Embedding(len(ABC) * 2 + 1, e); s.r1 = nn.LSTM(e, h, batch_first=True, bidirectional=True); s.r2 = nn.LSTM(2 * h, h, batch_first=True, bidirectional=True); s.o = nn.Linear(2 * h, len(GR)); s.d = nn.Dropout(.15)
    def forward(s, x, n):
        P = nn.utils.rnn.pack_padded_sequence; U = lambda y: nn.utils.rnn.pad_packed_sequence(y, batch_first=True)[0]; y = U(s.r1(P(s.em(x), n, batch_first=True, enforce_sorted=False))[0]); y = U(s.r2(P(s.d(y), n, batch_first=True, enforce_sorted=False))[0]); return s.o(s.d(y))
net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3); ep = 0; used = 0; C = W + "state.pt"
if os.path.exists(C): z = torch.load(C); net.load_state_dict(z["n"]); opt.load_state_dict(z["o"]); ep, used = z["e"], z["t"]
def batch(B):
    n = [len(d[0]) for d in B]; x = torch.full((len(B), max(n)), 2 * len(ABC)); y = torch.full_like(x, -100)
    for i, (w, a, G, _) in enumerate(B): x[i, :n[i]] = torch.tensor([ABC.index(c) + a * len(ABC) for c in w]); y[i, :n[i]] = torch.tensor([gi[g] for g in G])
    return x, y, torch.tensor(n)
def pick(o):
    """Best groups with exactly one main stress."""
    b = o.argmax(1).tolist(); st = np.array(["ˈ" in g for g in GR]); k = [i for i, g in enumerate(b) if st[g]]
    if len(k) == 1: return b
    m = o.max(1).values; s = o[:, torch.tensor(st)].max(1); q = o[:, torch.tensor(~st)].max(1); si = np.where(st)[0]; ni = np.where(~st)[0]; at = int((s.values - q.values).argmax()); return [int(si[s.indices[i]]) if i == at else int(ni[q.indices[i]]) for i in range(len(b))]
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
def check(T):
    net.eval(); ok = ok2 = e = n = 0
    with torch.no_grad():
        for i in range(0, len(T), 256):
            x, y, l = batch(T[i:i + 256]); o = net(x, l)
            for j, d in enumerate(T[i:i + 256]): p = "".join(GR[g] for g in pick(o[j, :l[j]])); f = lambda s: re.sub("[ˈˌ]", "", s); ok += p == d[3]; ok2 += f(p) == f(d[3]); a, b = UNIT.findall(f(p)), UNIT.findall(f(d[3])); e += lev(a, b); n += len(b)
    net.train(); return f"words exactly right {100 * ok / len(T):.1f}%, right except stress {100 * ok2 / len(T):.1f}%, sounds wrong {100 * e / n:.1f}%"
while used < MIN * 60:
    t = time.time(); random.Random(ep).shuffle(TR); S = 0; lr = 2e-3 * max(.03, 1 - used / (MIN * 60)); opt.param_groups[0]["lr"] = lr
    B = [TR[i:i + 4096] for i in range(0, len(TR), 4096)]; L = []
    for b in B: b.sort(key=lambda d: len(d[0])); L += [b[i:i + 128] for i in range(0, len(b), 128)]
    random.shuffle(L)
    for b in L: x, y, n = batch(b); l = nn.functional.cross_entropy(net(x, n).flatten(0, 1), y.flatten(), label_smoothing=.03); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); S += l.item()
    ep += 1; used += time.time() - t; torch.save(dict(n=net.state_dict(), o=opt.state_dict(), e=ep, t=used), C + ".new"); os.replace(C + ".new", C); print(f"round {ep}, {used / 60:.0f} min, loss {S / len(L):.3f}, {check(TE[:3000])}", flush=True)
print("first 400:", check(TE[:400])); print("all test words:", check(TE)); q = []; man = []
for k, p in net.state_dict().items(): a = p.numpy(); s = float(np.abs(a).max() / 127); man.append([k, list(a.shape), s]); q.append(np.round(a / s).astype("int8").tobytes())
h = json.dumps(dict(abc=ABC, groups=GR, layers=man), ensure_ascii=False).encode(); open(OUT, "wb").write(np.uint32(len(h)).tobytes() + h + b"".join(q)); print(os.path.getsize(OUT), "bytes"); json.dump([(d[0], d[1], d[3]) for d in TE[:400]], open(W + "test.json", "w"))
