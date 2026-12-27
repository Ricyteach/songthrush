"""Finds a factor for every input of every product, and a correction of its average error.  calibrate.py LINES.json OUT.npz
LINES: a list of {ids, st, sp}. The rounding of the engine is imitated: rows to 8 bits between their ends, weights to -63..63."""
import sys, os, json, numpy as np, torch
from loguru import logger; logger.remove()
import model as M, convert as C
torch.set_num_threads(1); P = M.load(); FINE = "FINE" in os.environ; its = [i for i in (C.fine(P[0].decoder) if FINE else C.items(P[0], P[3])) if not isinstance(i, str) and i[0] == "lin"]; X = {}; rng = np.random.default_rng(1)
def hook(m, i, o):
    x = i[0].detach()
    pd = lambda a, b: torch.nn.functional.pad(a, b)
    if FINE and isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
        x = x[0]; C_ = {514: 516, 1090: 1092, 22: 24}.get(x.shape[0], x.shape[0]); x = pd(x, (0, 0, 0, C_ - x.shape[0]))
        if isinstance(m, torch.nn.ConvTranspose1d): y = pd(x, (1, 1)); x = torch.cat([y[:, 1:], y[:, :-1]]).t()
        else: k, g, q = m.kernel_size[0], m.dilation[0], m.stride[0]; y = pd(x, (m.padding[0], m.padding[0])); n_ = (y.shape[1] - (k - 1) * g - 1) // q + 1; x = torch.stack([y[:, j * g:j * g + n_ * q:q][:, :n_] for j in range(k)], 1).permute(2, 1, 0).reshape(n_, -1)
    elif isinstance(m, torch.nn.Conv1d): k = m.kernel_size[0]; x = torch.nn.functional.pad(x, (k // 2, k // 2))[0].unfold(1, k, 1).permute(1, 2, 0).reshape(x.shape[2], -1)
    else: x = x.reshape(-1, x.shape[-1])
    n = min(len(x), 24); X.setdefault(m, []).append(x[rng.choice(len(x), n, replace=False)].numpy().copy())
for it in its:
    if it[3] is not None and it[3] not in X: X[it[3]] = []; it[3].register_forward_hook(hook)
J = json.load(open(sys.argv[1]))
for j in J: torch.manual_seed(1); M.speak(P, j["ids"], np.array(j["st"], "float32"), speed=j["sp"], stock=FINE)
def qa(x): lo = np.minimum(x.min(1, keepdims=True), 0); d = np.maximum((np.maximum(x.max(1, keepdims=True), 0) - lo) / 255, 1e-12); z = np.round(-lo / d) - 128; return (np.clip(np.round(x / d + z), -128, 127) - z) * d
def qw(w): s = np.maximum(np.abs(w).max(1, keepdims=True) / 63, 1e-9); return np.round(w / s) * s
out = {}; pick = {}; gain = []
for n, it in enumerate(its):
    w = it[1]
    if it[3] is None or not X[it[3]]: out[f"c{n}"] = np.ones(w.shape[1], "float32"); out[f"b{n}"] = np.zeros(w.shape[0], "float32"); continue
    x = np.concatenate(X[it[3]]).astype("float32"); x = x[rng.choice(len(x), min(len(x), 768), replace=False)]; y = x @ w.T; pw = (y ** 2).mean(); a = np.abs(x).max(0) + 1e-6 * np.abs(x).max() + 1e-9; wm = np.abs(w).max(0) + 1e-6 * np.abs(w).max(); best = None
    if len(it) > 4 and it[4] == 'tied': k = len(a) // it[3].in_channels; a = np.tile(a.reshape(k, -1).max(0), k); wm = np.tile(wm.reshape(k, -1).max(0), k)
    for al in (0, .15, .3, .45, .6, .75):
        c = a ** al / wm ** (al * .7); c = c / np.exp(np.log(c).mean()); c = np.clip(c, 1 / 64, 64).astype("float32"); e = qa(x / c) @ qw(w * c).T - y; mu = e.mean(0); v = ((e - mu) ** 2).mean() / pw
        if al == 0: v0 = (e ** 2).mean() / pw
        if best is None or v < best[0]: best = (v, al, c, mu)
    out[f"c{n}"] = best[2]; out[f"b{n}"] = -best[3].astype("float32"); pick[best[1]] = pick.get(best[1], 0) + 1; gain.append((10 * np.log10(v0), 10 * np.log10(best[0]), w.shape))
np.savez(sys.argv[2], **out); print("chosen", pick, "error before %.1f dB, after %.1f dB (middle of %d products)" % (np.median([g[0] for g in gain]), np.median([g[1] for g in gain]), len(gain))); print(sorted(gain, key=lambda g: -g[1])[:12])
