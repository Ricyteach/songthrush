"""Writes the engine's weights: model.json (what is in the file, in order) and model.bin.  convert.py OUT [bits-plan]"""
import sys, os, ctypes, json, numpy as np, torch
from loguru import logger; logger.remove()
import model as M
def items(k, S):
    N = lambda t: t.detach().numpy().astype("float32"); L = lambda m, w=None: ("lin", N(m.weight), N(m.bias) if m.bias is not None else None, m)
    def C(m): return ("lin", N(m.weight.permute(0, 2, 1).reshape(m.weight.shape[0], -1)), N(m.bias) if m.bias is not None else None, m)
    V = lambda t: ("vec", N(t))
    def R(m):
        for d in ("", "_reverse"):
            yield ("lin", N(getattr(m, "weight_ih_l0" + d)), N(getattr(m, "bias_ih_l0" + d) + getattr(m, "bias_hh_l0" + d)), m); yield ("lin", N(getattr(m, "weight_hh_l0" + d)), None, None)
    b = k.bert; e = b.embeddings; y = b.encoder.albert_layer_groups[0].albert_layers[0]
    yield "text"; yield V(e.word_embeddings.weight); yield V(e.position_embeddings.weight + e.token_type_embeddings.weight[0]); yield V(e.LayerNorm.weight); yield V(e.LayerNorm.bias)
    yield L(b.encoder.embedding_hidden_mapping_in); a = y.attention
    for m in (a.query, a.key, a.value, a.dense, y.ffn, y.ffn_output): yield L(m)
    for t in (a.LayerNorm.weight, a.LayerNorm.bias, y.full_layer_layer_norm.weight, y.full_layer_layer_norm.bias): yield V(t)
    yield L(k.bert_encoder); p = k.predictor
    for m in p.text_encoder.lstms:
        if isinstance(m, torch.nn.LSTM): yield from R(m)
        else: yield L(m.fc)
    yield from R(p.lstm); yield L(p.duration_proj.linear_layer); t = k.text_encoder; yield V(t.embedding.weight)
    for c in t.cnn: yield C(c[0]); yield V(c[1].gamma); yield V(c[1].beta)
    yield from R(t.lstm); yield "melody"; yield from R(p.shared)
    for bl, pr in ((p.F0, p.F0_proj), (p.N, p.N_proj)):
        for r in bl:
            yield L(r.norm1.fc)
            if hasattr(r.pool, "weight"): yield V(r.pool.weight[:, 0].t()); yield V(r.pool.bias)
            yield C(r.conv1); yield L(r.norm2.fc); yield C(r.conv2)
            if r.learned_sc: yield C(r.conv1x1)
        yield C(pr)
    h, v = S.head, S.vocos; yield "head"; yield C(h.embed); yield V(h.norm0.weight); yield V(h.norm0.bias)
    for bk, g in zip(h.blocks, h.global_proj): yield V(bk.dw.weight[:, 0].t()); yield V(bk.dw.bias); yield L(g[1]); yield L(g[3]); yield L(bk.norm.fc); yield L(bk.pw1); yield L(bk.pw2); yield V(bk.gamma)
    yield V(h.norm1.weight); yield V(h.norm1.bias); yield L(h.out); yield "vocoder"; yield C(v.embed); yield V(v.norm.weight); yield V(v.norm.bias)
    for bk in v.convnext: yield V(bk.dwconv.weight[:, 0].t()); yield V(bk.dwconv.bias); yield V(bk.norm.weight); yield V(bk.norm.bias); yield L(bk.pwconv1); yield L(bk.pwconv2); yield V(bk.gamma)
    yield V(v.final_layer_norm.weight); yield V(v.final_layer_norm.bias); yield L(v.out)
def fine(d):
    """The original sound stage. The fifth value tells how the rows of a product are made from the input of the layer (calibrate.py)."""
    N = lambda t: t.detach().numpy().astype("float32"); V = lambda t: ("vec", N(t)); from torch.nn.functional import pad
    def P(w, n, ax): return np.pad(w, [(0, n - w.shape[i]) if i == ax else (0, 0) for i in range(w.ndim)])
    def fc(m, C):  # the style layer, with empty channels so that the number is a multiple of 4
        w, b = N(m.weight), N(m.bias); c = w.shape[0] // 2; return ("lin", np.concatenate([P(w[:c], C, 0), P(w[c:], C, 0)]), np.concatenate([P(b[:c], C, 0), P(b[c:], C, 0)]), m, "rows")
    def cv(m, C, how="unfold"): w = P(N(m.weight), C, 1); return ("lin", w.transpose(0, 2, 1).reshape(w.shape[0], -1), N(m.bias) if m.bias is not None else None, m, how)
    def res(r, Ci, Co):
        yield fc(r.norm1.fc, Ci)
        if hasattr(r.pool, "weight"): yield V(torch.tensor(P(N(r.pool.weight[:, 0].t()), Ci, 1))); yield V(torch.tensor(P(N(r.pool.bias), Ci, 0)))
        yield cv(r.conv1, Ci); yield fc(r.norm2.fc, Co); yield cv(r.conv2, Co); yield cv(r.conv1x1, Ci)
    def blk(b):
        for i in range(3):
            C = b.convs1[i].weight.shape[0]; yield fc(b.adain1[i].fc, C); yield V(b.alpha1[i]); yield V(1 / b.alpha1[i]); yield cv(b.convs1[i], C, "tied"); yield fc(b.adain2[i].fc, C); yield V(b.alpha2[i]); yield V(1 / b.alpha2[i]); yield cv(b.convs2[i], C, "tied")
    yield "fine"; yield V(torch.cat([d.F0_conv.weight.flatten(), d.F0_conv.bias])); yield V(torch.cat([d.N_conv.weight.flatten(), d.N_conv.bias]))
    yield from res(d.encode, 516, 1024); yield cv(d.asr_res[0], 512)
    for i, r in enumerate(d.decode): yield from res(r, 1092, 512 if i == 3 else 1024)
    g = d.generator; yield V(torch.cat([g.m_source.l_linear.weight.flatten(), g.m_source.l_linear.bias]))
    for i in range(2):
        yield cv(g.noise_convs[i], 24, "stride6" if i == 0 else "unfold"); yield from blk(g.noise_res[i]); w = N(g.ups[i].weight); u = w.shape[2] // 2
        for j in range(u): yield ("lin", np.concatenate([w[:, :, j], w[:, :, j + u]]).T.copy(), N(g.ups[i].bias), g.ups[i], "pairs")
        for r in g.resblocks[3 * i:3 * i + 3]: yield from blk(r)
    yield cv(g.conv_post, 128, "tied")
def halves(x):
    x = x.ravel(); k = np.float32(max(np.abs(x).max(), 1e-20) / 1024); return k.tobytes() + (x / k).astype("<f2").tobytes()
def rans(q):
    lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rans.so")); u = (q.ravel().astype("int16") + 128).astype("uint8"); n = np.bincount(u, minlength=256); f = np.where(n > 0, np.maximum(1, np.round(n * 16384 / u.size)), 0).astype("int64")
    while f.sum() != 16384: f[np.argmax(f)] += np.sign(16384 - f.sum()) * min(abs(16384 - f.sum()), f.max() // 8)
    f = f.astype("uint16"); out = np.zeros(u.size * 2 + 64, "uint16"); m = lib.enc(u.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(u.size), f.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(out.size)); return f.tobytes() + out[out.size - m:].tobytes()
if __name__ == "__main__":
    # convert.py OUT [step for text] [melody] [head] [vocoder]: a step is a share of the spread of the weights of one output; 0 means the finest that the engine takes, 7 bits
    k, _, _, S = M.load(); out = sys.argv[1]; step = dict(zip(("text", "melody", "head", "vocoder", "fine"), map(float, (sys.argv[2:] + ["0"] * 5)[:5]))); man = []; blob = []; part = ""; lens = {}; cal = np.load(os.environ["CAL"]) if "CAL" in os.environ else None; n_ = 0
    for it in (fine(k.decoder) if "FINE" in os.environ else items(k, S)):
        if isinstance(it, str): part = it; continue
        if it[0] == "vec": x = halves(it[1]); man.append(["h", it[1].size, part])
        else:
            w, b = it[1:3]; r = step[part]; c = cal[f'c{n_}'] if cal is not None else np.ones(w.shape[1], 'float32'); w = w * c; s = np.maximum(np.abs(w).max(1) / 63, np.sqrt((w ** 2).mean(1)) * r); s[s == 0] = 1e-9; q = np.clip(np.round(w / s[:, None]), -63, 63).astype("int8"); b = np.zeros(len(w), "float32") if b is None else b
            b = b + cal[f'b{n_}'] if cal is not None and not any(step.values()) else b; n_ += 1; x = halves(1 / c) + halves(s) + halves(b) + rans(q); x += b"\0" * (-len(x) % 4); man.append(["p", w.shape[1], w.shape[0], part, len(x)])
        blob.append(x); lens[part] = lens.get(part, 0) + len(x)
    json.dump({"items": man}, open(out + ".json", "w")); open(out + ".bin", "wb").write(b"".join(blob)); print(len(man), {a: round(b / 1e6, 2) for a, b in lens.items()}, round(sum(lens.values()) / 1e6, 2), "MB")
