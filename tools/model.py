"""The speech model in three stages, assembled from the public weights. Used for conversion and as the reference in tests.

  text    symbols + style            -> timing features, raw length of each symbol, sound features
  melody  timing features per frame  -> pitch and energy (two values per 25 ms frame)
  sound   sound features, pitch, energy, style -> spectrum frames (256 samples apart), then an inverse Fourier transform
"""
import sys, types, os, json, math
import importlib.util
_k = types.ModuleType("kokoro"); _k.__path__ = list(importlib.util.find_spec("kokoro").submodule_search_locations); sys.modules["kokoro"] = _k  # without its text side
import torch, torch.nn as nn, torch.nn.functional as F
from kokoro.model import KModel
from safetensors.torch import load_file
DL = os.environ.get("MODELS", os.path.join(os.path.dirname(__file__), "..", "lab", "dl"))


class AdaLN(nn.Module):
    def __init__(s, d, st): super().__init__(); s.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); s.fc = nn.Linear(st, 2 * d)
class Block(nn.Module):
    def __init__(s, d, m, st):
        super().__init__(); s.dw = nn.Conv1d(d, d, 7, padding=3, groups=d); s.norm = AdaLN(d, st); s.pw1 = nn.Linear(d, m * d); s.pw2 = nn.Linear(m * d, d); s.gamma = nn.Parameter(torch.ones(d))
class Head(nn.Module):
    """The mel head of AkinVox Faster Kokoro (Apache-2.0), rewritten for one line at a time. x [T, 515], s [128]."""
    def __init__(s, d_in=513, dim=512, layers=16, mult=3, n_mels=100, style_dim=128, global_rank=64):
        super().__init__(); s.embed = nn.Conv1d(d_in + 2, dim, 7, padding=3); s.norm0 = nn.LayerNorm(dim, eps=1e-6)
        s.blocks = nn.ModuleList(Block(dim, mult, style_dim) for _ in range(layers))
        s.global_proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(2 * dim, elementwise_affine=False), nn.Linear(2 * dim, global_rank), nn.GELU(), nn.Linear(global_rank, 2 * dim)) for _ in range(layers))
        s.norm1 = nn.LayerNorm(dim, eps=1e-6); s.out = nn.Linear(dim, n_mels)
    def forward(s, x, st):
        h = s.norm0(s.embed(x.t()[None]).transpose(1, 2))[0]
        for b, p in zip(s.blocks, s.global_proj):
            d = b.dw(h.t()[None])[0].t(); mu = d.mean(0); sd = (((d - mu) ** 2).mean(0) + 1e-5).sqrt()
            g = p(torch.cat([mu, sd])[None])[0] + b.norm.fc(st)
            y = b.norm.norm(d) * (1 + g[:512]) + g[512:]; h = h + b.gamma * b.pw2(F.gelu(b.pw1(y)))
        return s.out(s.norm1(h))
class VBlock(nn.Module):
    def __init__(s, d, i): super().__init__(); s.dwconv = nn.Conv1d(d, d, 7, padding=3, groups=d); s.norm = nn.LayerNorm(d, eps=1e-6); s.pwconv1 = nn.Linear(d, i); s.pwconv2 = nn.Linear(i, d); s.gamma = nn.Parameter(torch.ones(d))
class Vocos(nn.Module):
    """The network of Vocos (MIT). mel [T, 100] -> [T, 1026]: 513 log magnitudes and 513 phases."""
    def __init__(s):
        super().__init__(); s.embed = nn.Conv1d(100, 512, 7, padding=3); s.norm = nn.LayerNorm(512, eps=1e-6); s.convnext = nn.ModuleList(VBlock(512, 1536) for _ in range(8)); s.final_layer_norm = nn.LayerNorm(512, eps=1e-6); s.out = nn.Linear(512, 1026)
    def forward(s, m):
        h = s.norm(s.embed(m.t()[None]).transpose(1, 2))[0]
        for b in s.convnext: h = h + b.gamma * b.pwconv2(F.gelu(b.pwconv1(b.norm(b.dwconv(h.t()[None])[0].t()))))
        return s.out(s.final_layer_norm(h))


class Text(nn.Module):
    def __init__(s, k): super().__init__(); s.k = k
    def forward(s, ids, style):
        k = s.k; st = style[128:][None]; T = ids.shape[0]; x = k.bert_encoder(k.bert(ids[None], attention_mask=torch.ones(1, T, dtype=torch.long)))
        sx = st[:, None].expand(-1, T, -1); x = torch.cat([x, sx], -1)
        for b in k.predictor.text_encoder.lstms:
            if isinstance(b, nn.LSTM): x = b(x)[0]
            else:
                g, be = b.fc(st)[:, None].chunk(2, -1); x = torch.cat([(1 + g) * F.layer_norm(x, (512,), eps=b.eps) + be, sx], -1)
        raw = torch.sigmoid(k.predictor.duration_proj(k.predictor.lstm(x)[0])).sum(-1)
        t = k.text_encoder.embedding(ids[None]).transpose(1, 2)
        for c in k.text_encoder.cnn: t = c(t)
        return x[0], raw[0], k.text_encoder.lstm(t.transpose(1, 2))[0][0]
class Melody(nn.Module):
    def __init__(s, k): super().__init__(); s.p = k.predictor
    def forward(s, en, style):
        st = style[128:][None]; x = s.p.shared(en[None])[0].transpose(1, 2); f = n = x
        for b in s.p.F0: f = b(f, st)
        for b in s.p.N: n = b(n, st)
        return s.p.F0_proj(f)[0, 0], s.p.N_proj(n)[0, 0]
class Sound(nn.Module):
    def __init__(s, head, vocos): super().__init__(); s.head = head; s.vocos = vocos
    def forward(s, z, style): return s.vocos(s.head(z, style[:128]))


def interp(z, hop, off, M):
    """z [L, C] sampled at frames 0..M-1 of 256 samples, linear, clamped at both ends."""
    L = z.shape[0]; pos = ((torch.arange(M) * 256.0 - off) / hop).clamp(0, L - 1); lo = pos.floor().long().clamp(max=max(L - 2, 0)); hi = (lo + 1).clamp(max=L - 1); w = (pos - lo)[:, None]
    return z[lo] * (1 - w) + z[hi] * w
def head_in(asr, f0, n):
    M = f0.shape[0] * 300 // 256 + 1; v = (f0 > 10).float(); c = torch.stack([(f0.clamp_min(10).log() - 5) * v, v, n], 1)
    return torch.cat([interp(asr, 600, 300, M), interp(c, 300, 150, M)], 1)
def wave(S, N):
    X = torch.polar(S[:, :513].exp().clamp(max=100), S[:, 513:]).t(); y = torch.istft(X[None], 1024, 256, 1024, torch.hann_window(1024), center=True)[0][:N]
    return F.pad(y, (0, N - y.shape[0]))


def load():
    k = KModel(config=DL + "/kokoro/config.json", model=DL + "/kokoro/kokoro-v1_0.pth").eval().requires_grad_(False)
    for m in k.modules():
        if hasattr(m, "weight_g"): torch.nn.utils.remove_weight_norm(m)
        elif getattr(m, "parametrizations", None) and "weight" in m.parametrizations: torch.nn.utils.parametrize.remove_parametrizations(m, "weight")
    k.bert.config._attn_implementation = "eager"
    h = Head(); h.load_state_dict(load_file(DL + "/fk/faster_kokoro_head.safetensors")); v = Vocos()
    sd = torch.load(DL + "/vocos/pytorch_model.bin", map_location="cpu", weights_only=True); v.load_state_dict({q.replace("backbone.", "").replace("head.out", "out"): w for q, w in sd.items() if q.startswith("backbone") or q.startswith("head.out")})
    return k, Text(k).eval(), Melody(k).eval(), Sound(h, v).eval().requires_grad_(False)


@torch.no_grad()
def speak(parts, ids, style, speed=1.0, stock=False, edit=None):
    k, T, M, S = parts; ids = torch.as_tensor(ids); style = torch.as_tensor(style); d, raw, t = T(ids, style); dur = (raw / speed).round().clamp(min=1).long(); ix = torch.repeat_interleave(torch.arange(len(ids)), dur)
    f0, n = M(d[ix], style)
    if edit: f0, n = edit(f0, n)
    if stock: return k.decoder(t[ix].t()[None], f0[None], n[None], style[None, :128]).flatten()
    return wave(S(head_in(t[ix], f0, n), style), len(f0) * 300)
