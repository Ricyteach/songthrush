"""Speed of several models in Chrome, in turn, in the same minutes. run.py ROUNDS name... Writes lab/out/bench.jsonl.
Two times are kept: elapsed time, and processor time of the whole browser, which is fairer on a shared computer."""
import sys, json, os, subprocess, time, numpy as np, wave
from playwright.sync_api import sync_playwright
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); V = os.environ.get('VOICES', R + '/lab/www/live') + '/'  # the voice tables of Kokoro, *.bin
D = '/lab/dl/'; M = {'today': dict(kind='ort', model='/lab/www/int8.onnx'), 'today-2threads': dict(kind='ort', model='/lab/www/int8.onnx', threads=2), 'songthrush': dict(kind='ours', model='/dist/model'), 'songthrush-fine': dict(kind='ours', model='/dist/model', fine='/dist/fine'), 'songthrush-plain': dict(kind='ours', model='/dist/model', simd='simd'),
     'kitten2-nano': dict(kind='ort', model=D + 'kn2/kitten_tts_2_nano_en.onnx', voice='kn2'), 'kitten2-nano-int4': dict(kind='ort', model=D + 'kn2/kitten_tts_2_nano_en_int4.onnx', voice='kn2'), 'kitten2-mini': dict(kind='ort', model=D + 'km2/kitten_tts_2_mini.onnx', voice='km2'), 'kokoro-7m': dict(kind='ort', model=D + 'k7/onnx/model.onnx', voice='k7')}
def style(s, n):
    v = s.get('voice')
    if v in ('kn2', 'km2'): return np.load(R + D + v + '/voices_en.npz')['eleanor'][n - 3]
    return np.fromfile(R + D + 'k7/voices/af_msa.bin' if v == 'k7' else V + 'af_heart.bin', 'float32').reshape(510, 256)[n - 2]
def save(f, x):
    with wave.open(f, 'wb') as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes((np.clip(np.array(x), -1, 1) * 32767).astype('<i2').tobytes())
def tree(pid):
    try: kids = subprocess.run(['ps', '-o', 'pid=', '--ppid', str(pid)], capture_output=True, text=True).stdout.split()
    except Exception: kids = []
    return [pid] + [q for k in kids for q in tree(int(k))]
def cpu(pids):
    t = 0
    for p in pids:
        try: f = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split(); t += int(f[11]) + int(f[12])
        except OSError: pass
    return t / os.sysconf('SC_CLK_TCK')
def rss(pids):
    m = 0
    for p in pids:
        try: m = max(m, int(open(f'/proc/{p}/statm').read().split()[1]) * 4096)
        except OSError: pass
    return m / 1e6
JS = """a=>new Promise(r=>{const w=window.W||(window.W=new Worker('/bench/worker.js',{type:'module'}));w.onmessage=e=>{const m=e.data;if(m.pcm)m.pcm=Array.from(m.pcm);r(m)};w.onerror=e=>r({t:'error',why:e.message});if(a.style)a.style=Float32Array.from(a.style);w.postMessage(a)})"""
def main():
    rounds = int(sys.argv[1]); flags = [a for a in sys.argv[2:] if a.startswith('--')]; names = [a for a in sys.argv[2:] if a not in flags]; tok = [o for o in json.load(open(R + '/lab/out/tok.json')) if o['lang'] == 'a']; tok = [tok[i] for i in map(int, os.environ.get('LINES', '0,1,2,3,4,5,6,7').split(','))]; iso = any('threads' in n for n in names); port = 8792 if iso else 8791
    srv = subprocess.Popen([sys.executable, R + '/bench/serve.py', str(port)] + (['iso'] if iso else [])); time.sleep(1); out = open(R + '/lab/out/bench.jsonl', 'a')
    try:
        with sync_playwright() as p:
            S = {}
            for n in names:
                before = set(tree(os.getpid())); b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--js-flags=' + ' '.join(flags)] if flags else []); g = b.new_page(); g.goto(f'http://127.0.0.1:{port}/bench/page.html'); r = g.evaluate(JS, dict(t='init', spec=M[n])); print(n, r, flush=True); time.sleep(.5); pids = [q for q in tree(os.getpid()) if q not in before]; S[n] = (g, pids, r, b)
            for k in range(rounds):
                for n in names:
                    g, pids, r, b = S[n]; s = M[n]; T = w = 0; each = []; c0 = cpu(pids)
                    for i, o in enumerate(tok):
                        q = g.evaluate(JS, dict(t='say', ids=o['ids'], style=[float(v) for v in style(s, len(o['ids']))], keep=k == 0)); 
                        if q['t'] != 'done': print(n, q); break
                        T += q['n'] / 24000; w += q['ms'] / 1000; each.append(round(q['ms']))
                        if i == 0: first = q['ms']
                        if q['pcm']: os.makedirs(R + '/lab/out/wav', exist_ok=True); save(f'{R}/lab/out/wav/{n}_{i}.wav', q['pcm'])
                    c = cpu(pids) - c0; row = dict(model=n, lines=len(tok), flags=flags, round=k, load=os.getloadavg()[0], audio=round(T, 2), wall=round(w, 2), cpu=round(c, 2), short_ms=round(first), each=each, init_ms=round(r['load']), rss=round(rss(pids))); out.write(json.dumps(row) + '\n'); out.flush(); print(f"{n:20s} round {k} load {row['load']:.1f}  elapsed {T/w:5.2f}x  processor {T/c:5.2f}x  short line {first:.0f} ms  lines {each} ms  memory {row['rss']} MB", flush=True)
            for v in S.values(): v[3].close()
    finally: srv.kill()
main()
