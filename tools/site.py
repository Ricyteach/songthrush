"""Makes the folder that a site serves: index.json and all files in parts of at most 8 MB, named by their content.  site.py MODEL OUT [FINE]"""
import sys, os, json, hashlib, shutil
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D = R + "/dist/"; model, out = sys.argv[1:3]; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
man = json.load(open(model + ".json")); vj = json.load(open(D + "voices.json")); idx = {"v": 1, "rows": vj["rows"], "names": vj["names"], "items": man["items"], "files": {}}
fine = sys.argv[3] if len(sys.argv) > 3 else None; todo = [("engine.relaxed.wasm", D), ("engine.simd.wasm", D), ("voices.bin", D), ("words.us.gz", D), ("words.gb.gz", D), ("model.bin", None)]
if os.path.exists(D + "guess.bin"): todo.append(("guess.bin", D))
if fine: idx["fine"] = json.load(open(fine + ".json"))["items"]; todo.append(("fine.bin", None))
for name, src in todo:
    b = open((fine if name == "fine.bin" else model) + ".bin" if src is None else src + name, "rb").read(); idx["files"][name] = []
    for i in range(0, len(b), 8000000): p = b[i:i + 8000000]; f = f"{name.split('.')[0]}-{hashlib.sha256(p).hexdigest()[:10]}.bin"; open(f"{out}/{f}", "wb").write(p); idx["files"][name].append({"f": f, "n": len(p)})
idx["version"] = hashlib.sha256(json.dumps(idx["files"]).encode()).hexdigest()[:8]; json.dump(idx, open(out + "/index.json", "w"), separators=(",", ":")); print(len(os.listdir(out)), "files", sum(os.path.getsize(out + "/" + f) for f in os.listdir(out)) / 1e6, "MB")
