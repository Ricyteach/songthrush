"""Collects what a site needs in dist/: voices (32 rows of each table, 16-bit numbers) and the word lists.  pack.py VOICES_DIR WORDS_DIR"""
import sys, os, glob, json, gzip, numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dist"); K = [0,1,2,3,4,5,6,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,509]
names = []; b = b""
for f in sorted(glob.glob(sys.argv[1] + "/[ab][fm]_*.bin")): names.append(os.path.basename(f)[:-4]); b += np.fromfile(f, "float32").reshape(510, 256)[K].astype("<f2").tobytes()
open(O + "/voices.bin", "wb").write(b); json.dump({"rows": K, "names": names}, open(O + "/voices.json", "w"))
for g, d in (("us", ""), ("gb", "en-gb/")):
    D = {}
    for n in ("lexicon.tsv", "override.public.tsv"):
        for l in open(sys.argv[2] + "/" + d + n, encoding="utf8"):
            p = l.rstrip("\n").split("\t")
            if len(p) > 1 and l[0] != "#" and all(c.isalpha() or c in "'- " for c in p[0]): D[p[0]] = p[1]
    x = gzip.compress("\n".join(f"{w}\t{p}" for w, p in sorted(D.items())).encode(), 9, mtime=0); open(f"{O}/words.{g}.gz", "wb").write(x); print(g, len(D), len(x))
print(len(b), "bytes of voices")
