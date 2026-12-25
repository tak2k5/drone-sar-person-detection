"""Chấm mọi tổ hợp 1..4 model trong 18 run (WBF) trên val NOMAD 10-50 m: AP toàn bộ + AP trên 40 nửa-actor (20 cách chia 5/5)."""
import itertools, json, random, sys
from multiprocessing import Pool
sys.path.insert(0, ".")
from lib import *

actors = sorted(by_actor)
rng = random.Random(0)
SPL = []
seen = set()
while len(SPL) < 20:
    a = tuple(sorted(rng.sample(actors, 5)))
    b = tuple(x for x in actors if x not in a)
    if a in seen or b in seen:
        continue
    seen |= {a, b}
    SPL.append((a, b))
HALVES = [h for s in SPL for h in s]


def job(c):
    p = pack(list(c))
    full = ap(list(p.values()))
    hv = [ap([p[i] for a in h for i in by_actor[a]]) for h in HALVES]
    return c, full, hv


if __name__ == "__main__":
    combos = [c for k in (1, 2, 3, 4) for c in itertools.combinations(RUNS, k)]
    out = {}
    with Pool(4) as pl:
        for n, (c, f, hv) in enumerate(pl.imap_unordered(job, combos, chunksize=4)):
            out["+".join(c)] = [round(f, 3), [round(x, 3) for x in hv]]
            if n % 200 == 0:
                print(n, len(combos), flush=True)
    json.dump({"splits": SPL, "halves": HALVES, "res": out}, open("../all4.json", "w"))
    print("xong", len(out))
