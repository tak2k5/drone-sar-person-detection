def iou(b, g, crowd=False):
    bx, by, bw, bh = b
    ix = max(0.0, min(bx + bw, g[0] + g[2]) - max(bx, g[0]))
    iy = max(0.0, min(by + bh, g[1] + g[3]) - max(by, g[1]))
    i = ix * iy
    return i / (bw * bh + 1e-12) if crowd else i / (bw * bh + g[2] * g[3] - i + 1e-12)


def per_image(dets):
    D = defaultdict(list)
    for d in dets:
        if d["image_id"] in ids:
            D[d["image_id"]].append(d)
    out = {}
    for i in ids:
        ds = sorted(D.get(i, []), key=lambda d: -d["score"])[:100]
        gs, used, rec = G.get(i, []), set(), []
        for d in ds:
            best, bj = 0.5 - 1e-10, -1
            for j, g in enumerate(gs):
                if j in used:
                    continue
                u = iou(d["bbox"], g)
                if u >= best:
                    best, bj = u, j
            if bj >= 0:
                used.add(bj)
            elif any(iou(d["bbox"], g, True) >= 0.5 for g in GC.get(i, [])):
                continue   # như COCO: khớp vùng iscrowd thì bỏ qua, không tính là sai
            rec.append((d["score"], bj >= 0))
        out[i] = (np.array([r[0] for r in rec], float), np.array([r[1] for r in rec], bool), len(gs))
    return out


def ap(packs):
    s = np.concatenate([p[0] for p in packs]); t = np.concatenate([p[1] for p in packs]); n = sum(p[2] for p in packs)
    o = np.argsort(-s, kind="mergesort"); t = t[o]
    tp = np.cumsum(t); fp = np.cumsum(~t)
    rc = tp / max(n, 1); pr = tp / np.maximum(tp + fp, 1e-12)
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    q = np.zeros(101)
    for k, r in enumerate(np.linspace(0, 1, 101)):
        j = np.searchsorted(rc, r, side="left")
        q[k] = pr[j] if j < len(pr) else 0.0
    return 100 * q.mean()


