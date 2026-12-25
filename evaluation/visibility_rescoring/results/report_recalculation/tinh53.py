"""Tính lại mọi số theo mức che của nhánh B: 'moi' = mọi ảnh (cách đã dùng ở Bảng 53, 56, 58, B2), 'dung' = chỉ ảnh có khung của nhóm (quy tắc IV.4.5).
python3 tinh53.py <phần> ; phần: b2n b2f t56 boot_syn boot_raw boot_ft boot_che fig49"""
import sys, json, gzip, random
sys.path.insert(0, '../src'); sys.path.insert(0, '../nb')
from collections import defaultdict
import numpy as np
import fa26_common as C
from cham81 import _iou, CUT
D0 = '../dd/fa26-56-du-doan/ket_qua_%s/'
V = (20, 40, 70, 100)
def L(p): return json.load(gzip.open(p + '.json.gz'))
def P(r, part, ds):
    b = r[:-3] if r.endswith('swa') else r; s = 'swa' if r.endswith('swa') else ''
    if part == 'val' and ds == 'fp' and s: return L('/mnt/project-files/notes/hinh_bao_cao_2911/xac_nhan_3_phien_ban/ket_qua_56/eval_fp_val_swa_' + b)
    root = 'ex/ket_qua_%s/' % b if b in ('V3syn', 'V3synbche', 'V3syncft') or (b == 'T13nbs1' and part == 'val') else D0 % b
    if b == 'T13nbs1' and part == 'test': root = '../dd2/ket_qua_T13nbs1/'
    return L(root + (f'test_{b}{s}_{ds}' if part == 'test' else f'eval_{ds}_val' + ('_swa' if s and ds == 'nomad' else '') + ('_swa' if s and ds == 'fp' else '')))
def he(L_, part, ds):
    F = [P(r, part, ds) for r in L_]
    return F[0]['gt'], F[0]['dets'] if len(F) == 1 else [d for d in C.fuse_runs([f['dets'] for f in F]) if d['score'] >= CUT]
def bang(gt, d, img=None, vs=V, key='vis'):
    o = {}
    for v in vs:
        ids = {a['image_id'] for a in gt['annotations'] if not a.get('iscrowd') and a.get(key) == v and (img is None or a['image_id'] in img)}
        for n, i in (('moi', img), ('dung', ids)):
            m = C.coco_metrics(gt, d, img_ids=i, ignore=lambda a, v=v: a.get(key) != v, skip_empty=True); o[f'v{v}|{n}'] = [m['AP'], m['AP50'], m['n_gt']]
    return o
V3 = ['V3ad20swa', 'Lfin4thadms', 'T13nbswa', 'V3synbftswa']; KSYN = V3[:3] + ['T13nbs1swa']
def nid(gt, xs): return {i['id'] for i in gt['images'] if i.get('distance_m') in xs}
KC = {'10m': (10,), '30m': (30,), '50m': (50,), '70m': (70,), '90m': (90,), '10-50m': (10, 30, 50), '70-90m': (70, 90)}
def khop(gt, dets, nh, ids):
    """khớp IoU 0,5 theo ảnh; nh = tập mức thấy được chấm -> (điểm, đúng, ảnh), số khung mỗi ảnh"""
    G, D = defaultdict(list), defaultdict(list)
    for a in gt['annotations']:
        if a['image_id'] in ids: G[a['image_id']].append((a['bbox'], bool(a.get('iscrowd')), bool(a.get('iscrowd')) or a.get('vis') not in nh))
    for d in dets:
        if d['image_id'] in ids: D[d['image_id']].append(d)
    S, T, I, N = [], [], [], {}
    for i in ids:
        g = G[i]; N[i] = sum(not x[2] for x in g); dung = set()
        for d in sorted(D[i], key=lambda d: -d['score'])[:100]:
            tot, tj = .5 - 1e-10, -1
            for bo in (False, True):
                for j, (b, cr, ig) in enumerate(g):
                    if ig != bo or (j in dung and not ig): continue
                    u = _iou(d['bbox'], b, ig)          # như pycocotools: khung bỏ qua được coi là crowd (so khớp nhiều lần)
                    if u >= tot: tot, tj = u, j
                if tj >= 0: break
            if tj >= 0:
                dung.add(tj)
                if g[tj][2]: continue
            S.append(d['score']); T.append(tj >= 0); I.append(i)
    o = np.argsort(-np.array(S), kind='mergesort'); return np.array(T, bool)[o], np.array(I)[o], N
R101 = np.linspace(0, 1, 101)
def ap(T, w, n):
    if n <= 0: return np.nan
    tp = np.cumsum(w * T); fp = np.cumsum(w * ~T); rc = tp / n; pr = np.maximum.accumulate((tp / np.maximum(tp + fp, 1e-12))[::-1])[::-1]
    j = np.searchsorted(rc, R101 - 1e-12, side='left'); return 100 * float(np.where(j < len(pr), pr[np.minimum(j, len(pr) - 1)], 0).mean())
def cap(A, B, part, nhom=None, kcs=KC, NB=2000):
    gt, da = he(A, part, 'nomad'); _, db = he(B, part, 'nomad'); act = {i['id']: i['actor'] for i in gt['images']}; o = {}
    nhom = nhom or {f'v{v}': {v} for v in V}
    for nk, nh in nhom.items():
        co = {a['image_id'] for a in gt['annotations'] if not a.get('iscrowd') and a.get('vis') in nh}
        for kk, xs in kcs.items():
            im = nid(gt, xs); AC = sorted({act[i] for i in im}); vt = {a: q for q, a in enumerate(AC)}
            for cach, ids in (('moi', im), ('dung', im & co)):
                K = [khop(gt, d, nh, ids) for d in (da, db)]; r = []
                for T, I, N in K:
                    na = np.zeros(len(AC)); [na.__setitem__(vt[act[i]], na[vt[act[i]]] + n) for i, n in N.items()]; r.append((T, np.array([vt[act[i]] for i in I], int), na))
                f = lambda w: [ap(T, w[I], float(w @ na)) for T, I, na in r]
                a, b = f(np.ones(len(AC))); rng = random.Random(0); X = []
                for _ in range(NB if kk in ('10-50m', '70-90m') else 1000):
                    w = np.zeros(len(AC))
                    for _ in AC: w[rng.randrange(len(AC))] += 1
                    x = f(w); X.append(x[0] - x[1])
                X = np.array(X); X = X[~np.isnan(X)]
                o[f'{nk}|{kk}|{cach}'] = dict(A=round(a, 2), B=round(b, 2), d=round(a - b, 2), ci=[round(float(np.quantile(X, q)), 2) for q in (.025, .975)], n=int(r[0][2].sum()))
    return o
def main(p):
    if p in ('b2n', 'b2f'):
        ds = 'nomad' if p == 'b2n' else 'fp'; return {n: bang(*he(m, 'val', ds)) for n, m in (('B-V1', ['Lp2tnd']), ('B-V2', ['Ld4', 'Ld4s1']), ('B-V3', V3))}
    if p == 't56':
        o = {}
        for n, m in (('B-V2', ['Ld4v', 'Ld4s1v']), ('base', ['Lfin4thad'] + V3[1:]), ('B-V3', V3), ('R1', V3[:1])): g, d = he(m, 'test', 'nomad'); o[n] = bang(g, d, nid(g, (10, 30, 50)), (20, 40))
        return o
    if p == 'boot_syn': return cap(V3, KSYN, 'test')
    if p == 'boot_raw': return cap(['V3synswa'], ['T13nbswa'], 'test')
    if p == 'boot_ft': return cap(['V3synbftswa'], ['V3syncftswa'], 'val', kcs={'10-50m': (10, 30, 50)})
    if p == 'boot_che': return {x: cap(['V3synbcheswa'], ['V3synbftswa'], x, nhom={'v20+v40': {20, 40}}, kcs={'10-50m': (10, 30, 50)}) for x in ('val', 'test')}
    if p == 'boot_v23': return cap(V3, ['Ld4v', 'Ld4s1v'], 'test', kcs={'moi_kc': (10, 30, 50, 70, 90), '10-50m': (10, 30, 50)})
    if p == 'boot_v12': return cap(['Ld4v', 'Ld4s1v'], ['Lp2tnd'], 'test', kcs={'moi_kc': (10, 30, 50, 70, 90)})
if __name__ == '__main__':
    p = sys.argv[1]; r = main(p); json.dump(r, open(f'kq_{p}.json', 'w'), indent=1); print(p, 'xong')
