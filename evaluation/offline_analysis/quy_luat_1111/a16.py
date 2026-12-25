import sys; sys.path.insert(0, "/tmp/claude-0/-home-user/6abf96cd-06a3-5023-85a3-8ff800d75b85/scratchpad/m22/code")
from sheet import *
D = pd.read_pickle("code/Dan.pkl")
M2 = pd.read_csv("z2/muc_luc.csv.gz", low_memory=False)
R = M2[M2.cat == "crop_nomad_train"].copy()
rng = np.random.default_rng(0)
def pick(df, n): return df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]
for d in ("30", "50"):
    rows = []
    real = R[(R.dist == int(d)) & (R.vis_raw >= 70)]
    rows.append(pick(real, 12).assign(tag="THAT"))
    rows.append(pick(D[(D.set == "dan2") & (D.dist == d) & (D.vis >= 70)], 12).assign(tag="dan2"))
    rows.append(pick(D[(D.set == "dan3") & (D.kind == "same") & (D.masked == False) & (D.dist == d) & (D.vis >= 70)], 12).assign(tag="d3same-hop"))
    rows.append(pick(D[(D.set == "dan3") & (D.kind == "alt") & (D.dist == d) & (D.vis >= 70)], 12).assign(tag="d3alt-mask"))
    rows.append(pick(D[(D.set == "dan3") & (D.kind == "fp") & (D.dist == d) & (D.vis >= 70)], 12).assign(tag="d3fp-mask"))
    r = pd.concat(rows)
    def root_of(x): return "z2" if x.tag == "THAT" else "z3"
    # sheet() dùng một root: ghép tay
    tiles = []
    for _, x in r.iterrows():
        a = cv2.imread(f"{root_of(x)}/{x['crop']}"); a = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(a, (0, 0), (a.shape[1], 13), (0, 0, 0), -1); cv2.putText(a, f"{x.tag} {d}m", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(a)
    ncol = 12; h, w = tiles[0].shape[:2]; nrow = (len(tiles) + ncol - 1) // ncol
    S = np.zeros((nrow * h, ncol * w, 3), np.uint8)
    for i, t in enumerate(tiles): S[(i // ncol) * h:(i // ncol + 1) * h, (i % ncol) * w:(i % ncol + 1) * w] = t
    cv2.imwrite(f"sheets/dan_vs_real_{d}m.jpg", S, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(S.shape)
