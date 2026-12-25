import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
E = pd.read_pickle("code/E2.pkl")
I = pd.read_csv("z1/thong_ke/anh.csv.gz", low_memory=False)
I = I[I.source == "nomad"].set_index("file")[["bright", "contrast", "sat", "colorful", "green", "sharp", "edges", "entropy"]].add_prefix("img_")
E = E.join(I, on="file")
E["logsize"] = np.log2(E.size1920.clip(lower=1)); E["dLs"] = (E.L_in - E.L_ring); E["absdL"] = E.dLs.abs()
E["da"] = E.a_in - E.a_ring; E["db"] = E.b_in - E.b_ring; E["sharp_ratio"] = np.log((E.sharp_in + 1) / (E.sharp_ring + 1)); E["edge_diff"] = E.edge_in - E.edge_ring
E["aspect"] = np.nan
E["cdist"] = np.hypot(E.cx - 0.5, E.cy - 0.5)
E.to_pickle("code/E3.pkl")
base = ["logsize", "vis_raw"]
sets = {"size+vis": base,
        "+dist": base + ["dist"],
        "+contrast (dL,dE,absdL)": base + ["dL", "dE", "absdL", "dLs", "da", "db"],
        "+person colour (L,a,b in)": base + ["L_in", "a_in", "b_in"],
        "+background (ring L,a,b,std,edge,sharp,green)": base + ["L_ring", "a_ring", "b_ring", "ring_std", "edge_ring", "sharp_ring", "green_ring"],
        "+frame stats": base + ["img_bright", "img_contrast", "img_sat", "img_colorful", "img_green", "img_sharp", "img_edges", "img_entropy"],
        "+position": base + ["cx", "cy", "cdist"],
        "all": base + ["dist", "dL", "dE", "absdL", "dLs", "da", "db", "L_in", "a_in", "b_in", "in_std", "sharp_in", "edge_in", "L_ring", "a_ring", "b_ring", "ring_std", "edge_ring", "sharp_ring", "green_ring", "img_bright", "img_contrast", "img_sat", "img_colorful", "img_green", "img_sharp", "img_edges", "img_entropy", "cx", "cy"]}
D = E.dropna(subset=sets["all"]).copy()
print("n", len(D), "actors", D.actor.nunique(), "det rate", D.det.mean().round(3))
gkf = GroupKFold(n_splits=10)
def cv_auc(cols, model="gb", sub=None):
    d = D if sub is None else D[sub]
    pred = np.zeros(len(d))
    for tr, te in gkf.split(d, d.det, d.actor):
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08) if model == "gb" else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        m.fit(d.iloc[tr][cols], d.iloc[tr].det); pred[te] = m.predict_proba(d.iloc[te][cols])[:, 1]
    return roc_auc_score(d.det, pred)
print("AUC dự đoán 'model L phát hiện được' (CV bỏ nguyên actor, 30 actor val+test):")
for k, c in sets.items():
    print(f"  {k:55s} GB {cv_auc(c):.3f} | LR {cv_auc(c, 'lr'):.3f}")
vis = D.vis_raw >= 70
print("Chỉ người thấy >= 70 %:")
for k, c in sets.items():
    print(f"  {k:55s} GB {cv_auc(c, sub=vis):.3f} | LR {cv_auc(c, 'lr', sub=vis):.3f}")
