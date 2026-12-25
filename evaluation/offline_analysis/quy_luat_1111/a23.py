import glob, cv2, numpy as np, re, itertools
from collections import defaultdict
clips = defaultdict(list)
for p in sorted(glob.glob("z1/khung_nomad_val/**/*.jpg", recursive=True)):
    m = re.search(r"(Actor\d+_a\d+)_f(\d+)", p); clips[m.group(1)].append((int(m.group(2)), p))
res = []
for c, fr in clips.items():
    ims = [(f, cv2.resize(cv2.imread(p, 0), (240, 135), interpolation=cv2.INTER_AREA).astype(np.float32)) for f, p in fr]
    cc = []
    for (f1, a), (f2, b) in itertools.combinations(ims, 2):
        a0, b0 = a - a.mean(), b - b.mean(); cc.append(float((a0 * b0).sum() / np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum())))
    res.append((c, len(ims), min(f for f, _ in ims), max(f for f, _ in ims), round(float(np.median(cc)), 3), round(min(cc), 3)))
import pandas as pd
R = pd.DataFrame(res, columns=["clip", "n", "fmin", "fmax", "ncc_med", "ncc_min"])
print(R.ncc_med.describe().round(3).to_dict()); print("clip có tương quan trung vị < 0,8:", (R.ncc_med < 0.8).sum(), "/", len(R))
print(R.sort_values("ncc_med").head(12).to_string())
