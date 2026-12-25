import sys; sys.path.insert(0, ".")
from evlib import *
ims, gts, L = load_test()
R = pickle.load(open("test_parts.pkl", "rb"))
VV = pickle.load(open("val_parts.pkl", "rb"))
V, vims = VV["V"], VV["vims"]
def tab(name, ims, Rk):
    locs = sorted({im["location"] for im in ims.values()})
    print(f"\n{name}")
    for grp in (("Paintball",), tuple(l for l in locs if l != "Paintball")):
        line = []
        for dist in ((10,), (30,), (50,), (70,), (90,), (10, 30), (50, 70, 90)):
            s = [i for i, im in ims.items() if im["location"] in grp and im["distance_m"] in dist]
            line.append(f"{'-'.join(map(str,dist))}:{ap_parts([Rk[i] for i in s]):5.1f}" if s else "")
        nact = len({im['actor'] for im in ims.values() if im['location'] in grp})
        print(f"  {'Paintball' if grp==('Paintball',) else 'khác Paintball':15} ({nact} actor) " + " ".join(line))
tab("TEST S3@1920f", ims, R["S3@1920f"])
tab("VAL S3@1920f", vims, V["S3@1920f"])
tab("TEST joint_v4@3840", ims, R["joint_v4@3840"])
tab("VAL joint_v4@1920f", vims, V["joint_v4@1920f"])
# cỡ người theo vị trí, test vs val (px @1920, trung vị) ở 50-90 m
import numpy as np
for nm, I, G in (("test", ims, gts),):
    for grp in ("Paintball", "khác"):
        hs = [a["bbox"][3]*1920/5472 for i, im in I.items() if im["distance_m"] in (50, 70, 90) and ((im["location"] == "Paintball") == (grp == "Paintball")) for a in G[i] if not a["iscrowd"]]
        print(nm, grp, "cao trung vị 50-90 m", round(float(np.median(hs)), 1), len(hs))
