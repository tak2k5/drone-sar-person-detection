import sys; sys.path.insert(0, ".")
from evlib import *
ims_t, gts_t, L = load_test()
R = pickle.load(open("test_parts.pkl", "rb"))
print(list(R.keys()))
acts_t = sorted({im["actor"] for im in ims_t.values()})
def byt(Rk, dist):
    d = defaultdict(list)
    for i, im in ims_t.items():
        if im["distance_m"] in dist: d[im["actor"]].append(Rk[i])
    return d
for nm, dist in (("10-30", (10, 30)),):
    print("TEST", nm, "joint_v4@3840 - nomad_v4@3840", boot_diff(byt(R["joint_v4@3840"], dist), byt(R["nomad_v4@3840"], dist), acts_t, B=1000))
    print("TEST", nm, "S3@1920f - nomad_v4@3840", boot_diff(byt(R["S3@1920f"], dist), byt(R["nomad_v4@3840"], dist), acts_t, B=1000))
