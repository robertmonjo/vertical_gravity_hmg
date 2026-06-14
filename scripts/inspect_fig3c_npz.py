import numpy as np, csv

d = np.load("outputs/fig3c_hmg_common_s_mc100_curves.npz", allow_pickle=True)
print("Keys:", list(d.keys()))
for k in list(d.keys()):
    print(" ", k, d[k].shape)

det = list(csv.DictReader(open("outputs/fig3c_hmg_common_s_mc100_detail.csv")))
print("detail cols:", list(det[0].keys()))
for row in det[:5]:
    print("  s=%s  chi2_nu=%s" % (row["s"], row["chi2_nu"]))
