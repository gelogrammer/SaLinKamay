import numpy as np, os
from collections import Counter

base = "MediaPipe-FSL-Alphabet"
obj = np.load(os.path.join(base, "FSL_img_dataset_MediaPipe_24classes.npy"), allow_pickle=True).item()
data, target, path = obj["data"], obj["target"], obj["path"]
print("data: type", type(data), "len", len(data))
print("target: type", type(target), "len", len(target))
print("path: type", type(path), "len", len(path))

# element length distribution in data
lens = Counter(len(np.ravel(d)) for d in data)
print("\ndata element length distribution:", dict(lens))

# show a few targets and paths
t = np.asarray(target)
print("\ntarget dtype:", t.dtype, "sample:", t[:10])
u, c = np.unique(t, return_counts=True)
print("n unique targets:", len(u))
print("target unique:", u)
print("counts:", dict(zip([str(x) for x in u], [int(x) for x in c])))

print("\npath samples:")
for p in list(path)[:5]:
    print("  ", p)

# first non-empty data element
for d in data:
    r = np.ravel(d)
    if len(r) > 0:
        print("\nfirst non-empty feature len:", len(r), "values[:6]:", np.asarray(r[:6], dtype=float))
        break
