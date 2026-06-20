import numpy as np, os
obj = np.load("MediaPipe-FSL-Alphabet/FSL_img_dataset_MediaPipe_24classes.npy",
              allow_pickle=True).item()
vals = []
for d in obj["data"]:
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        vals.append(v)
V = np.asarray(vals)
print("valid samples:", V.shape)
print("global min/max:", V.min(), V.max())
print("mean/std:", V.mean(), V.std())
# reshape to (N,21,3) to inspect per-axis ranges and landmark0
R = V.reshape(-1, 21, 3)
print("landmark0 (wrist) mean xyz:", R[:, 0, :].mean(axis=0), " -> ~0 means wrist-subtracted")
print("x range:", R[:, :, 0].min(), R[:, :, 0].max())
print("y range:", R[:, :, 1].min(), R[:, :, 1].max())
print("z range:", R[:, :, 2].min(), R[:, :, 2].max())
# max norm per sample
norms = np.linalg.norm(R, axis=2)  # (N,21)
print("per-sample max landmark norm: mean", norms.max(axis=1).mean(),
      "min", norms.max(axis=1).min(), "max", norms.max(axis=1).max())
print("first sample first 9 vals:", V[0][:9])
