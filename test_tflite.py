"""
SaLinKamay - TFLite model tester / dataset player.

Loads the EXPORTED fsl_model.tflite (the artifact your mobile app ships),
then "plays" through random dataset samples one-by-one, feeding each 63-dim
landmark vector through the TFLite interpreter and showing:

    true letter | predicted letter | confidence | ✓/✗

Ends with an overall accuracy tally. This proves the deployable model works
end-to-end, independent of the Keras training graph.

Usage:
    python test_tflite.py            # play 30 random samples
    python test_tflite.py 100        # play 100 samples
    python test_tflite.py 100 0      # 100 samples, no delay (fast)
"""
import os, sys, time, numpy as np
from fsl_preprocess import normalize_landmarks

try:
    from ai_edge_litert.interpreter import Interpreter   # standalone LiteRT
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

BASE = "MediaPipe-FSL-Alphabet"
OUTPUT_DIR = "output"
N        = int(sys.argv[1]) if len(sys.argv) > 1 else 30
DELAY    = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08  # seconds per sample

# ---------- Load labels ----------
with open(os.path.join(OUTPUT_DIR, "labels.txt"), encoding="utf-8") as f:
    labels = [l.strip() for l in f if l.strip()]

# ---------- Load TFLite model ----------
interp = Interpreter(model_path=os.path.join(OUTPUT_DIR, "fsl_model.tflite"))
interp.allocate_tensors()
in_det  = interp.get_input_details()[0]
out_det = interp.get_output_details()[0]
print(f"Loaded fsl_model.tflite | input {in_det['shape']} -> output {out_det['shape']}")
print(f"{len(labels)} classes: {' '.join(labels)}\n")

def predict(vec63):
    x = np.asarray(vec63, dtype=np.float32).reshape(in_det["shape"])
    interp.set_tensor(in_det["index"], x)
    interp.invoke()
    probs = interp.get_tensor(out_det["index"])[0]
    i = int(np.argmax(probs))
    return labels[i], float(probs[i])

# ---------- Load & clean dataset (same filtering as training) ----------
obj = np.load(os.path.join(BASE, "FSL_img_dataset_MediaPipe_24classes.npy"),
              allow_pickle=True).item()
samples = []  # (vec63, true_letter)
for d, t in zip(obj["data"], obj["target"]):
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        samples.append((normalize_landmarks(v), str(t)))

rng = np.random.default_rng(7)
picks = rng.choice(len(samples), size=min(N, len(samples)), replace=False)

# ---------- Play ----------
print(f"{'#':>4}  {'true':^5} {'pred':^5} {'conf':>7}   result")
print("-" * 38)
correct = 0
for n, idx in enumerate(picks, 1):
    vec, true = samples[idx]
    pred, conf = predict(vec)
    ok = pred == true
    correct += ok
    mark = "OK " if ok else "XX "
    print(f"{n:>4}  {true:^5} {pred:^5} {conf*100:6.1f}%   {mark}{'' if ok else '  <-- miss'}")
    if DELAY:
        time.sleep(DELAY)

acc = correct / len(picks)
print("-" * 38)
print(f"Correct: {correct}/{len(picks)}   Accuracy: {acc*100:.1f}%")
print("TFLite model is working." if acc > 0.9 else "Low accuracy - investigate.")
