"""
SaLinKamay - FSL Alphabet Trainer (local, fixed version)

Trains a hand-landmark classifier on the ji-chani MediaPipe-FSL-Alphabet
pre-extracted features and exports fsl_model.tflite + labels.txt for mobile.

Fixes vs. the original notebook:
  - The .npy is a 0-dim object array wrapping a dict {data, target, path},
    NOT a (classes, samples, 63) array. Load via .item().
  - ~1,033 samples have no detected hand (length-1 NaN). Filter them out.
  - Labels come from `target` (ground-truth letters), NOT from
    predicted_labels_linear_24classes.npy (those are SVM *predictions*).
"""
import os, numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

BASE = "MediaPipe-FSL-Alphabet"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)

# ---------- Load & clean ----------
obj = np.load(os.path.join(BASE, "FSL_img_dataset_MediaPipe_24classes.npy"),
              allow_pickle=True).item()
raw_data, raw_target = obj["data"], obj["target"]

X, y_str = [], []
dropped = 0
for d, t in zip(raw_data, raw_target):
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        X.append(v); y_str.append(str(t))
    else:
        dropped += 1

X = np.asarray(X, dtype="float32")
labels = sorted(set(y_str))                      # 24 letters, alphabetical
label_to_idx = {l: i for i, l in enumerate(labels)}
y = np.asarray([label_to_idx[s] for s in y_str], dtype="int64")

print(f"Loaded {len(X)} valid samples (dropped {dropped} with no hand detected)")
print(f"{len(labels)} classes: {labels}")
print(f"Feature dim: {X.shape[1]}")

# ---------- Split ----------
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# ---------- Model ----------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(labels), activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True),
]
model.fit(Xtr, ytr, validation_split=0.1, epochs=80, batch_size=32,
          callbacks=callbacks, verbose=2)

# ---------- Evaluate ----------
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"\n>>> Test accuracy: {acc:.4f}")
yp = np.argmax(model.predict(Xte, verbose=0), axis=1)
print(classification_report(yte, yp, target_names=labels))
print("Confusion matrix:")
print(confusion_matrix(yte, yp))

# ---------- Export ----------
model.save(os.path.join(OUTPUT_DIR, "fsl_model.keras"))
tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()
with open(os.path.join(OUTPUT_DIR, "fsl_model.tflite"), "wb") as f:
    f.write(tfl)
with open(os.path.join(OUTPUT_DIR, "labels.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
print(f"\nDone! Wrote to {OUTPUT_DIR}/:")
print("  fsl_model.keras, fsl_model.tflite, labels.txt")
