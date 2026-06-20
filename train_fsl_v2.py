"""
SaLinKamay - FSL Alphabet Trainer v2 (position/scale-invariant + augmented).

Key change vs train_fsl.py: landmarks are normalized (wrist-centered,
size-scaled) via fsl_preprocess.normalize_landmarks, and the training set is
expanded with rotation/noise augmentation. This makes the model robust to
where the hand is, how big it is, and small tilt/jitter - i.e. far better
LIVE webcam accuracy.

Exports the SAME paths so test_tflite.py / webcam_test.py pick it up:
    output/fsl_model.tflite, output/labels.txt, output/fsl_model.keras
(Both of those scripts also call normalize_landmarks, so they stay consistent.)
"""
import os, numpy as np, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from fsl_preprocess import normalize_landmarks, augment_landmarks

BASE = "MediaPipe-FSL-Alphabet"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
N_AUG = 3                     # augmented copies per training sample
np.random.seed(SEED); tf.random.set_seed(SEED)
rng = np.random.default_rng(SEED)

# ---------- Load, clean, normalize ----------
obj = np.load(os.path.join(BASE, "FSL_img_dataset_MediaPipe_24classes.npy"),
              allow_pickle=True).item()
X, y_str, dropped = [], [], 0
for d, t in zip(obj["data"], obj["target"]):
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        X.append(normalize_landmarks(v)); y_str.append(str(t))
    else:
        dropped += 1
X = np.asarray(X, dtype="float32")
labels = sorted(set(y_str))
label_to_idx = {l: i for i, l in enumerate(labels)}
y = np.asarray([label_to_idx[s] for s in y_str], dtype="int64")
print(f"Loaded {len(X)} normalized samples (dropped {dropped}); {len(labels)} classes")

# ---------- Split BEFORE augmenting (no leakage) ----------
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# ---------- Augment training set only ----------
aug_X, aug_y = [Xtr], [ytr]
for _ in range(N_AUG):
    aug_X.append(np.stack([augment_landmarks(v, rng) for v in Xtr]))
    aug_y.append(ytr)
Xtr_aug = np.concatenate(aug_X).astype("float32")
ytr_aug = np.concatenate(aug_y)
# shuffle
perm = rng.permutation(len(Xtr_aug))
Xtr_aug, ytr_aug = Xtr_aug[perm], ytr_aug[perm]
print(f"Training samples after {N_AUG}x augmentation: {len(Xtr_aug)}")

# ---------- Model (slightly larger + BN for the bigger, noisier set) ----------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(labels), activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                     restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                         patience=5, min_lr=1e-5),
]
model.fit(Xtr_aug, ytr_aug, validation_split=0.1, epochs=120, batch_size=64,
          callbacks=callbacks, verbose=2)

# ---------- Evaluate on the clean (non-augmented) test set ----------
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"\n>>> Test accuracy (clean, normalized): {acc:.4f}")
yp = np.argmax(model.predict(Xte, verbose=0), axis=1)
print(classification_report(yte, yp, target_names=labels))

# ---------- Export ----------
model.save(os.path.join(OUTPUT_DIR, "fsl_model.keras"))
tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()
with open(os.path.join(OUTPUT_DIR, "fsl_model.tflite"), "wb") as f:
    f.write(tfl)
with open(os.path.join(OUTPUT_DIR, "labels.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(labels))
print(f"\nDone! Wrote normalized model to {OUTPUT_DIR}/ "
      f"(fsl_model.tflite, labels.txt, fsl_model.keras)")
