"""Headless check: do all libs import, does the model load & predict,
and can we open the camera - WITHOUT launching the GUI loop."""
import numpy as np
print("numpy", np.__version__)
import cv2; print("opencv", cv2.__version__)
import mediapipe as mp; print("mediapipe", mp.__version__)
import tensorflow as tf; print("tensorflow", tf.__version__)

# load model + labels
with open("output/labels.txt", encoding="utf-8") as f:
    labels = [l.strip() for l in f if l.strip()]
it = tf.lite.Interpreter(model_path="output/fsl_model.tflite"); it.allocate_tensors()
ind, outd = it.get_input_details()[0], it.get_output_details()[0]

# predict on one REAL dataset sample (label 'A' region)
obj = np.load("MediaPipe-FSL-Alphabet/FSL_img_dataset_MediaPipe_24classes.npy",
              allow_pickle=True).item()
vec = None; true = None
for d, t in zip(obj["data"], obj["target"]):
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        vec, true = v, str(t); break
it.set_tensor(ind["index"], vec.reshape(ind["shape"]).astype(np.float32)); it.invoke()
p = it.get_tensor(outd["index"])[0]
print(f"sample predict: true={true} pred={labels[int(p.argmax())]} conf={p.max()*100:.1f}%")

# MediaPipe Hands can instantiate?
with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1) as h:
    print("MediaPipe Hands OK")

# camera availability (open + grab 1 frame + release; no window)
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ok, frame = cap.read()
    print("camera OK, frame shape:", None if frame is None else frame.shape)
    cap.release()
else:
    print("camera NOT available (index 0) - script will still work if you plug one in")
print("SMOKE TEST PASSED")
