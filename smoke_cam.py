"""Headless check for the CAM venv: mediapipe solutions + LiteRT + camera."""
import numpy as np
print("numpy", np.__version__)
import cv2; print("opencv", cv2.__version__)
import mediapipe as mp; print("mediapipe", mp.__version__, "| has solutions:", hasattr(mp, "solutions"))
mh = mp.solutions.hands  # lazy attribute access (NOT `import mediapipe.solutions.hands`)
print("Hands class:", mh.Hands is not None)
from ai_edge_litert.interpreter import Interpreter; print("LiteRT Interpreter OK")

with open("output/labels.txt", encoding="utf-8") as f:
    labels = [l.strip() for l in f if l.strip()]
it = Interpreter(model_path="output/fsl_model.tflite"); it.allocate_tensors()
ind, outd = it.get_input_details()[0], it.get_output_details()[0]

obj = np.load("MediaPipe-FSL-Alphabet/FSL_img_dataset_MediaPipe_24classes.npy",
              allow_pickle=True).item()
correct = total = 0
for d, t in zip(obj["data"], obj["target"]):
    v = np.ravel(np.asarray(d, dtype="float32"))
    if v.shape[0] == 63 and np.all(np.isfinite(v)):
        it.set_tensor(ind["index"], v.reshape(ind["shape"]).astype(np.float32)); it.invoke()
        p = it.get_tensor(outd["index"])[0]
        correct += labels[int(p.argmax())] == str(t); total += 1
        if total >= 500: break
print(f"LiteRT sanity on 500 samples: {correct}/{total} correct ({correct/total*100:.1f}%)")

with mh.Hands(static_image_mode=True, max_num_hands=1) as h:
    print("MediaPipe Hands instantiated OK")

cap = cv2.VideoCapture(0)
if cap.isOpened():
    ok, frame = cap.read()
    print("camera OK, frame:", None if frame is None else frame.shape); cap.release()
else:
    print("camera NOT available at index 0 (plug one in before running webcam_test.py)")
print("CAM SMOKE TEST PASSED")
