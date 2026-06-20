"""
SaLinKamay - Live FSL letter recognition + word builder.

Show an FSL letter with one hand; HOLD it steady to "type" it. Letters
accumulate into a word/sentence shown at the bottom of the screen.

How typing works:
    - Hold a confident sign steady for HOLD_SECONDS -> the letter is committed.
    - A ring/bar fills up while you hold, so you can see when it will lock.
    - To type the SAME letter twice (e.g. "LL"), drop your hand briefly
      between the two signs.
    - Pause (hand away) for SPACE_SECONDS -> a space is auto-inserted.

Preprocessing note: feeds RAW MediaPipe landmarks (21 x,y,z = 63) straight
to the model, matching how the dataset was built (verified).

Controls:
    q / ESC    quit
    space      type a space manually
    backspace  delete last character
    c          clear all text
    f          toggle mirror (display only)

Covers the 24 STATIC letters (A-Y, no J/Z, which are motion signs).
"""
import os, time, numpy as np, cv2, mediapipe as mp
from fsl_preprocess import normalize_landmarks

try:
    from ai_edge_litert.interpreter import Interpreter   # standalone LiteRT (no full TF)
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

OUTPUT_DIR = "output"

# ---- tunables ----
COMMIT_CONF   = 0.70   # min confidence for a sign to count toward typing
HOLD_SECONDS  = 0.80   # how long to hold a sign steady before it commits
SPACE_SECONDS = 1.50   # hand-away time that auto-inserts a space
SHOW_CONF     = 0.50   # below this we show the letter as "unsure"

# ---------- Load labels + model ----------
with open(os.path.join(OUTPUT_DIR, "labels.txt"), encoding="utf-8") as f:
    labels = [l.strip() for l in f if l.strip()]

interp = Interpreter(model_path=os.path.join(OUTPUT_DIR, "fsl_model.tflite"))
interp.allocate_tensors()
in_det  = interp.get_input_details()[0]
out_det = interp.get_output_details()[0]

def predict(vec63):
    x = np.asarray(vec63, dtype=np.float32).reshape(in_det["shape"])
    interp.set_tensor(in_det["index"], x)
    interp.invoke()
    p = interp.get_tensor(out_det["index"])[0]
    i = int(np.argmax(p))
    return labels[i], float(p[i])

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam (index 0).")

# ---- typing state ----
sentence       = ""
hold_letter    = None     # letter currently being held
hold_start     = 0.0      # when the current hold began
committed_lock = None     # last committed letter; must clear before re-commit
last_hand_time = time.time()
mirror = True


def wrap_text(text, font, scale, thick, max_w):
    """Greedy word/char wrap so the sentence fits the window width."""
    if not text:
        return [""]
    lines, cur = [], ""
    for ch in text:
        test = cur + ch
        (w, _), _ = cv2.getTextSize(test, font, scale, thick)
        if w > max_w and cur:
            lines.append(cur); cur = ch
        else:
            cur = test
    lines.append(cur)
    return lines[-3:]  # show last 3 lines max


print("Webcam running. Hold a sign to type it. 'q' to quit.")
with mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                    min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)

        label, conf, lm = None, 0.0, None
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            vec = np.array([[p.x, p.y, p.z] for p in lm.landmark],
                           dtype=np.float32).flatten()
            label, conf = predict(normalize_landmarks(vec))

        # ---- typing state machine ----
        hold_progress = 0.0
        if label is not None and conf >= COMMIT_CONF:
            last_hand_time = now
            if label == hold_letter:
                hold_progress = min(1.0, (now - hold_start) / HOLD_SECONDS)
                if hold_progress >= 1.0 and label != committed_lock:
                    sentence += label
                    committed_lock = label
            else:
                hold_letter = label
                hold_start = now
        else:
            # hand gone / low conf -> reset hold; allow same letter again
            hold_letter = None
            committed_lock = None
            if (now - last_hand_time) >= SPACE_SECONDS and sentence and not sentence.endswith(" "):
                sentence += " "

        # ---------- draw ----------
        disp = cv2.flip(frame, 1) if mirror else frame
        h, w = disp.shape[:2]

        if lm is not None:
            if mirror:
                for p in lm.landmark:
                    p.x = 1.0 - p.x
            mp_draw.draw_landmarks(
                disp, lm, mp_hands.HAND_CONNECTIONS,
                mp_style.get_default_hand_landmarks_style(),
                mp_style.get_default_hand_connections_style())

        # top bar: current prediction + hold progress
        cv2.rectangle(disp, (0, 0), (w, 60), (30, 30, 30), -1)
        if label is not None and conf >= SHOW_CONF:
            color = (0, 220, 0) if conf >= COMMIT_CONF else (0, 165, 255)
            cv2.putText(disp, f"{label}  {conf*100:4.1f}%", (15, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
            # hold progress bar
            if hold_progress > 0:
                bx0, bx1, by = 230, 230 + 220, 30
                cv2.rectangle(disp, (bx0, by - 12), (bx1, by + 12), (90, 90, 90), 2)
                cv2.rectangle(disp, (bx0, by - 12),
                              (bx0 + int(220 * hold_progress), by + 12),
                              (0, 220, 0), -1)
        elif label is not None:
            cv2.putText(disp, f"{label}? {conf*100:4.1f}%", (15, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3, cv2.LINE_AA)
        else:
            cv2.putText(disp, "no hand", (15, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 60, 220), 3, cv2.LINE_AA)

        # bottom panel: the typed sentence (with blinking cursor)
        font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
        cursor = "_" if int(now * 2) % 2 == 0 else " "
        lines = wrap_text(sentence + cursor, font, fs, ft, w - 30)
        panel_h = 25 + 38 * len(lines)
        overlay = disp.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), (20, 20, 20), -1)
        disp = cv2.addWeighted(overlay, 0.65, disp, 0.35, 0)
        cv2.putText(disp, "Text:", (12, h - panel_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        for i, ln in enumerate(lines):
            cv2.putText(disp, ln, (15, h - panel_h + 55 + i * 38),
                        font, fs, (255, 255, 255), ft, cv2.LINE_AA)
        cv2.putText(disp, "q=quit  space  backspace  c=clear  f=mirror",
                    (15, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        cv2.imshow("SaLinKamay - Live FSL", disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('f'):
            mirror = not mirror
        elif key == 32:                      # space
            if sentence and not sentence.endswith(" "):
                sentence += " "
        elif key in (8, 127):                # backspace / delete
            sentence = sentence[:-1]
        elif key == ord('c'):                # clear
            sentence = ""

cap.release()
cv2.destroyAllWindows()
print("Final text:", repr(sentence))
print("Closed.")
