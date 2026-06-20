"""
Shared landmark preprocessing for SaLinKamay.

CRITICAL: training, testing, and live webcam inference must ALL use the same
normalization, or accuracy collapses. Import normalize_landmarks() everywhere.

normalize_landmarks makes the 63-dim hand vector invariant to:
  - WHERE the hand is in the frame  (subtract the wrist -> translation invariant)
  - HOW BIG the hand is             (divide by hand size  -> scale invariant)
Orientation is intentionally preserved, because hand orientation distinguishes
several FSL letters.
"""
import numpy as np

N_LANDMARKS = 21


def normalize_landmarks(vec63):
    """(63,) raw MediaPipe landmarks -> (63,) translation+scale-normalized."""
    pts = np.asarray(vec63, dtype=np.float32).reshape(N_LANDMARKS, 3)
    pts = pts - pts[0]                              # wrist -> origin
    scale = np.max(np.linalg.norm(pts, axis=1))    # farthest point distance
    if scale > 1e-6:
        pts = pts / scale
    return pts.reshape(-1)


def augment_landmarks(norm_vec63, rng, max_rot_deg=15.0, noise_std=0.02):
    """Training-time augmentation on an ALREADY-normalized vector.
    Adds small in-plane rotation (hand tilt) and jitter (signer/camera noise)."""
    pts = np.asarray(norm_vec63, dtype=np.float32).reshape(N_LANDMARKS, 3).copy()
    theta = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    c, s = np.cos(theta), np.sin(theta)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    pts[:, 0] = c * x - s * y                       # rotate in xy plane
    pts[:, 1] = s * x + c * y
    pts += rng.normal(0.0, noise_std, pts.shape).astype(np.float32)
    return pts.reshape(-1)
