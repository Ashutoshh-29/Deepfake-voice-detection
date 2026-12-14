"""Small helpers for train_improved.py (numpy and scikit-learn only)."""
import random

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_curve


def pick_clips(items, n_real, n_fake, seed=42):
    """Choose n_real genuine and n_fake spoofed clips at random (same sampling idea as train.py)."""
    rng = random.Random(seed)
    real = [i for i in items if i[1] == 0]
    fake = [i for i in items if i[1] == 1]
    rng.shuffle(real)
    rng.shuffle(fake)
    return real[:n_real] + fake[:n_fake]


def split_windows(y, window=64000, max_windows=5):
    """Cut audio into consecutive 4 s windows (at most 5), the same rule main.py uses."""
    chunks = [y[i:i + window] for i in range(0, len(y), window)][:max_windows]
    if len(chunks) > 1 and len(chunks[-1]) < window // 2:
        chunks = chunks[:-1]
    return chunks


def eer_and_threshold(y_true, scores):
    """Equal Error Rate and the score threshold where it happens."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    t = float(thr[i])
    return float((fpr[i] + fnr[i]) / 2), (t if np.isfinite(t) else 0.5)


def metrics_at(y_true, scores, threshold=0.5):
    """Accuracy, precision, recall, F1 and confusion matrix (fake = positive class)."""
    pred = (np.asarray(scores) > threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(p), "recall": float(r), "f1": float(f1), "confusion_matrix": cm.tolist()}
