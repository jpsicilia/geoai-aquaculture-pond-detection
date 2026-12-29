"""Challenge metric: 0.6 * F1 (fixed 0.5 threshold) + 0.4 * ROC-AUC."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

THRESHOLD = 0.5


def challenge_score(y_true, proba) -> tuple[float, float, float]:
    """Return (score, F1, ROC-AUC). F1 uses ``proba >= 0.5`` as the positive class."""
    proba = np.asarray(proba)
    f1 = f1_score(y_true, (proba >= THRESHOLD).astype(int))
    auc = roc_auc_score(y_true, proba)
    return 0.6 * f1 + 0.4 * auc, f1, auc
