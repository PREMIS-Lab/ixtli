"""Slide-level classification metrics.

Probabilities are an array [n_slides, n_classes]. For two classes, AUROC and average
precision are those of class 1. For more, they are the macro averages of the one-vs-rest
scores over the classes present in the labels, which equals scikit-learn's ``ovr`` macro
average when every class is present.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)


def _one_vs_rest(fn, y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return float('nan')
    if p.shape[1] == 2:
        return float(fn(y, p[:, 1]))
    return float(np.mean([fn(y == c, p[:, c]) for c in np.unique(y)]))


def auroc(y, p):
    """AUROC of class 1 for two classes, macro one-vs-rest otherwise; nan if undefined."""
    return _one_vs_rest(roc_auc_score, y, np.asarray(p))


def auprc(y, p):
    """Average precision, with the same averaging as :func:`auroc`."""
    return _one_vs_rest(average_precision_score, y, np.asarray(p))


def summary(y, p):
    """AUROC, AUPRC, accuracy, balanced accuracy and macro F1 of one set of predictions."""
    y, p = np.asarray(y), np.asarray(p)
    pred = p.argmax(1)
    return {'auroc': auroc(y, p), 'auprc': auprc(y, p),
            'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'f1_macro': float(f1_score(y, pred, average='macro'))}
