import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_classification_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fnr = (fn / (fn + tp) * 100.0) if (fn + tp) > 0 else 0.0

    return {
        "Accuracy": round(acc, 2),
        "Precision": round(prec, 2),
        "Recall": round(rec, 2),
        "F1": round(f1, 2),
        "FNR": round(fnr, 2),
    }


def count_parameters_and_size(model):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = (params * 4) / (1024 ** 2)  # 32-bit float equivalent
    return round(params / 1e6, 3), round(size_mb, 3)
