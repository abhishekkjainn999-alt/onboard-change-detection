def confusion(pred, truth):
    tp = (pred & truth).sum().item()
    fp = (pred & ~truth).sum().item()
    fn = (~pred & truth).sum().item()
    tn = (~pred & ~truth).sum().item()
    return tp, fp, fn, tn

def score(pred, truth, eps=1e-8):
    tp, fp, fn, tn = confusion(pred, truth)
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)
    accuracy  = (tp + tn) / (tp + fp + fn + tn)
    return {"precision": precision, "recall": recall, "f1": f1,
            "iou": iou, "accuracy": accuracy}