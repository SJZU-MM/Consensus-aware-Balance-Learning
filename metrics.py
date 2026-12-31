import torch

from data import CLASSES


def prf(tp, fp, fn):
    def percent(n, d):
        return 100 * n / d if d else 0.0

    return percent(tp, tp + fp), percent(tp, tp + fn), percent(2 * tp, 2 * tp + fp + fn)


def evaluate(labels, predicted):
    bins = torch.bincount(3 * labels + predicted, minlength=9)
    matrix = bins.reshape(3, 3).tolist()
    counts = []
    for i in range(3):
        tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        fn = sum(matrix[i]) - tp
        counts.append((tp, fp, fn))
    classes = [prf(*c) for c in counts]
    macro = [sum(column) / 3 for column in zip(*classes)]
    # Primary Micro excludes rows with ground truth Others.
    tp = counts[0][0] + counts[2][0]
    fn = counts[0][2] + counts[2][2]
    fp = matrix[0][2] + matrix[2][0]
    micro = prf(tp, fp, fn)
    metrics = {"Accuracy": 100 * sum(c[0] for c in counts) / len(labels)}
    for prefix, values in (("Micro", micro), ("Macro", macro)):
        for key, value in zip(("Precision", "Recall", "F1"), values):
            metrics[f"{prefix}-{key}"] = value
    for name, values in zip(CLASSES, classes):
        metrics[f"{name.title()} F1"] = values[2]
    # Also expose the alternative that counts target predictions on Others.
    alternative = prf(tp, fp + matrix[1][0] + matrix[1][2], fn)
    return {"cm": matrix, "metrics": metrics, "alt_micro": alternative}


@torch.inference_mode()
def predict(model, video):
    model.eval()
    logits = torch.cat([model(batch) for batch in video.split(16)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite classification scores")
    return logits
