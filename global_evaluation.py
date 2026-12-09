from typing import Any, Dict, List, Sequence

def _metric_counts(cm: List[List[int]], classes: Sequence[int]) -> Dict[str, Any]:
    classes = list(classes)
    support = {str(y): sum(cm[y]) for y in classes}
    if any(value <= 0 for value in support.values()):
        raise RuntimeError("Model evaluation cohort lacks an active class")
    predicted = [sum(cm[y][p] for y in classes) for p in range(len(cm))]
    recall = {str(y): cm[y][y] / support[str(y)] for y in classes}
    f1 = [2.0 * cm[y][y] / (support[str(y)] + predicted[y]) for y in classes]
    total = sum(support.values())
    correct = sum(cm[y][y] for y in classes)
    return dict(ba=sum(recall.values()) / len(classes),
                macro_f1=sum(f1) / len(f1),
                min_recall=min(recall.values()),
                accuracy=correct / total,
                correct=correct, total=total, recall=recall,
                support=support, supported_classes=list(classes),
                confusion_matrix=cm)
