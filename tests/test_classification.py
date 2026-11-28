from classification.classification import confusion, precision_recall_f1, roc_auc


def test_confusion_and_prf():
    y, p = [1, 0, 1, 0], [1, 0, 0, 0]
    assert confusion(y, p) == {"tp": 1, "fp": 0, "fn": 1, "tn": 2}
    result = precision_recall_f1(y, p)
    assert round(result["precision"], 3) == 1.0
    assert round(result["recall"], 3) == 0.5


def test_auc_perfect_and_random():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
