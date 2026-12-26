def calculate_fbeta_score(tp, fp, fn, beta=2):
    """Compute the F-beta score from confusion matrix counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    beta_squared = beta ** 2
    if precision == 0 and recall == 0:
        return 0
    return (1 + beta_squared) * (precision * recall) / (beta_squared * precision + recall)
