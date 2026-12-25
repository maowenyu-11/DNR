import numpy as np

def candidate_labels(candidates, slate, observed_y, observed_mask):
    candidates = np.asarray(candidates)
    slate = np.asarray(slate)
    observed_y = np.asarray(observed_y)
    observed_mask = np.asarray(observed_mask, dtype=bool)
    assert candidates.ndim == slate.ndim == 2
    assert observed_y.shape == observed_mask.shape == slate.shape
    assert len(candidates) == len(slate) and candidates.shape[1] == 50
    assert np.all(np.diff(np.sort(candidates, axis=1), axis=1) > 0)
    assert np.isin(observed_y[observed_mask], [0, 1]).all()
    matches = candidates[:, :, None] == slate[:, None, :]
    matches &= observed_mask[:, None, :]
    assert np.all(matches.sum(axis=1)[observed_mask] == 1)
    assert np.all(matches.sum(axis=2) <= 1)
    labels = (matches * observed_y[:, None, :]).sum(axis=2).astype(np.float32)
    observed = matches.any(axis=2)
    assert np.all(labels[~observed] == 0)
    return (labels, observed)

def full_candidate_metrics(labels, predictions):
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    assert labels.shape == predictions.shape and labels.ndim == 2
    assert labels.shape[1] == 50 and len(labels) > 0
    assert np.isfinite(predictions).all() and np.isin(labels, [0, 1]).all()
    order = np.argsort(-predictions, axis=1, kind='stable')
    ranked = np.take_along_axis(labels, order, axis=1).astype(np.float64)
    ideal = -np.sort(-labels.astype(np.float64), axis=1)
    total = labels.sum(axis=1).astype(np.float64)
    results = {}
    for k in (1, 3, 6):
        rel = ranked[:, :k]
        hits = rel.sum(axis=1)
        precision = hits / k
        recall = np.divide(hits, total, out=np.zeros_like(hits), where=total > 0)
        discount = 1 / np.log2(np.arange(1, k + 1) + 1)
        dcg = rel @ discount
        idcg = ideal[:, :k] @ discount
        ndcg = np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)
        ap = (np.cumsum(rel, axis=1) / np.arange(1, k + 1) * rel).sum(axis=1)
        ap = np.divide(ap, total, out=np.zeros_like(ap), where=total > 0)
        positive = rel > 0
        mrr = np.where(positive.any(axis=1), 1 / (positive.argmax(axis=1) + 1), 0.0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(hits), where=precision + recall > 0)
        for name, value in [('HR', hits > 0), ('Precision', precision), ('Recall', recall), ('NDCG', ndcg), ('MAP', ap), ('MRR', mrr), ('F1', f1)]:
            results[f'{name}@{k}'] = float(np.mean(value))
        p, r = (results[f'Precision@{k}'], results[f'Recall@{k}'])
        results[f'paper_HR@{k}'] = p
        results[f'legacy_Precision@{k}'] = p
        results[f'paper_F1@{k}'] = 2 * p * r / (p + r) if p + r else 0.0
    results['AUC'] = float(roc_auc_score(labels.ravel(), predictions.ravel())) if np.unique(labels).size == 2 else None
    results['zero_positive_rows'] = int((total == 0).sum())
    results['rows'] = len(labels)
    results['evaluated_candidate_items'] = int(labels.size)
    return results
