import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, f1_score

def compute_metrics(gt, scores):
    """
    gt: ground truth binary mask (H, W) or (H*W,)
    scores: anomaly scores (H, W) or (H*W,)
    """
    gt_flat = gt.ravel()
    scores_flat = scores.ravel()
    
    # Calculate ROC Curve & AUC
    fpr, tpr, thresholds = roc_curve(gt_flat, scores_flat)
    roc_auc = auc(fpr, tpr)
    
    # Calculate Precision-Recall Curve
    precision, recall, pr_thresholds = precision_recall_curve(gt_flat, scores_flat)
    
    # Find optimal threshold using F1 score
    best_f1 = 0
    best_thresh = 0
    best_precision = 0
    best_recall = 0
    
    # Grid search over thresholds to find max F1 score
    # Use a subset of thresholds to speed up computation if too many
    step = max(1, len(thresholds) // 200)
    for t in thresholds[::step]:
        pred = (scores_flat >= t).astype(int)
        f1 = f1_score(gt_flat, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
            best_precision = np.sum((pred == 1) & (gt_flat == 1)) / (np.sum(pred == 1) + 1e-12)
            best_recall = np.sum((pred == 1) & (gt_flat == 1)) / (np.sum(gt_flat == 1) + 1e-12)
            
    # Calculate False Alarm Rate (FAR) at best threshold
    # FAR = FP / (FP + TN) = FP / background_pixels
    pred_best = (scores_flat >= best_thresh).astype(int)
    fp = np.sum((pred_best == 1) & (gt_flat == 0))
    tn = np.sum((pred_best == 0) & (gt_flat == 0))
    far = fp / (fp + tn + 1e-12)
    
    # Detection Probability (Pd) at best threshold
    # Pd = TP / (TP + FN) = TP / anomalous_pixels
    tp = np.sum((pred_best == 1) & (gt_flat == 1))
    fn = np.sum((pred_best == 0) & (gt_flat == 1))
    pd = tp / (tp + fn + 1e-12)

    return {
        'auc': roc_auc,
        'f1': best_f1,
        'precision': best_precision,
        'recall': best_recall,
        'far': far,
        'pd': pd,
        'best_threshold': best_thresh,
        'fpr_curve': fpr.tolist(),
        'tpr_curve': tpr.tolist()
    }
