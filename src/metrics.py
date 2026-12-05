import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

def compute_patient_utility(labels, preds):
    """Official PhysioNet 2019 utility score for a single patient."""
    dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn = -12, -6, 3.0, 1.0, -2.0, -0.05, 0.0
    labels, preds = np.asarray(labels, dtype=int), np.asarray(preds, dtype=int)
    is_septic = bool(np.any(labels == 1))
    t_sepsis = (int(np.argmax(labels == 1)) - dt_optimal) if is_septic else 0
    m_1 = max_u_tp / (dt_optimal - dt_early); b_1 = -m_1 * dt_early
    m_2 = -max_u_tp / (dt_late - dt_optimal); b_2 = -m_2 * dt_late
    m_3 = min_u_fn / (dt_late - dt_optimal); b_3 = -m_3 * dt_optimal
    u = np.zeros(len(labels), dtype=float)
    for t in range(len(labels)):
        if is_septic:
            dt = t - t_sepsis
            if dt <= dt_late:
                if preds[t] == 1:
                    u[t] = max(m_2 * dt + b_2, u_fp) if dt >= dt_optimal else max(m_1 * dt + b_1, u_fp)
                else:
                    u[t] = (m_3 * dt + b_3) if dt >= dt_optimal else 0.0
        else:
            u[t] = u_fp if preds[t] == 1 else u_tn
    return float(np.sum(u))
def compute_normalized_utility(labels_list, preds_list):
    """Normalize utility between 0 (inaction) and 1 (optimal policy)."""
    observed_u, inaction_u, optimal_u, dt_early, dt_optimal, dt_late = 0.0, 0.0, 0.0, -12, -6, 3.0
    for labels, preds in zip(labels_list, preds_list):
        labels, preds = np.asarray(labels, dtype=int), np.asarray(preds, dtype=int)
        observed_u += compute_patient_utility(labels, preds)
        inaction_u += compute_patient_utility(labels, np.zeros(len(labels), dtype=int))
        opt_preds = np.zeros(len(labels), dtype=int)
        if np.any(labels == 1):
            t_sepsis = int(np.argmax(labels == 1)) - dt_optimal
            for t in range(len(labels)):
                if dt_early <= (t - t_sepsis) <= dt_late: opt_preds[t] = 1
        optimal_u += compute_patient_utility(labels, opt_preds)
    return 0.0 if optimal_u == inaction_u else (observed_u - inaction_u) / (optimal_u - inaction_u)
def find_best_threshold(labels_list, probs_list):
    best_th, best_u = 0.5, -999.0
    for th in np.linspace(0.02, 0.50, 49):
        u = compute_normalized_utility(labels_list, [(p >= th).astype(int) for p in probs_list])
        if u > best_u: best_u, best_th = u, float(th)
    return best_th, best_u

def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, total = 0.0, len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1]) if i < n_bins - 1 else (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if np.any(mask): ece += (np.sum(mask) / total) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)
def evaluate_predictions(labels_list, probs_list, threshold=None):
    if threshold is None: threshold, utility = find_best_threshold(labels_list, probs_list)
    else: utility = compute_normalized_utility(labels_list, [(p >= threshold).astype(int) for p in probs_list])
    y_true, y_prob = np.concatenate(labels_list), np.concatenate(probs_list)
    return {"threshold": round(threshold, 4), "utility_score": round(utility, 4),
            "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
            "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
            "ece": round(expected_calibration_error(y_true, y_prob), 4)}
