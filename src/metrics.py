import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

def compute_patient_utility(labels, preds):
    """Calcula la utilidad clínica oficial de PhysioNet 2019 para un paciente."""
    dt_early = -12
    dt_optimal = -6
    dt_late = 3.0
    max_u_tp = 1.0
    min_u_fn = -2.0
    u_fp = -0.05
    u_tn = 0.0

    labels = np.asarray(labels, dtype=int)
    preds = np.asarray(preds, dtype=int)
    n = len(labels)

    if np.any(labels == 1):
        is_septic = True
        t_sepsis = int(np.argmax(labels == 1)) - dt_optimal
    else:
        is_septic = False
        t_sepsis = 0

    m_1 = max_u_tp / (dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = -max_u_tp / (dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = min_u_fn / (dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u = np.zeros(n, dtype=float)
    for t in range(n):
        if is_septic:
            dt = t - t_sepsis
            if dt <= dt_late:
                if preds[t] == 1:
                    if dt >= dt_optimal:
                        u[t] = max(m_2 * dt + b_2, u_fp)
                    else:
                        u[t] = max(m_1 * dt + b_1, u_fp)
                else:
                    if dt >= dt_optimal:
                        u[t] = m_3 * dt + b_3
                    else:
                        u[t] = 0.0
            else:
                u[t] = 0.0
        else:
            u[t] = u_fp if preds[t] == 1 else u_tn

    return float(np.sum(u))

def compute_normalized_utility(labels_list, preds_list):
    """Normaliza la utilidad total entre 0 (no hacer nada) y 1 (predicción perfecta)."""
    observed_u = 0.0
    inaction_u = 0.0
    optimal_u = 0.0

    dt_early = -12
    dt_optimal = -6
    dt_late = 3.0

    for labels, preds in zip(labels_list, preds_list):
        labels = np.asarray(labels, dtype=int)
        preds = np.asarray(preds, dtype=int)
        n = len(labels)

        observed_u += compute_patient_utility(labels, preds)
        inaction_u += compute_patient_utility(labels, np.zeros(n, dtype=int))

        opt_preds = np.zeros(n, dtype=int)
        if np.any(labels == 1):
            t_sepsis = int(np.argmax(labels == 1)) - dt_optimal
            for t in range(n):
                if dt_early <= (t - t_sepsis) <= dt_late:
                    opt_preds[t] = 1
        optimal_u += compute_patient_utility(labels, opt_preds)

    if optimal_u == inaction_u:
        return 0.0
    return (observed_u - inaction_u) / (optimal_u - inaction_u)

def find_best_threshold(labels_list, probs_list):
    """Busca en validación el umbral de probabilidad que maximiza el Utility Score."""
    best_th = 0.5
    best_u = -999.0
    for th in np.linspace(0.02, 0.50, 49):
        preds_list = [(p >= th).astype(int) for p in probs_list]
        u = compute_normalized_utility(labels_list, preds_list)
        if u > best_u:
            best_u = u
            best_th = float(th)
    return best_th, best_u

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Calcula el Expected Calibration Error (ECE) requerido en la rúbrica."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1]) if i < n_bins - 1 else (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / total) * abs(acc - conf)
    return float(ece)

def evaluate_predictions(labels_list, probs_list, threshold=None):
    """Calcula todas las métricas del proyecto: Utility, AUPRC, AUROC, Brier y ECE."""
    if threshold is None:
        threshold, utility = find_best_threshold(labels_list, probs_list)
    else:
        preds_list = [(p >= threshold).astype(int) for p in probs_list]
        utility = compute_normalized_utility(labels_list, preds_list)

    y_true = np.concatenate(labels_list)
    y_prob = np.concatenate(probs_list)

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob)

    return {
        "threshold": round(threshold, 4),
        "utility_score": round(utility, 4),
        "auprc": round(auprc, 4),
        "auroc": round(auroc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
    }
