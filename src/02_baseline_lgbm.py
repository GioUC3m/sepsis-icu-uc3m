import os, json, numpy as np, pandas as pd, lightgbm as lgb
from tqdm import tqdm
from metrics import evaluate_predictions

SPLITS_PATH, RESULTS_DIR = os.path.join("splits", "patient_splits.csv"), "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CLINICAL_COLS = ["HR","O2Sat","Temp","SBP","MAP","DBP","Resp","EtCO2","BaseExcess","HCO3","FiO2","pH","PaCO2","SaO2","AST","BUN","Alkalinephos","Calcium","Chloride","Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium","Phosphate","Potassium","Bilirubin_total","TroponinI","Hct","Hgb","PTT","WBC","Fibrinogen","Platelets"]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
def extract_patient_features(df):
    """Strictly causal features: forward-filled values, masks, and delta_t."""
    raw_clin = df[CLINICAL_COLS].to_numpy(dtype=np.float32)
    mask = (~np.isnan(raw_clin)).astype(np.float32)
    vals_ffill = df[CLINICAL_COLS].ffill().to_numpy(dtype=np.float32)
    T, D = raw_clin.shape
    delta_t = np.full((T, D), -1.0, dtype=np.float32)
    for d in range(D):
        last_seen = -1
        for t in range(T):
            if mask[t, d] == 1.0: delta_t[t, d], last_seen = 0.0, t
            elif last_seen != -1: delta_t[t, d] = float(t - last_seen)
    return np.hstack([vals_ffill, df[DEMO_COLS].to_numpy(dtype=np.float32)]), np.hstack([vals_ffill, df[DEMO_COLS].to_numpy(dtype=np.float32), mask, delta_t]), df["SepsisLabel"].to_numpy(dtype=np.int32)
def load_split(df_meta, split_name):
    sub = df_meta[df_meta["split"] == split_name].reset_index(drop=True)
    Xv, Xf, ys, lengths = [], [], [], []
    print(f"Loading '{split_name}' split ({len(sub)} patients)...")
    for path in tqdm(sub["filepath"]):
        xv, xf, y = extract_patient_features(pd.read_csv(path, sep="|"))
        Xv.append(xv); Xf.append(xf); ys.append(y); lengths.append(len(y))
    return np.vstack(Xv), np.vstack(Xf), np.concatenate(ys), ys, lengths, sub["hospital"].to_numpy()

def split_by_patient(y_flat, lengths):
    res, idx = [], 0
    for l in lengths: res.append(y_flat[idx:idx + l]); idx += l
    return res
if __name__ == "__main__":
    df_meta = pd.read_csv(SPLITS_PATH)
    X_tr_v, X_tr_f, y_tr, _, _, _ = load_split(df_meta, "train")
    X_va_v, X_va_f, y_va, y_va_list, len_va, hosp_va = load_split(df_meta, "val")
    params = {"objective": "binary", "metric": "average_precision", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 300, "random_state": 42, "n_jobs": -1, "verbose": -1}
    model_v = lgb.LGBMClassifier(**params).fit(X_tr_v, y_tr)
    probs_va_v = model_v.predict_proba(X_va_v)[:, 1]
    res_v = evaluate_predictions(y_va_list, split_by_patient(probs_va_v, len_va))
    model_f = lgb.LGBMClassifier(**params).fit(X_tr_f, y_tr)
    probs_va_f = model_f.predict_proba(X_va_f)[:, 1]
    res_f = evaluate_predictions(y_va_list, split_by_patient(probs_va_f, len_va))
    results = {"LightGBM_Values_Only": res_v, "LightGBM_With_Masks_And_DeltaT": res_f}
    with open(os.path.join(RESULTS_DIR, "baseline_val_metrics.json"), "w", encoding="utf-8") as f: json.dump(results, f, indent=2)
    print(pd.DataFrame(results).T.to_string())
