import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve
from tqdm import tqdm
from metrics import evaluate_predictions

SPLITS_PATH = os.path.join("splits", "patient_splits.csv")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CLINICAL_COLS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets"
]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

def extraer_features_paciente(df):
    """Construye variables causales (sin mirar al futuro): valores ffill, máscaras y delta_t."""
    raw_clin = df[CLINICAL_COLS].to_numpy(dtype=np.float32)
    mask = (~np.isnan(raw_clin)).astype(np.float32)
    vals_ffill = df[CLINICAL_COLS].ffill().to_numpy(dtype=np.float32)

    T, D = raw_clin.shape
    delta_t = np.full((T, D), -1.0, dtype=np.float32)
    for d in range(D):
        last_seen = -1
        for t in range(T):
            if mask[t, d] == 1.0:
                delta_t[t, d] = 0.0
                last_seen = t
            elif last_seen != -1:
                delta_t[t, d] = float(t - last_seen)

    demo = df[DEMO_COLS].to_numpy(dtype=np.float32)
    y = df["SepsisLabel"].to_numpy(dtype=np.int32)

    X_values_only = np.hstack([vals_ffill, demo])
    X_full = np.hstack([vals_ffill, demo, mask, delta_t])
    return X_values_only, X_full, y

def cargar_split(df_meta, split_name):
    sub = df_meta[df_meta["split"] == split_name].reset_index(drop=True)
    X_val_list, X_full_list, y_list, lengths = [], [], [], []

    print(f"Procesando pacientes de '{split_name}' ({len(sub)} pacientes)...")
    for ruta in tqdm(sub["filepath"]):
        df = pd.read_csv(ruta, sep="|")
        xv, xf, y = extraer_features_paciente(df)
        X_val_list.append(xv)
        X_full_list.append(xf)
        y_list.append(y)
        lengths.append(len(y))

    return (
        np.vstack(X_val_list),
        np.vstack(X_full_list),
        np.concatenate(y_list),
        y_list,
        lengths,
        sub["hospital"].to_numpy()
    )

def dividir_por_paciente(y_flat, lengths):
    res = []
    idx = 0
    for l in lengths:
        res.append(y_flat[idx:idx + l])
        idx += l
    return res

if __name__ == "__main__":
    df_meta = pd.read_csv(SPLITS_PATH)

    X_tr_v, X_tr_f, y_tr, _, _, _ = cargar_split(df_meta, "train")
    X_va_v, X_va_f, y_va, y_va_list, len_va, hosp_va = cargar_split(df_meta, "val")

    feat_names_v = CLINICAL_COLS + DEMO_COLS
    feat_names_f = CLINICAL_COLS + DEMO_COLS + [f"mask_{c}" for c in CLINICAL_COLS] + [f"dt_{c}" for c in CLINICAL_COLS]

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 300,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1
    }

    print("\nEntrenando Baseline 1: LightGBM (solo valores forward-fill)...")
    model_v = lgb.LGBMClassifier(**params)
    model_v.fit(X_tr_v, y_tr)
    probs_va_v = model_v.predict_proba(X_va_v)[:, 1]
    probs_va_v_list = dividir_por_paciente(probs_va_v, len_va)
    res_v = evaluate_predictions(y_va_list, probs_va_v_list)

    print("Entrenando Baseline 2: LightGBM (valores + máscaras + delta_t)...")
    model_f = lgb.LGBMClassifier(**params)
    model_f.fit(X_tr_f, y_tr)
    probs_va_f = model_f.predict_proba(X_va_f)[:, 1]
    probs_va_f_list = dividir_por_paciente(probs_va_f, len_va)
    res_f = evaluate_predictions(y_va_list, probs_va_f_list)

    # Guardar modelos y predicciones de validación para análisis posteriores
    model_v.booster_.save_model(os.path.join(RESULTS_DIR, "lgbm_values_only.txt"))
    model_f.booster_.save_model(os.path.join(RESULTS_DIR, "lgbm_with_missingness.txt"))
    np.savez_compressed(
        os.path.join(RESULTS_DIR, "baseline_val_predictions.npz"),
        y_va=y_va,
        probs_va_v=probs_va_v,
        probs_va_f=probs_va_f,
        lengths=np.array(len_va),
        hosp_va=hosp_va
    )

    resultados = {
        "LightGBM_Solo_Valores": res_v,
        "LightGBM_Con_Mascaras_y_DeltaT": res_f
    }
    with open(os.path.join(RESULTS_DIR, "baseline_val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2)

    print("\n" + "=" * 65)
    print("RESULTADOS EN VALIDACIÓN (TEST SIGUE BLOQUEADO HASTA SEMANA 4)")
    print("=" * 65)
    print(pd.DataFrame(resultados).T.to_string())
    print("=" * 65)

    # Top 12 variables más importantes del modelo completo
    imp = pd.Series(model_f.feature_importances_, index=feat_names_f).sort_values(ascending=False)
    print("\nTop 12 features más usadas por LightGBM (split importance):")
    print(imp.head(12).to_string())

    # Figura para el póster: Curva Precision-Recall + Calibración
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for nombre, probs in [("Solo valores (ffill)", probs_va_v), ("Valores + Máscaras + Δt", probs_va_f)]:
        prec, rec, _ = precision_recall_curve(y_va, probs)
        axes[0].plot(rec, prec, label=nombre, linewidth=2)

        frac_pos, mean_pred = calibration_curve(y_va, probs, n_bins=10, strategy="quantile")
        axes[1].plot(mean_pred, frac_pos, marker="o", label=nombre, linewidth=2)

    axes[0].set_title("Curva Precision-Recall (Validación)")
    axes[0].set_xlabel("Recall (Sensibilidad)")
    axes[0].set_ylabel("Precision (VPP)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot([0, 1], [0, 1], "k--", label="Calibración perfecta")
    axes[1].set_title("Diagrama de Fiabilidad / Calibración")
    axes[1].set_xlabel("Probabilidad predicha media")
    axes[1].set_ylabel("Fracción real de positivos")
    axes[1].set_xlim(0, 0.4)
    axes[1].set_ylim(0, 0.4)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "baseline_pr_and_calibration.png"), dpi=200)
    print(f"\nGráfico guardado en: {os.path.join(RESULTS_DIR, 'baseline_pr_and_calibration.png')}")
