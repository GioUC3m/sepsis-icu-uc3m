import os
import json
import random
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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
SEEDS = [42, 100, 2026]
MAX_SEQ_LEN = 168  # Máximo 7 días (168 h) para que entrene rápido en portátil

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def preparar_paciente_secuencia(df):
    """Extrae x_raw, mask, x_last (último valor observado), delta_t, demo y etiquetas."""
    raw = df[CLINICAL_COLS].to_numpy(dtype=np.float32)
    mask = (~np.isnan(raw)).astype(np.float32)
    T, D = raw.shape

    x_last = np.full((T, D), np.nan, dtype=np.float32)
    delta_t = np.zeros((T, D), dtype=np.float32)

    for d in range(D):
        last_val = np.nan
        last_t = -1
        for t in range(T):
            if mask[t, d] == 1.0:
                last_val = raw[t, d]
                last_t = t
                x_last[t, d] = last_val
                delta_t[t, d] = 0.0
            else:
                x_last[t, d] = last_val
                delta_t[t, d] = float(t - last_t) if last_t != -1 else float(t + 1)

    demo = df[DEMO_COLS].to_numpy(dtype=np.float32)
    y = df["SepsisLabel"].to_numpy(dtype=np.float32)
    return raw, mask, x_last, delta_t, demo, y

def cargar_pacientes(df_meta, split_name):
    sub = df_meta[(df_meta["split"] == split_name) & (df_meta["dev_subset"] == 1)].reset_index(drop=True)
    pacientes = []
    print(f"Cargando secuencias de '{split_name}' (dev_subset: {len(sub)} pacientes)...")
    for _, row in tqdm(sub.iterrows(), total=len(sub)):
        df = pd.read_csv(row["filepath"], sep="|")
        raw, mask, x_last, delta_t, demo, y = preparar_paciente_secuencia(df)
        pacientes.append({
            "patient_id": row["patient_id"],
            "hospital": row["hospital"],
            "raw": raw,
            "mask": mask,
            "x_last": x_last,
            "delta_t": delta_t,
            "demo": demo,
            "y": y
        })
    return pacientes

def calcular_estadisticas_train(pacientes_train):
    """Calcula medias y desviaciones típicas SOLO en train para evitar data leakage."""
    all_raw = np.vstack([p["raw"] for p in pacientes_train])
    clin_mean = np.nanmean(all_raw, axis=0)
    clin_std = np.nanstd(all_raw, axis=0)
    clin_std[clin_std < 1e-6] = 1.0

    all_demo = np.vstack([p["demo"] for p in pacientes_train])
    demo_mean = np.nanmean(all_demo, axis=0)
    demo_std = np.nanstd(all_demo, axis=0)
    demo_std[demo_std < 1e-6] = 1.0
    return clin_mean, clin_std, demo_mean, demo_std

def normalizar_pacientes(pacientes, clin_mean, clin_std, demo_mean, demo_std, truncar=False):
    salida = []
    for p in pacientes:
        raw = (p["raw"] - clin_mean) / clin_std
        raw = np.nan_to_num(raw, nan=0.0)

        x_last = (p["x_last"] - clin_mean) / clin_std
        x_last = np.nan_to_num(x_last, nan=0.0)  # Si nunca se observó, 0.0 = media normalizada

        demo = (p["demo"] - demo_mean) / demo_std
        demo = np.nan_to_num(demo, nan=0.0)

        mask = p["mask"]
        delta_t = p["delta_t"] / 24.0  # Escalamos horas a días para estabilidad numérica
        y = p["y"]

        if truncar and len(y) > MAX_SEQ_LEN:
            raw = raw[-MAX_SEQ_LEN:]
            x_last = x_last[-MAX_SEQ_LEN:]
            mask = mask[-MAX_SEQ_LEN:]
            delta_t = delta_t[-MAX_SEQ_LEN:]
            demo = demo[-MAX_SEQ_LEN:]
            y = y[-MAX_SEQ_LEN:]

        salida.append((raw, x_last, mask, delta_t, demo, y))
    return salida

class SepsisSeqDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def collate_pacientes(batch):
    lengths = [len(item[5]) for item in batch]
    max_len = max(lengths)
    B = len(batch)
    D = batch[0][0].shape[1]
    D_demo = batch[0][4].shape[1]

    raw_pad = torch.zeros(B, max_len, D)
    xlast_pad = torch.zeros(B, max_len, D)
    mask_pad = torch.zeros(B, max_len, D)
    dt_pad = torch.zeros(B, max_len, D)
    demo_pad = torch.zeros(B, max_len, D_demo)
    y_pad = torch.zeros(B, max_len)
    valid_pad = torch.zeros(B, max_len)

    for i, (raw, x_last, mask, dt, demo, y) in enumerate(batch):
        L = len(y)
        raw_pad[i, :L] = torch.from_numpy(raw)
        xlast_pad[i, :L] = torch.from_numpy(x_last)
        mask_pad[i, :L] = torch.from_numpy(mask)
        dt_pad[i, :L] = torch.from_numpy(dt)
        demo_pad[i, :L] = torch.from_numpy(demo)
        y_pad[i, :L] = torch.from_numpy(y)
        valid_pad[i, :L] = 1.0

    return raw_pad, xlast_pad, mask_pad, dt_pad, demo_pad, y_pad, valid_pad, lengths

class GRUD(nn.Module):
    """Implementación fiel de GRU-D (Che et al., Scientific Reports 2018)."""
    def __init__(self, input_dim, demo_dim, hidden_dim=48):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Decaimiento diagonal para cada variable de entrada (gamma_x)
        self.w_gamma_x = nn.Parameter(torch.ones(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))

        # Decaimiento para el estado oculto (gamma_h)
        self.fc_gamma_h = nn.Linear(input_dim, hidden_dim)

        # Celda GRU estándar sobre [x_hat, mask, demo]
        self.gru_cell = nn.GRUCell(input_dim * 2 + demo_dim, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x_raw, x_last, mask, delta_t, demo):
        B, T, D = x_raw.shape
        h = torch.zeros(B, self.hidden_dim, device=x_raw.device)
        logits = []

        # Como la media empírica normalizada es 0.0, x_hat = m*x + (1-m)*gamma_x*x_last
        w_gx = torch.relu(self.w_gamma_x)

        for t in range(T):
            m_t = mask[:, t, :]
            dt_t = delta_t[:, t, :]
            x_t = x_raw[:, t, :]
            xl_t = x_last[:, t, :]
            d_t = demo[:, t, :]

            gamma_x = torch.exp(-torch.relu(dt_t * w_gx + self.b_gamma_x))
            x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * xl_t)

            gamma_h = torch.exp(-torch.relu(self.fc_gamma_h(dt_t)))
            h_hat = gamma_h * h

            gru_in = torch.cat([x_hat, m_t, d_t], dim=-1)
            h = self.gru_cell(gru_in, h_hat)
            logits.append(self.out(self.dropout(h)).squeeze(-1))

        return torch.stack(logits, dim=1)

def predecir_grud(model, loader):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for raw, x_last, mask, dt, demo, _, _, lengths in loader:
            logits = model(raw, x_last, mask, dt, demo)
            probs = torch.sigmoid(logits).numpy()
            for i, L in enumerate(lengths):
                probs_list.append(probs[i, :L])
    return probs_list

def entrenar_un_seed(seed, train_loader, val_loader, y_val_list):
    set_seed(seed)
    model = GRUD(input_dim=len(CLINICAL_COLS), demo_dim=len(DEMO_COLS), hidden_dim=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    best_auprc = -1.0
    best_probs = None
    best_state = None

    for epoch in range(1, 9):
        model.train()
        total_loss = 0.0
        total_steps = 0
        for raw, x_last, mask, dt, demo, y, valid, _ in train_loader:
            optimizer.zero_grad()
            logits = model(raw, x_last, mask, dt, demo)
            loss_mat = criterion(logits, y) * valid
            loss = loss_mat.sum() / valid.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * float(valid.sum().item())
            total_steps += float(valid.sum().item())

        probs_val = predecir_grud(model, val_loader)
        res_ep = evaluate_predictions(y_val_list, probs_val)
        print(f"  [Seed {seed}] Época {epoch}/8 | Loss: {total_loss/total_steps:.4f} | "
              f"Val AUPRC: {res_ep['auprc']:.4f} | Val Utility: {res_ep['utility_score']:.4f}")

        if res_ep["auprc"] > best_auprc:
            best_auprc = res_ep["auprc"]
            best_probs = probs_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    metricas_finales = evaluate_predictions(y_val_list, best_probs)
    return metricas_finales, best_probs, model

def evaluar_lgbm_mismo_subset(train_pacs, val_pacs, y_val_list):
    """Entrena LightGBM en el mismo dev_subset para comparación 100% justa."""
    def a_tabular(pacs):
        Xs, ys = [], []
        for p in pacs:
            # Forward-fill causal
            df_tmp = pd.DataFrame(p["raw"])
            vals_ff = df_tmp.ffill().to_numpy(dtype=np.float32)
            Xs.append(np.hstack([vals_ff, p["demo"], p["mask"], p["delta_t"]]))
            ys.append(p["y"].astype(np.int32))
        return np.vstack(Xs), np.concatenate(ys)

    X_tr, y_tr = a_tabular(train_pacs)
    X_va, _ = a_tabular(val_pacs)
    lengths = [len(p["y"]) for p in val_pacs]

    res_seeds = []
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(
            objective="binary", learning_rate=0.05, num_leaves=31,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            n_estimators=250, random_state=seed, n_jobs=-1, verbose=-1
        )
        clf.fit(X_tr, y_tr)
        probs_flat = clf.predict_proba(X_va)[:, 1]
        probs_list, idx = [], 0
        for L in lengths:
            probs_list.append(probs_flat[idx:idx + L])
            idx += L
        res_seeds.append(evaluate_predictions(y_val_list, probs_list))
    return res_seeds

if __name__ == "__main__":
    df_meta = pd.read_csv(SPLITS_PATH)
    train_pacs = cargar_pacientes(df_meta, "train")
    val_pacs = cargar_pacientes(df_meta, "val")
    y_val_list = [p["y"].astype(int) for p in val_pacs]

    clin_mean, clin_std, demo_mean, demo_std = calcular_estadisticas_train(train_pacs)
    train_norm = normalizar_pacientes(train_pacs, clin_mean, clin_std, demo_mean, demo_std, truncar=True)
    val_norm = normalizar_pacientes(val_pacs, clin_mean, clin_std, demo_mean, demo_std, truncar=False)

    val_loader = DataLoader(SepsisSeqDataset(val_norm), batch_size=64, shuffle=False, collate_fn=collate_pacientes)

    print("\n1/2 Evaluando LightGBM (3 semillas) sobre dev_subset...")
    lgbm_runs = evaluar_lgbm_mismo_subset(train_pacs, val_pacs, y_val_list)

    print("\n2/2 Entrenando GRU-D (3 semillas) sobre dev_subset...")
    grud_runs = []
    all_seed_probs = []
    last_model = None
    for seed in SEEDS:
        set_seed(seed)
        train_loader = DataLoader(SepsisSeqDataset(train_norm), batch_size=64, shuffle=True, collate_fn=collate_pacientes)
        met, probs_val, model = entrenar_un_seed(seed, train_loader, val_loader, y_val_list)
        grud_runs.append(met)
        all_seed_probs.append(np.concatenate(probs_val))
        last_model = model

    # Guardar pesos del último GRU-D, estadísticas de normalización y predicciones para Bloque 4
    torch.save({
        "state_dict": last_model.state_dict(),
        "clin_mean": clin_mean,
        "clin_std": clin_std,
        "demo_mean": demo_mean,
        "demo_std": demo_std
    }, os.path.join(RESULTS_DIR, "grud_checkpoint.pt"))

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "grud_val_predictions.npz"),
        y_va=np.concatenate(y_val_list),
        probs_mean=np.mean(all_seed_probs, axis=0),
        lengths=np.array([len(y) for y in y_val_list])
    )

    def resumir_runs(runs):
        df_r = pd.DataFrame(runs)
        return {col: f"{df_r[col].mean():.4f} ± {df_r[col].std():.4f}" for col in df_r.columns if col != "threshold"}

    tabla_comp = pd.DataFrame({
        "LightGBM (Tabular + Máscaras)": resumir_runs(lgbm_runs),
        "GRU-D (Deep Learning Decaimiento)": resumir_runs(grud_runs)
    }).T

    with open(os.path.join(RESULTS_DIR, "dev_subset_comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"LightGBM": lgbm_runs, "GRU-D": grud_runs}, f, indent=2)

    print("\n" + "=" * 75)
    print("COMPARATIVA EN VALIDACIÓN (MEDIA ± STD SOBRE 3 SEMILLAS, DEV_SUBSET)")
    print("=" * 75)
    print(tabla_comp.to_string())
    print("=" * 75)
