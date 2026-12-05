import os, json, random, numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from metrics import evaluate_predictions

SPLITS_PATH, RESULTS_DIR, SEEDS, MAX_SEQ_LEN = os.path.join("splits", "patient_splits.csv"), "results", [42, 100, 2026], 168
os.makedirs(RESULTS_DIR, exist_ok=True)
CLINICAL_COLS = ["HR","O2Sat","Temp","SBP","MAP","DBP","Resp","EtCO2","BaseExcess","HCO3","FiO2","pH","PaCO2","SaO2","AST","BUN","Alkalinephos","Calcium","Chloride","Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium","Phosphate","Potassium","Bilirubin_total","TroponinI","Hct","Hgb","PTT","WBC","Fibrinogen","Platelets"]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def prepare_patient_sequence(df):
    raw = df[CLINICAL_COLS].to_numpy(dtype=np.float32)
    mask = (~np.isnan(raw)).astype(np.float32)
    T, D = raw.shape
    x_last, delta_t = np.full((T, D), np.nan, dtype=np.float32), np.zeros((T, D), dtype=np.float32)
    for d in range(D):
        last_val, last_t = np.nan, -1
        for t in range(T):
            if mask[t, d] == 1.0: last_val, last_t, x_last[t, d], delta_t[t, d] = raw[t, d], t, raw[t, d], 0.0
            else: x_last[t, d], delta_t[t, d] = last_val, (float(t - last_t) if last_t != -1 else float(t + 1))
    return raw, mask, x_last, delta_t, df[DEMO_COLS].to_numpy(dtype=np.float32), df["SepsisLabel"].to_numpy(dtype=np.float32)
def load_patients(df_meta, split_name):
    sub = df_meta[(df_meta["split"] == split_name) & (df_meta["dev_subset"] == 1)].reset_index(drop=True)
    patients = []
    for _, row in tqdm(sub.iterrows(), total=len(sub)):
        raw, mask, x_last, delta_t, demo, y = prepare_patient_sequence(pd.read_csv(row["filepath"], sep="|"))
        patients.append({"patient_id": row["patient_id"], "hospital": row["hospital"], "raw": raw, "mask": mask, "x_last": x_last, "delta_t": delta_t, "demo": demo, "y": y})
    return patients

def compute_train_stats(train_patients):
    all_raw, all_demo = np.vstack([p["raw"] for p in train_patients]), np.vstack([p["demo"] for p in train_patients])
    c_m, c_s = np.nanmean(all_raw, axis=0), np.nanstd(all_raw, axis=0); c_s[c_s < 1e-6] = 1.0
    d_m, d_s = np.nanmean(all_demo, axis=0), np.nanstd(all_demo, axis=0); d_s[d_s < 1e-6] = 1.0
    return c_m, c_s, d_m, d_s
def normalize_patients(patients, clin_mean, clin_std, demo_mean, demo_std, truncate=False):
    out = []
    for p in patients:
        raw = np.nan_to_num((p["raw"] - clin_mean) / clin_std, nan=0.0)
        x_last = np.nan_to_num((p["x_last"] - clin_mean) / clin_std, nan=0.0)
        demo = np.nan_to_num((p["demo"] - demo_mean) / demo_std, nan=0.0)
        mask, dt, y = p["mask"], p["delta_t"] / 24.0, p["y"]
        if truncate and len(y) > MAX_SEQ_LEN:
            raw, x_last, mask, dt, demo, y = raw[-MAX_SEQ_LEN:], x_last[-MAX_SEQ_LEN:], mask[-MAX_SEQ_LEN:], dt[-MAX_SEQ_LEN:], demo[-MAX_SEQ_LEN:], y[-MAX_SEQ_LEN:]
        out.append((raw, x_last, mask, dt, demo, y))
    return out

class SepsisSeqDataset(Dataset):
    def __init__(self, data_list): self.data = data_list
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]
def collate_patients(batch):
    lengths = [len(item[5]) for item in batch]
    max_len, B, D, D_demo = max(lengths), len(batch), batch[0][0].shape[1], batch[0][4].shape[1]
    raw_pad, xlast_pad, mask_pad, dt_pad = torch.zeros(B, max_len, D), torch.zeros(B, max_len, D), torch.zeros(B, max_len, D), torch.zeros(B, max_len, D)
    demo_pad, y_pad, valid_pad = torch.zeros(B, max_len, D_demo), torch.zeros(B, max_len), torch.zeros(B, max_len)
    for i, (raw, x_last, mask, dt, demo, y) in enumerate(batch):
        L = len(y)
        raw_pad[i, :L], xlast_pad[i, :L], mask_pad[i, :L], dt_pad[i, :L] = torch.from_numpy(raw), torch.from_numpy(x_last), torch.from_numpy(mask), torch.from_numpy(dt)
        demo_pad[i, :L], y_pad[i, :L], valid_pad[i, :L] = torch.from_numpy(demo), torch.from_numpy(y), 1.0
    return raw_pad, xlast_pad, mask_pad, dt_pad, demo_pad, y_pad, valid_pad, lengths
class GRUD(nn.Module):
    """PyTorch implementation of GRU-D (Che et al., Scientific Reports 2018)."""
    def __init__(self, input_dim, demo_dim, hidden_dim=48):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.w_gamma_x = nn.Parameter(torch.ones(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.fc_gamma_h = nn.Linear(input_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(input_dim * 2 + demo_dim, hidden_dim)
        self.dropout, self.out = nn.Dropout(0.2), nn.Linear(hidden_dim, 1)

    def forward(self, x_raw, x_last, mask, delta_t, demo):
        B, T, _ = x_raw.shape
        h = torch.zeros(B, self.hidden_dim, device=x_raw.device)
        logits, w_gx = [], torch.relu(self.w_gamma_x)
        for t in range(T):
            m_t, dt_t, x_t, xl_t, d_t = mask[:, t, :], delta_t[:, t, :], x_raw[:, t, :], x_last[:, t, :], demo[:, t, :]
            gamma_x = torch.exp(-torch.relu(dt_t * w_gx + self.b_gamma_x))
            x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * xl_t)
            h_hat = torch.exp(-torch.relu(self.fc_gamma_h(dt_t))) * h
            h = self.gru_cell(torch.cat([x_hat, m_t, d_t], dim=-1), h_hat)
            logits.append(self.out(self.dropout(h)).squeeze(-1))
        return torch.stack(logits, dim=1)
def predict_grud(model, loader):
    model.eval(); probs_list = []
    with torch.no_grad():
        for raw, x_last, mask, dt, demo, _, _, lengths in loader:
            probs = torch.sigmoid(model(raw, x_last, mask, dt, demo)).numpy()
            for i, L in enumerate(lengths): probs_list.append(probs[i, :L])
    return probs_list

def train_single_seed(seed, train_loader, val_loader, y_val_list):
    set_seed(seed)
    model = GRUD(len(CLINICAL_COLS), len(DEMO_COLS), 48)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    best_auprc, best_probs, best_state = -1.0, None, None
    for epoch in range(1, 9):
        model.train()
        for raw, x_last, mask, dt, demo, y, valid, _ in train_loader:
            opt.zero_grad()
            loss = (crit(model(raw, x_last, mask, dt, demo), y) * valid).sum() / valid.sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        probs_val = predict_grud(model, val_loader)
        res_ep = evaluate_predictions(y_val_list, probs_val)
        print(f"  [Seed {seed}] Epoch {epoch}/8 | Val AUPRC: {res_ep['auprc']:.4f} | Utility: {res_ep['utility_score']:.4f}")
        if res_ep["auprc"] > best_auprc: best_auprc, best_probs, best_state = res_ep["auprc"], probs_val, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return evaluate_predictions(y_val_list, best_probs), best_probs, model
def evaluate_lgbm_subset(train_pacs, val_pacs, y_val_list):
    to_tab = lambda pacs: (np.vstack([np.hstack([pd.DataFrame(p["raw"]).ffill().to_numpy(dtype=np.float32), p["demo"], p["mask"], p["delta_t"]]) for p in pacs]), np.concatenate([p["y"].astype(np.int32) for p in pacs]))
    X_tr, y_tr = to_tab(train_pacs); X_va, _ = to_tab(val_pacs); lengths = [len(p["y"]) for p in val_pacs]; runs = []
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, n_estimators=250, random_state=seed, n_jobs=-1, verbose=-1).fit(X_tr, y_tr)
        pf = clf.predict_proba(X_va)[:, 1]; pl, idx = [], 0
        for L in lengths: pl.append(pf[idx:idx + L]); idx += L
        runs.append(evaluate_predictions(y_val_list, pl))
    return runs
if __name__ == "__main__":
    df_meta = pd.read_csv(SPLITS_PATH)
    train_pacs, val_pacs = load_patients(df_meta, "train"), load_patients(df_meta, "val")
    y_val_list = [p["y"].astype(int) for p in val_pacs]
    cm, cs, dm, ds = compute_train_stats(train_pacs)
    train_norm, val_norm = normalize_patients(train_pacs, cm, cs, dm, ds, True), normalize_patients(val_pacs, cm, cs, dm, ds, False)
    val_loader = DataLoader(SepsisSeqDataset(val_norm), batch_size=64, shuffle=False, collate_fn=collate_patients)
    lgbm_runs = evaluate_lgbm_subset(train_pacs, val_pacs, y_val_list)
    grud_runs = [train_single_seed(s, DataLoader(SepsisSeqDataset(train_norm), batch_size=64, shuffle=True, collate_fn=collate_patients), val_loader, y_val_list)[0] for s in SEEDS]
    summ = lambda r: {c: f"{pd.DataFrame(r)[c].mean():.4f} ± {pd.DataFrame(r)[c].std():.4f}" for c in pd.DataFrame(r).columns if c != "threshold"}
    print(pd.DataFrame({"LightGBM": summ(lgbm_runs), "GRU-D": summ(grud_runs)}).T.to_string())
