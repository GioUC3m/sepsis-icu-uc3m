import argparse, os, json, random, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from metrics import evaluate_predictions
from metrics_cross_hospital import (
    evaluate_cross_hospital_predictions,
    summarize_results,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_PATH = os.path.join(ROOT_DIR, "splits", "patient_splits.csv")
CROSS_HOSPITAL_SPLITS_PATH = os.path.join(ROOT_DIR, "splits", "cross_hospital_splits.csv")
RESULTS_DIR, SEEDS, MAX_SEQ_LEN = os.path.join(ROOT_DIR, "results"), [42, 100, 2026], 168
USE_DEV_SUBSET = True
os.makedirs(RESULTS_DIR, exist_ok=True)
CROSS_HOSPITAL_EXPERIMENTS = [
    ("A_to_B", "A", "B"),
    ("B_to_A", "B", "A"),
]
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
            if mask[t, d] == 1.0:
                last_val, last_t, x_last[t, d], delta_t[t, d] = raw[t, d], t, raw[t, d], 0.0
            else:
                x_last[t, d] = last_val
                delta_t[t, d] = float(t - last_t) if last_t != -1 else float(t + 1)
    return raw, mask, x_last, delta_t, df[DEMO_COLS].to_numpy(dtype=np.float32), df["SepsisLabel"].to_numpy(dtype=np.float32)

def load_patients(
    df_meta, split_name, experiment=None, use_dev_subset=USE_DEV_SUBSET
):
    sub = df_meta[df_meta["split"] == split_name]
    if experiment is not None:
        sub = sub[sub["experiment"] == experiment]
    if use_dev_subset:
        sub = sub[sub["dev_subset"] == 1].reset_index(drop=True)
    else:
        sub = sub.reset_index(drop=True)

    if sub.empty:
        raise ValueError(f"No patients found for {experiment or 'legacy'}/{split_name}.")

    patients = []
    for _, row in tqdm(sub.iterrows(), total=len(sub)):
        path = row["filepath"]
        if not os.path.isabs(path):
            path = os.path.join(ROOT_DIR, path)
        raw, mask, x_last, delta_t, demo, y = prepare_patient_sequence(
            pd.read_csv(path, sep="|")
        )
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
        x_last = np.nan_to_num((p["x_last"] - clin_mean) / clin_std, nan=0.0)
        demo = np.nan_to_num((p["demo"] - demo_mean) / demo_std, nan=0.0)
        mask, dt, y = p["mask"], p["delta_t"] / 24.0, p["y"]
        if truncate and len(y) > MAX_SEQ_LEN:
            x_last, mask, dt, demo, y = x_last[-MAX_SEQ_LEN:], mask[-MAX_SEQ_LEN:], dt[-MAX_SEQ_LEN:], demo[-MAX_SEQ_LEN:], y[-MAX_SEQ_LEN:]
        out.append((x_last, mask, dt, demo, y))
    return out

class SepsisSeqDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def collate_patients(batch):
    lengths = [len(item[4]) for item in batch]
    max_len, B, D, D_demo = max(lengths), len(batch), batch[0][0].shape[1], batch[0][3].shape[1]
    xlast_pad, mask_pad, dt_pad = torch.zeros(B, max_len, D), torch.zeros(B, max_len, D), torch.zeros(B, max_len, D)
    demo_pad, y_pad, valid_pad = torch.zeros(B, max_len, D_demo), torch.zeros(B, max_len), torch.zeros(B, max_len)
    for i, (x_last, mask, dt, demo, y) in enumerate(batch):
        L = len(y)
        xlast_pad[i, :L], mask_pad[i, :L], dt_pad[i, :L] = torch.from_numpy(x_last), torch.from_numpy(mask), torch.from_numpy(dt)
        demo_pad[i, :L], y_pad[i, :L], valid_pad[i, :L] = torch.from_numpy(demo), torch.from_numpy(y), 1.0
    return xlast_pad, mask_pad, dt_pad, demo_pad, y_pad, valid_pad, lengths

class CausalSeFT(nn.Module):
    """Causal SeFT with sparse, observation-wise online set attention."""
    def __init__(self, feature_count, demo_count, emb_dim=16, hidden_dim=64, heads=4, time_dim=16):
        super().__init__()
        if time_dim % 2 != 0: raise ValueError("time_dim must be even.")
        self.feature_embedding = nn.Embedding(feature_count, emb_dim)
        self.observation_encoder = nn.Sequential(nn.Linear(time_dim + 1 + emb_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.key_proj = nn.Linear(time_dim + 1 + emb_dim, heads * hidden_dim, bias=False)
        self.queries = nn.Parameter(torch.zeros(heads, hidden_dim))
        self.out = nn.Sequential(nn.Linear(heads * hidden_dim + demo_count, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, 1))
        self.hidden_dim, self.heads, self.time_dim = hidden_dim, heads, time_dim

    def time_encoding(self, time):
        half_dim = self.time_dim // 2
        wavelengths = torch.exp(torch.linspace(0.0, np.log(float(MAX_SEQ_LEN)), half_dim, device=time.device, dtype=time.dtype))
        angles = (2.0 * np.pi) * time.unsqueeze(-1) / wavelengths
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, x_last, mask, delta_t, demo):
        B, T, D = x_last.shape
        device, dtype = x_last.device, x_last.dtype

        # Encode time and modality IDs once. Only actually observed measurements
        # are materialized as set elements; missing values are not tokens.
        time = torch.arange(T, device=device, dtype=dtype)
        time_emb = self.time_encoding(time)
        feature_emb = self.feature_embedding(torch.arange(D, device=device))

        # The f'(S) part of each key contributes the same scalar to every
        # observation score within one set/head. It therefore cancels in the
        # softmax, so its score contribution can be omitted exactly.
        key_weight = self.key_proj.weight.view(self.heads, self.hidden_dim, -1)
        score_weight = torch.einsum("khi,kh->ki", key_weight, self.queries) / np.sqrt(self.hidden_dim)

        # Stable cumulative weighted-mean attention for each patient/head.
        running_max = x_last.new_full((B, self.heads), -torch.inf)
        running_denominator = x_last.new_zeros(B, self.heads)
        running_numerator = x_last.new_zeros(B, self.heads, self.hidden_dim)
        pooled_steps = []

        for t in range(T):
            # Select only measurements observed at the current hour.
            b_idx, d_idx = mask[:, t, :].bool().nonzero(as_tuple=True)

            if b_idx.numel() > 0:
                observations = torch.cat([
                    time_emb[t].expand(b_idx.numel(), -1),
                    x_last[b_idx, t, d_idx].unsqueeze(-1),
                    feature_emb[d_idx]
                ], dim=-1)

                # h_theta(s_j) and its attention score are computed once.
                h_t = self.observation_encoder(observations)
                scores_t = torch.matmul(observations, score_weight.t())

                # Per-patient maximum for numerically stable cumulative sums.
                chunk_max = scores_t.new_full((B, self.heads), -torch.inf)
                chunk_max = chunk_max.scatter_reduce(
                    0, b_idx.unsqueeze(-1).expand(-1, self.heads),
                    scores_t, reduce="amax", include_self=True
                )
                new_max = torch.maximum(running_max, chunk_max)
                safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
                old_scale = torch.where(
                    torch.isfinite(running_max),
                    torch.exp(running_max - safe_max),
                    torch.zeros_like(running_max)
                )

                # Add current-hour observations to running numerator/denominator.
                weights_t = torch.exp(scores_t - safe_max[b_idx])
                weighted_h = weights_t.unsqueeze(-1) * h_t.unsqueeze(1)
                chunk_numerator = x_last.new_zeros(B, self.heads, self.hidden_dim)
                chunk_numerator = chunk_numerator.index_add(0, b_idx, weighted_h)
                chunk_denominator = x_last.new_zeros(B, self.heads)
                chunk_denominator = chunk_denominator.index_add(0, b_idx, weights_t)

                running_numerator = running_numerator * old_scale.unsqueeze(-1) + chunk_numerator
                running_denominator = running_denominator * old_scale + chunk_denominator
                running_max = new_max

            pooled = running_numerator / running_denominator.clamp_min(1e-12).unsqueeze(-1)
            pooled_steps.append(pooled)

        pooled = torch.stack(pooled_steps, dim=1).reshape(B, T, self.heads * self.hidden_dim)
        return self.out(torch.cat([pooled, demo], dim=-1)).squeeze(-1)

def predict_seft(model, loader):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for x_last, mask, dt, demo, _, _, lengths in loader:
            probs = torch.sigmoid(model(x_last, mask, dt, demo)).numpy()
            for i, L in enumerate(lengths): probs_list.append(probs[i, :L])
    return probs_list

def train_single_seed(seed, train_loader, val_loader, y_val_list):
    set_seed(seed)
    model = CausalSeFT(len(CLINICAL_COLS), len(DEMO_COLS))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    best_auprc, best_probs, best_state = -1.0, None, None
    for epoch in range(1, 9):
        model.train()
        for x_last, mask, dt, demo, y, valid, _ in train_loader:
            opt.zero_grad()
            loss = (crit(model(x_last, mask, dt, demo), y) * valid).sum() / valid.sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        probs_val = predict_seft(model, val_loader)
        res_ep = evaluate_predictions(y_val_list, probs_val)
        print(f"  [Seed {seed}] Epoch {epoch}/8 | Val AUPRC: {res_ep['auprc']:.4f} | AUROC: {res_ep['auroc']:.4f} | Utility: {res_ep['utility_score']:.4f} | Brier: {res_ep['brier_score']:.4f} | ECE: {res_ep['ece']:.4f}")
        if res_ep["auprc"] > best_auprc:
            best_auprc, best_probs, best_state = res_ep["auprc"], probs_val, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return evaluate_predictions(y_val_list, best_probs), best_probs, model

def save_seed_outputs(seed, model, val_patients, probs):
    torch.save({"model_state_dict": model.state_dict(), "feature_count": len(CLINICAL_COLS), "demo_count": len(DEMO_COLS), "seed": seed}, os.path.join(RESULTS_DIR, f"seft_seed_{seed}_model.pt"))
    np.savez_compressed(os.path.join(RESULTS_DIR, f"seft_seed_{seed}_predictions.npz"),
        patient_ids=np.asarray([p["patient_id"] for p in val_patients]),
        hospitals=np.asarray([p["hospital"] for p in val_patients]),
        lengths=np.asarray([len(p) for p in probs], dtype=np.int32),
        labels=np.concatenate([p["y"].astype(np.int32) for p in val_patients]),
        probabilities=np.concatenate(probs))

def summarize_runs(runs):
    frame = pd.DataFrame(runs)
    return {c: f"{frame[c].mean():.4f} ± {frame[c].std():.4f}" for c in frame.columns if c != "threshold"}

def run_cross_hospital_fold(df_meta, experiment, source_hospital, target_hospital):
    print(
        f"\n{'=' * 72}\n{experiment}: train/validate on "
        f"{source_hospital}, test on {target_hospital}\n{'=' * 72}"
    )
    train_pacs = load_patients(
        df_meta, "train", experiment=experiment, use_dev_subset=False
    )
    val_pacs = load_patients(
        df_meta, "val", experiment=experiment, use_dev_subset=False
    )
    test_pacs = load_patients(
        df_meta, "test", experiment=experiment, use_dev_subset=False
    )
    y_val_list = [patient["y"].astype(int) for patient in val_pacs]
    y_test_list = [patient["y"].astype(int) for patient in test_pacs]

    clin_mean, clin_std, demo_mean, demo_std = compute_train_stats(train_pacs)
    train_norm = normalize_patients(
        train_pacs, clin_mean, clin_std, demo_mean, demo_std, truncate=True
    )
    val_norm = normalize_patients(
        val_pacs, clin_mean, clin_std, demo_mean, demo_std
    )
    test_norm = normalize_patients(
        test_pacs, clin_mean, clin_std, demo_mean, demo_std
    )
    val_loader = DataLoader(
        SepsisSeqDataset(val_norm),
        batch_size=64,
        shuffle=False,
        collate_fn=collate_patients,
    )
    test_loader = DataLoader(
        SepsisSeqDataset(test_norm),
        batch_size=64,
        shuffle=False,
        collate_fn=collate_patients,
    )

    runs = []
    for seed in SEEDS:
        train_loader = DataLoader(
            SepsisSeqDataset(train_norm),
            batch_size=64,
            shuffle=True,
            collate_fn=collate_patients,
        )
        _, val_probs, model = train_single_seed(
            seed, train_loader, val_loader, y_val_list
        )
        test_probs = predict_seft(model, test_loader)
        evaluation = evaluate_cross_hospital_predictions(
            y_val_list, val_probs, y_test_list, test_probs
        )
        runs.append({"seed": seed, **evaluation})

    return {
        "source_hospital": source_hospital,
        "target_hospital": target_hospital,
        "models": {"SeFT": runs},
    }


def run_cross_hospital():
    if not os.path.exists(CROSS_HOSPITAL_SPLITS_PATH):
        raise FileNotFoundError(
            f"Cross-hospital split file not found: {CROSS_HOSPITAL_SPLITS_PATH}. "
            "Run src/05_create_cross_hospital_splits.py first."
        )

    df_meta = pd.read_csv(CROSS_HOSPITAL_SPLITS_PATH)
    required_columns = {"experiment", "split", "hospital", "filepath", "patient_id"}
    missing_columns = required_columns - set(df_meta.columns)
    if missing_columns:
        raise ValueError(
            f"Split file is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    folds = {}
    for experiment, source_hospital, target_hospital in CROSS_HOSPITAL_EXPERIMENTS:
        folds[experiment] = run_cross_hospital_fold(
            df_meta, experiment, source_hospital, target_hospital
        )

    summary, display_summary = summarize_results(
        folds, CROSS_HOSPITAL_EXPERIMENTS
    )
    summary_path = os.path.join(RESULTS_DIR, "cross_hospital_seft_summary.csv")
    runs_path = os.path.join(RESULTS_DIR, "cross_hospital_seft_runs.json")
    summary.to_csv(summary_path, index=False)
    with open(runs_path, "w", encoding="utf-8") as output_file:
        json.dump(
            {
                "model": "CausalSeFT",
                "seeds": SEEDS,
                "gap_definition": "source validation utility - target test utility",
                "folds": folds,
            },
            output_file,
            indent=2,
        )

    print("\nCross-hospital SeFT results (mean ± std across seeds)")
    print("Gap = source validation Utility - target test Utility")
    print(display_summary.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved per-seed metrics: {runs_path}")


def run_legacy_evaluation():
    df_meta = pd.read_csv(SPLITS_PATH)
    train_pacs, val_pacs = load_patients(df_meta, "train"), load_patients(df_meta, "val")
    y_val_list = [p["y"].astype(int) for p in val_pacs]
    cm, cs, dm, ds = compute_train_stats(train_pacs)
    train_norm = normalize_patients(train_pacs, cm, cs, dm, ds, True)
    val_norm = normalize_patients(val_pacs, cm, cs, dm, ds, False)
    val_loader = DataLoader(SepsisSeqDataset(val_norm), batch_size=64, shuffle=False, collate_fn=collate_patients)
    runs = []
    for seed in SEEDS:
        train_loader = DataLoader(SepsisSeqDataset(train_norm), batch_size=64, shuffle=True, collate_fn=collate_patients)
        res, probs, model = train_single_seed(seed, train_loader, val_loader, y_val_list)
        runs.append(res); save_seed_outputs(seed, model, val_pacs, probs)
    output = {"model": "CausalSeFT", "seeds": SEEDS, "runs": runs, "summary": summarize_runs(runs)}
    with open(os.path.join(RESULTS_DIR, "seft_dev_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(pd.DataFrame({"SeFT": summarize_runs(runs)}).T.to_string())


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate SeFT.")
    parser.add_argument(
        "--cross-hospital",
        action="store_true",
        help="Run A -> B and B -> A using cross_hospital_splits.csv.",
    )
    args = parser.parse_args()
    if args.cross_hospital:
        run_cross_hospital()
    else:
        run_legacy_evaluation()


if __name__ == "__main__":
    main()
