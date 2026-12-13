import os, glob, pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RAW_DIR, SPLITS_DIR, RESULTS_DIR, SEED = os.path.join("data", "raw"), "splits", "results", 42
os.makedirs(SPLITS_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)

def scan_hospital(folder, hospital_name):
    files = sorted(glob.glob(os.path.join(RAW_DIR, folder, "*.psv")))
    records, acc_nans, total_hours = [], None, 0
    print(f"Scanning Hospital {hospital_name} ({len(files)} patients)...")
    for path in tqdm(files):
        df = pd.read_csv(path, sep="|")
        if acc_nans is None: acc_nans = pd.Series(0, index=df.columns, dtype="int64")
        total_hours += len(df); acc_nans += df.isna().sum()
        records.append({"patient_id": os.path.splitext(os.path.basename(path))[0], "hospital": hospital_name,
                        "filepath": path.replace("\\", "/"), "n_hours": len(df),
                        "has_sepsis": int(df["SepsisLabel"].max() == 1), "septic_at_admission": int(df["SepsisLabel"].iloc[0] == 1)})
    return pd.DataFrame(records), (acc_nans / total_hours * 100).round(2)

# Run from the repository root (paths are relative): python src/01_eda_and_splits.py
if not glob.glob(os.path.join(RAW_DIR, "training_set*", "*.psv")):
    raise FileNotFoundError(f"No .psv files under {RAW_DIR}. Run src/00_download_data.py from the repository root first.")
df_A, nans_A = scan_hospital("training_setA", "A")
df_B, nans_B = scan_hospital("training_setB", "B")
df_all = pd.concat([df_A, df_B], ignore_index=True)

# Patient-level split stratified by hospital and sepsis: 70% train, 15% val, 15% test
strata = df_all["hospital"] + "_" + df_all["has_sepsis"].astype(str)
train_df, temp_df = train_test_split(df_all, test_size=0.30, random_state=SEED, stratify=strata)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED,
                                   stratify=temp_df["hospital"] + "_" + temp_df["has_sepsis"].astype(str))
df_splits = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")], ignore_index=True)

# Stratified 25% development subset for training the heavy models on a laptop
_, sub_df = train_test_split(df_splits, test_size=0.25, random_state=SEED, stratify=df_splits["split"] + "_" + df_splits["hospital"] + "_" + df_splits["has_sepsis"].astype(str))
df_splits["dev_subset"] = df_splits["patient_id"].isin(set(sub_df["patient_id"])).astype(int)
df_splits.to_csv(os.path.join(SPLITS_DIR, "patient_splits.csv"), index=False)

# EDA summary (printed and saved to results/eda_summary.txt)
lines = ["=" * 60, "EXPLORATORY DATA ANALYSIS (EDA) - PHYSIONET 2019", "=" * 60]
for hosp, g in df_splits.groupby("hospital"):
    n_p, n_s = len(g), g["has_sepsis"].sum()
    lines.append(f"Hospital {hosp}: {n_p} patients | With sepsis: {n_s} ({n_s / n_p * 100:.2f}%) | "
                 f"Septic at hour 0: {g['septic_at_admission'].sum()} | Median stay: {g['n_hours'].median()} h")
mean_nans = ((nans_A + nans_B) / 2).drop("SepsisLabel").sort_values()
lines += ["\n--- Top 8 MOST measured variables (% NaN) ---", mean_nans.head(8).to_string(),
          "\n--- Top 8 LEAST measured variables (% NaN) ---", mean_nans.tail(8).to_string(),
          "\n--- Final patient split (Train / Val / Test) ---",
          df_splits.groupby(["split", "hospital"]).agg(patients=("patient_id", "count"),
                                                        sepsis_rate=("has_sepsis", lambda x: round(x.mean() * 100, 2)),
                                                        dev_subset_patients=("dev_subset", "sum")).to_string(),
          "=" * 60]
summary = "\n".join(lines)
print("\n" + summary)
with open(os.path.join(RESULTS_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary)
