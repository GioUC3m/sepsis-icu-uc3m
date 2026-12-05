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
    for path in tqdm(files):
        df = pd.read_csv(path, sep="|")
        if acc_nans is None: acc_nans = pd.Series(0, index=df.columns, dtype="int64")
        total_hours += len(df); acc_nans += df.isna().sum()
        records.append({"patient_id": os.path.splitext(os.path.basename(path))[0], "hospital": hospital_name,
                        "filepath": path.replace("\\", "/"), "n_hours": len(df),
                        "has_sepsis": int(df["SepsisLabel"].max() == 1), "septic_at_admission": int(df["SepsisLabel"].iloc[0] == 1)})
    return pd.DataFrame(records), (acc_nans / total_hours * 100).round(2)
_, sub_df = train_test_split(df_splits, test_size=0.25, random_state=SEED, stratify=df_splits["split"] + "_" + df_splits["hospital"] + "_" + df_splits["has_sepsis"].astype(str))
df_splits["dev_subset"] = df_splits["patient_id"].isin(set(sub_df["patient_id"])).astype(int)
df_splits.to_csv(os.path.join(SPLITS_DIR, "patient_splits.csv"), index=False)
print(df_splits.groupby(["split", "hospital"])["has_sepsis"].agg(["count", "mean"]))
