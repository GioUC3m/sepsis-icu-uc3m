import json
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from metrics_cross_hospital import summarize_results


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
PATIENT_SPLITS_PATH = os.path.join(ROOT_DIR, "splits", "patient_splits.csv")
EXPERIMENTS = [
    ("A_to_B", "A", "B"),
    ("B_to_A", "B", "A"),
]
CLINICAL_COLS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
FEATURES = CLINICAL_COLS + DEMO_COLS
MODEL_RUN_FILES = [
    os.path.join(RESULTS_DIR, "cross_hospital_runs.json"),
    os.path.join(RESULTS_DIR, "cross_hospital_seft_runs.json"),
]


def load_model_runs():
    documents = []
    for path in MODEL_RUN_FILES:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Results file not found: {path}. Run both cross-hospital "
                "training scripts before generating the combined report."
            )
        with open(path, "r", encoding="utf-8") as input_file:
            documents.append(json.load(input_file))

    folds = {}
    for experiment, source_hospital, target_hospital in EXPERIMENTS:
        models = {}
        for document in documents:
            fold = document["folds"][experiment]
            if (
                fold["source_hospital"] != source_hospital
                or fold["target_hospital"] != target_hospital
            ):
                raise ValueError(f"Unexpected hospital direction for {experiment}.")
            models.update(fold["models"])
        folds[experiment] = {
            "source_hospital": source_hospital,
            "target_hospital": target_hospital,
            "models": models,
        }
    return folds


def _pooled_standardized_difference(values_a, values_b):
    n_a, n_b = len(values_a), len(values_b)
    if n_a < 2 or n_b < 2:
        return np.nan, "insufficient valid patient summaries"

    mean_a, mean_b = np.mean(values_a), np.mean(values_b)
    var_a, var_b = np.var(values_a, ddof=1), np.var(values_b, ddof=1)
    pooled_std = np.sqrt(
        ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    )
    if pooled_std == 0:
        if mean_a == mean_b:
            return 0.0, "zero pooled variance; equal means"
        return float(np.sign(mean_b - mean_a) * np.inf), "zero pooled variance"
    return float((mean_b - mean_a) / pooled_std), "ok"


def calculate_feature_shifts():
    if not os.path.exists(PATIENT_SPLITS_PATH):
        raise FileNotFoundError(f"Patient split file not found: {PATIENT_SPLITS_PATH}")

    metadata = pd.read_csv(PATIENT_SPLITS_PATH)
    required_columns = {"patient_id", "hospital", "filepath"}
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns:
        raise ValueError(
            f"Patient split file is missing columns: {', '.join(sorted(missing_columns))}"
        )
    if metadata["patient_id"].duplicated().any():
        raise ValueError("Patient split file must contain one row per patient.")
    if set(metadata["hospital"].unique()) != {"A", "B"}:
        raise ValueError("Expected patient data from hospitals A and B.")

    patient_summaries = {
        hospital: {feature: [] for feature in FEATURES} for hospital in ("A", "B")
    }
    patient_availability = {
        hospital: {feature: [] for feature in FEATURES} for hospital in ("A", "B")
    }

    for row in tqdm(
        metadata.itertuples(index=False),
        total=len(metadata),
        desc="Patient-level feature shift",
        mininterval=10,
    ):
        path = row.filepath
        if not os.path.isabs(path):
            path = os.path.join(ROOT_DIR, path)
        frame = pd.read_csv(path, sep="|", usecols=FEATURES)
        hospital = row.hospital

        for feature in FEATURES:
            values = frame[feature].to_numpy(dtype=np.float64)
            observed = np.isfinite(values)
            patient_availability[hospital][feature].append(float(observed.mean()))
            if observed.any():
                patient_summaries[hospital][feature].append(
                    float(np.median(values[observed]))
                )

    records = []
    for feature in FEATURES:
        values_a = np.asarray(patient_summaries["A"][feature], dtype=np.float64)
        values_b = np.asarray(patient_summaries["B"][feature], dtype=np.float64)
        smd, shift_status = _pooled_standardized_difference(values_a, values_b)
        availability_a = np.asarray(
            patient_availability["A"][feature], dtype=np.float64
        )
        availability_b = np.asarray(
            patient_availability["B"][feature], dtype=np.float64
        )

        records.append({
            "feature": feature,
            "feature_group": (
                "clinical" if feature in CLINICAL_COLS else "demographic"
            ),
            "shift_status": shift_status,
            "n_patients_A": len(values_a),
            "n_patients_B": len(values_b),
            "mean_patient_median_A": (
                float(np.mean(values_a)) if len(values_a) else np.nan
            ),
            "mean_patient_median_B": (
                float(np.mean(values_b)) if len(values_b) else np.nan
            ),
            "median_patient_median_A": (
                float(np.median(values_a)) if len(values_a) else np.nan
            ),
            "median_patient_median_B": (
                float(np.median(values_b)) if len(values_b) else np.nan
            ),
            "signed_smd_B_minus_A": smd,
            "absolute_smd": abs(smd),
            "availability_A_pct": float(np.mean(availability_a) * 100),
            "availability_B_pct": float(np.mean(availability_b) * 100),
            "availability_gap_B_minus_A_pp": float(
                (np.mean(availability_b) - np.mean(availability_a)) * 100
            ),
        })

    return pd.DataFrame(records).sort_values(
        ["absolute_smd", "feature"], ascending=[False, True]
    ).reset_index(drop=True)


def main():
    folds = load_model_runs()
    model_summary, display_summary = summarize_results(folds, EXPERIMENTS)
    model_summary["utility_gap_rank"] = model_summary.groupby("experiment")[
        "utility_gap_mean"
    ].rank(method="min").astype(int)
    model_summary = model_summary.sort_values(
        ["experiment", "utility_gap_rank", "model"]
    )
    display_summary = display_summary.loc[model_summary.index].copy()
    display_summary.insert(2, "Gap rank", model_summary["utility_gap_rank"].to_numpy())
    display_summary = display_summary.reset_index(drop=True)
    model_summary = model_summary.reset_index(drop=True)

    feature_shifts = calculate_feature_shifts()
    comparison_path = os.path.join(
        RESULTS_DIR, "cross_hospital_model_comparison.csv"
    )
    shift_path = os.path.join(RESULTS_DIR, "cross_hospital_feature_shift.csv")
    model_summary.to_csv(comparison_path, index=False)
    feature_shifts.to_csv(shift_path, index=False)

    print("\nMethod comparison, ranked by mean Utility gap (lower is better)")
    print(display_summary.to_string(index=False))
    print("\nLargest patient-level feature shifts by absolute SMD")
    print(
        feature_shifts[
            [
                "feature",
                "feature_group",
                "mean_patient_median_A",
                "mean_patient_median_B",
                "signed_smd_B_minus_A",
                "absolute_smd",
            ]
        ].head(10).to_string(index=False)
    )
    print("\nLargest changes in measurement availability")
    print(
        feature_shifts.assign(
            absolute_availability_gap=lambda frame: frame[
                "availability_gap_B_minus_A_pp"
            ].abs()
        )
        .sort_values("absolute_availability_gap", ascending=False)[
            [
                "feature",
                "availability_A_pct",
                "availability_B_pct",
                "availability_gap_B_minus_A_pp",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    print(f"\nSaved model comparison: {comparison_path}")
    print(f"Saved feature shifts: {shift_path}")


if __name__ == "__main__":
    main()
