from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT_DIR / "splits" / "patient_splits.csv"
OUTPUT_PATH = ROOT_DIR / "splits" / "cross_hospital_splits.csv"
SEED = 42
VALIDATION_FRACTION = 0.2

OUTPUT_COLUMNS = [
    "experiment",
    "patient_id",
    "hospital",
    "filepath",
    "split",
    "has_sepsis",
    "septic_at_admission",
    "n_hours",
]


def create_fold(metadata, experiment, source_hospital, target_hospital):
    source = metadata[metadata["hospital"] == source_hospital].copy()
    target = metadata[metadata["hospital"] == target_hospital].copy()

    if source.empty or target.empty:
        raise ValueError(
            f"Experiment {experiment} requires patients from hospitals "
            f"{source_hospital} and {target_hospital}."
        )

    class_counts = source["has_sepsis"].value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError(
            f"Hospital {source_hospital} needs at least two patients in each "
            "has_sepsis class for a stratified train/validation split."
        )

    train, val = train_test_split(
        source,
        test_size=VALIDATION_FRACTION,
        random_state=SEED,
        stratify=source["has_sepsis"],
    )

    train = train.assign(experiment=experiment, split="train")
    val = val.assign(experiment=experiment, split="val")
    target = target.assign(experiment=experiment, split="test")
    fold = pd.concat([train, val, target], ignore_index=True)

    if fold["patient_id"].duplicated().any():
        raise ValueError(f"Experiment {experiment} contains duplicate patients.")

    return fold[OUTPUT_COLUMNS]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Patient split file not found: {INPUT_PATH}")

    metadata = pd.read_csv(INPUT_PATH)
    missing_columns = sorted(set(OUTPUT_COLUMNS[1:]) - set(metadata.columns))
    if missing_columns:
        raise ValueError(
            f"{INPUT_PATH} is missing required columns: {', '.join(missing_columns)}"
        )
    if metadata["patient_id"].isna().any() or metadata["hospital"].isna().any():
        raise ValueError("Patient IDs and hospital names must not be missing.")
    if metadata["patient_id"].duplicated().any():
        raise ValueError("The input file must contain one row per patient.")

    hospitals = set(metadata["hospital"].unique())
    if hospitals != {"A", "B"}:
        raise ValueError(f"Expected hospitals A and B, found: {sorted(hospitals)}")
    if not metadata["has_sepsis"].isin([0, 1]).all():
        raise ValueError("has_sepsis must contain only 0 and 1.")

    metadata = metadata.sort_values("patient_id").reset_index(drop=True)
    folds = [
        create_fold(metadata, "A_to_B", "A", "B"),
        create_fold(metadata, "B_to_A", "B", "A"),
    ]
    output = pd.concat(folds, ignore_index=True)
    output = output.sort_values(
        ["experiment", "split", "patient_id"], kind="mergesort"
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print(f"Created {OUTPUT_PATH}")
    print(
        output.groupby(["experiment", "hospital", "split"], sort=True)
        .size()
        .rename("patients")
        .to_string()
    )


if __name__ == "__main__":
    main()
