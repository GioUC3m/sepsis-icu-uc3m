import numpy as np
import pandas as pd
import lightgbm as lgb

from metrics import evaluate_predictions


def evaluate_cross_hospital_predictions(y_val, val_probs, y_test, test_probs):
    val_result = evaluate_predictions(y_val, val_probs)
    test_result = evaluate_predictions(
        y_test, test_probs, threshold=val_result["threshold"]
    )
    return {
        "val": val_result,
        "test": test_result,
        "utility_gap": round(
            val_result["utility_score"] - test_result["utility_score"], 4
        ),
    }


def to_tabular_features(patients):
    features = np.vstack([
        np.hstack([
            pd.DataFrame(patient["raw"]).ffill().to_numpy(dtype=np.float32),
            patient["demo"],
            patient["mask"],
            patient["delta_t"],
        ])
        for patient in patients
    ])
    labels = [patient["y"].astype(np.int32) for patient in patients]
    return features, labels


def split_flat_predictions(flat_probs, patients):
    predictions, offset = [], 0
    for patient in patients:
        length = len(patient["y"])
        predictions.append(flat_probs[offset:offset + length])
        offset += length
    return predictions


def evaluate_lgbm_cross_hospital(
    train_pacs, val_pacs, test_pacs, y_val_list, y_test_list, seeds
):
    X_train, y_train_list = to_tabular_features(train_pacs)
    X_val, _ = to_tabular_features(val_pacs)
    X_test, _ = to_tabular_features(test_pacs)
    y_train = np.concatenate(y_train_list)
    runs = []

    for seed in seeds:
        clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=250,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_train, y_train)
        val_probs = split_flat_predictions(clf.predict_proba(X_val)[:, 1], val_pacs)
        test_probs = split_flat_predictions(clf.predict_proba(X_test)[:, 1], test_pacs)
        evaluation = evaluate_cross_hospital_predictions(
            y_val_list, val_probs, y_test_list, test_probs
        )
        runs.append({"seed": seed, **evaluation})
    return runs


def evaluate_lgbm_subset(train_pacs, val_pacs, y_val_list, seeds):
    X_train, y_train_list = to_tabular_features(train_pacs)
    X_val, _ = to_tabular_features(val_pacs)
    y_train = np.concatenate(y_train_list)
    runs = []

    for seed in seeds:
        clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=250,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_train, y_train)
        val_probs = split_flat_predictions(clf.predict_proba(X_val)[:, 1], val_pacs)
        runs.append(evaluate_predictions(y_val_list, val_probs))
    return runs


def summarize_results(folds, experiments):
    metric_names = ["utility_score", "auprc", "auroc", "brier_score", "ece"]
    summary_rows, display_rows = [], []

    for experiment, _, _ in experiments:
        fold = folds[experiment]
        direction = f'{fold["source_hospital"]} -> {fold["target_hospital"]}'
        for model_name, runs in fold["models"].items():
            row = {"experiment": experiment, "model": model_name}
            display_row = {"Direction": direction, "Model": model_name}

            for split_name in ("val", "test"):
                frame = pd.DataFrame([run[split_name] for run in runs])
                for metric in metric_names:
                    values = frame[metric]
                    row[f"{split_name}_{metric}_mean"] = values.mean()
                    row[f"{split_name}_{metric}_std"] = values.std()

            gaps = pd.Series([run["utility_gap"] for run in runs])
            row["utility_gap_mean"] = gaps.mean()
            row["utility_gap_std"] = gaps.std()
            display_row["Val Utility"] = (
                f'{row["val_utility_score_mean"]:.4f} ± '
                f'{row["val_utility_score_std"]:.4f}'
            )
            display_row["Test Utility"] = (
                f'{row["test_utility_score_mean"]:.4f} ± '
                f'{row["test_utility_score_std"]:.4f}'
            )
            display_row["Gap (val - test)"] = (
                f'{row["utility_gap_mean"]:.4f} ± {row["utility_gap_std"]:.4f}'
            )
            for metric, label in [
                ("auprc", "Test AUPRC"),
                ("auroc", "Test AUROC"),
                ("brier_score", "Test Brier"),
                ("ece", "Test ECE"),
            ]:
                display_row[label] = (
                    f'{row[f"test_{metric}_mean"]:.4f} ± '
                    f'{row[f"test_{metric}_std"]:.4f}'
                )
            summary_rows.append(row)
            display_rows.append(display_row)

    return pd.DataFrame(summary_rows), pd.DataFrame(display_rows)
