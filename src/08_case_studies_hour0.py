"""Interpretability II - Patient case studies and the 'septic at admission' sensitivity check.

Requires the outputs of 07_interp_physiology_vs_process.py (results/interpretability/val_probs.npz).

(1) Sensitivity check - patients already septic at ICU admission (SepsisLabel == 1 at hour 0).
    For them the shifted label is positive from the first row, so "early" prediction is impossible and the
    task degenerates into detection of a present condition. We report:
      * how many septic patients have the onset so early that a 6 h-ahead warning is impossible;
      * metrics on val with and without these patients (same alarm threshold), for LightGBM and GRU-D;
      * LightGBM retrained WITHOUT them (train) and evaluated without them (val): 2 x 2 design.
(2) Alarm-level summary of the LightGBM model (seed-averaged): detection rate before onset, lead time of
    the first alarm, false alarms per non-septic patient-day and alarms per detected case.
(3) Case studies chosen by a fixed, pre-declared rule (no cherry-picking): the MEDIAN patient of each group
      * true positive  : septic, >= 1 alarm in the reward window [onset-12h, onset+3h] -> median lead time;
      * missed case    : septic, no alarm in that window                              -> median maximum risk;
      * false positive : non-septic with >= 1 alarm                   -> median number of alarm hours.
    Each case shows risk vs threshold, vital signs, laboratory measurements (when they were ordered) and the
    per-hour SHAP of the features that contribute most for that patient.

Run:  python src/08_case_studies_hour0.py
Outputs: results/interpretability/
"""
import os, sys, json, argparse, importlib.util
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from metrics import evaluate_predictions, find_best_threshold  # noqa: E402

spec = importlib.util.spec_from_file_location("interp07", os.path.join(SRC_DIR, "07_interp_physiology_vs_process.py"))
I07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(I07)
ROOT_DIR, resolve = I07.ROOT_DIR, I07.resolve
SEEDS, CLINICAL_COLS, DT_OPTIMAL = I07.SEEDS, I07.CLINICAL_COLS, I07.DT_OPTIMAL
VITALS = ["HR", "Resp", "Temp", "MAP", "O2Sat"]
LABS = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total", "BUN"]


def first_label(y):
    return int(np.argmax(y == 1)) if y.max() == 1 else None


def per_patient(flat, lengths):
    out, i = [], 0
    for L in lengths:
        out.append(flat[i:i + L]); i += L
    return out


# ------------------------------------------------------------------------------- (1) hour-0 sensitivity
def onset_profile(meta_val, y_list):
    septic = [(pid, first_label(y)) for pid, y in zip(meta_val["patient_id"], y_list) if y.max() == 1]
    onsets = np.array([o for _, o in septic])                       # first positive label (= onset - 6 h)
    return {"n_septic_val": len(onsets),
            "label_positive_at_hour0": int(np.sum(onsets == 0)),
            "clinical_onset_within_first_6h (no 6h warning possible)": int(np.sum(onsets - DT_OPTIMAL <= 6)),
            "clinical_onset_within_first_12h": int(np.sum(onsets - DT_OPTIMAL <= 12)),
            "median_first_label_hour": float(np.median(onsets)) if len(onsets) else None}


def eval_subsets(y_list, probs_list, keep_mask, threshold):
    """Metrics on all patients and on patients not septic at admission, with the SAME threshold."""
    sub_y = [y for y, k in zip(y_list, keep_mask) if k]
    sub_p = [p for p, k in zip(probs_list, keep_mask) if k]
    return (evaluate_predictions(y_list, probs_list, threshold=threshold),
            evaluate_predictions(sub_y, sub_p, threshold=threshold))


def hour0_sensitivity(npz, y_list, keep_mask, args):
    rows = []
    for model, prefix in [("LightGBM", "lgbm_full"), ("GRU-D", "grud_full")]:
        if f"{prefix}_seed{SEEDS[0]}" not in npz:
            continue
        for seed in SEEDS:
            probs = per_patient(npz[f"{prefix}_seed{seed}"], npz["lengths"])
            th, _ = find_best_threshold(y_list, probs)
            r_all, r_sub = eval_subsets(y_list, probs, keep_mask, th)
            rows += [{"model": model, "train_set": "all", "eval_set": "all val", "seed": seed, **r_all},
                     {"model": model, "train_set": "all", "eval_set": "val without septic-at-admission", "seed": seed, **r_sub}]
    # LightGBM retrained without septic-at-admission patients (train), evaluated without them (val)
    meta = pd.read_csv(args.splits)
    train_p = I07.load_cohort(meta, "train", args.cache_dir, args.max_patients)
    val_p = I07.load_cohort(meta, "val", args.cache_dir, args.max_patients)
    tr_keep = [p for p in train_p if not p["septic_at_admission"]]
    va_keep = [p for p in val_p if not p["septic_at_admission"]]
    X_tr, y_tr = I07.to_tab(tr_keep); X_va, _ = I07.to_tab(va_keep)
    y_va_list = [p["y"].astype(int) for p in va_keep]
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(**I07.LGBM_PARAMS, random_state=seed).fit(X_tr, y_tr)
        probs = I07.split_flat(clf.predict_proba(X_va)[:, 1], va_keep)
        rows.append({"model": "LightGBM", "train_set": "without septic-at-admission",
                     "eval_set": "val without septic-at-admission", "seed": seed, **evaluate_predictions(y_va_list, probs)})
    df = pd.DataFrame(rows)
    info = {"train_patients_removed": len(train_p) - len(tr_keep), "val_patients_removed": len(val_p) - len(va_keep)}
    return df, info


# ---------------------------------------------------------------------------- (2) alarm-level summary
def alarm_summary(y_list, probs, th):
    lead, detected, missed, fp_alarm_hours, fp_patients, non_septic_hours, alarms_septic = [], 0, 0, 0, 0, 0, 0
    groups = {"tp": [], "fn": [], "fp": []}
    for i, (y, p) in enumerate(zip(y_list, probs)):
        alarm = p >= th
        if y.max() == 1:
            onset = first_label(y) - DT_OPTIMAL                       # clinical onset hour
            lo = max(onset - 12, 0)                                    # utility reward window [-12 h, +3 h]
            in_window = lo + np.where(alarm[lo: onset + 4])[0]
            alarms_septic += int(alarm.sum())
            if len(in_window):
                detected += 1; lead.append(onset - in_window[0]); groups["tp"].append((i, onset - in_window[0]))
            else:
                missed += 1; groups["fn"].append((i, float(p.max())))
        else:
            non_septic_hours += len(y); fp_alarm_hours += int(alarm.sum())
            if alarm.any():
                fp_patients += 1; groups["fp"].append((i, int(alarm.sum())))
    n_septic, n_non = detected + missed, sum(1 for y in y_list if y.max() == 0)
    summary = {"threshold": th, "septic_patients": n_septic, "detected_in_window_[-12h,+3h]": detected,
               "sensitivity_patient_level": detected / max(n_septic, 1),
               "median_lead_time_h_(first_alarm_in_window_to_onset)": float(np.median(lead)) if lead else None,
               "iqr_lead_time_h": [float(np.percentile(lead, 25)), float(np.percentile(lead, 75))] if lead else None,
               "non_septic_patients_with_any_alarm_%": 100 * fp_patients / max(n_non, 1),
               "false_alarm_hours_per_non_septic_patient_day": 24 * fp_alarm_hours / max(non_septic_hours, 1),
               "patients_alarmed_per_detected_case": (detected + fp_patients) / max(detected, 1)}
    return summary, groups


def pick_median(items):
    """Index of the item whose score is the median of the group (deterministic, ties -> lowest index)."""
    if not items:
        return None
    scores = np.array([s for _, s in items], dtype=float)
    return items[int(np.argmin(np.abs(scores - np.median(scores))))][0]


# ------------------------------------------------------------------------------------ (3) case studies
def plot_cases(cases, meta_val, y_list, probs, shap_pp, feat_names, th, out_path):
    fig, axes = plt.subplots(4, len(cases), figsize=(6 * len(cases), 13), sharex="col", squeeze=False)
    for c, (title, idx) in enumerate(cases):
        row = meta_val.iloc[idx]
        df = pd.read_csv(resolve(row["filepath"]), sep="|")
        y, p, t = y_list[idx], probs[idx], np.arange(len(y_list[idx]))
        onset = first_label(y) - DT_OPTIMAL if y.max() == 1 else None
        ax = axes[0, c]
        ax.plot(t, p, color="black", lw=1.5, label="predicted risk"); ax.axhline(th, color="orange", ls="--", label="alarm threshold")
        ax.fill_between(t, 0, 1, where=p >= th, color="orange", alpha=0.15, transform=ax.get_xaxis_transform(), label="alarm on")
        if onset is not None:
            for a in axes[:, c]:
                a.axvline(onset, color="red", lw=1)
            ax.axvspan(onset - 12, onset + 3, color="green", alpha=0.08, label="utility reward window")
        ax.set_title(f"{title}\npatient {row['patient_id']} (hospital {row['hospital']})"); ax.set_ylabel("risk")
        ax.set_ylim(0, max(1.05 * p.max(), th * 1.5)); ax.legend(fontsize=7, loc="upper left")
        ax = axes[1, c]
        for v in VITALS:
            s = df[v]; z = (s - s.mean()) / (s.std() + 1e-6)
            ax.plot(t, z.ffill(), lw=1, label=v)
        ax.set_ylabel("vital signs (z-score within patient)"); ax.legend(fontsize=7, ncol=3, loc="upper left")
        ax = axes[2, c]
        for k, v in enumerate(LABS):
            obs = df[v].notna().to_numpy()
            ax.scatter(t[obs], np.full(obs.sum(), k), marker="|", s=120)
            for tt, val in zip(t[obs], df[v][obs]):
                ax.annotate(f"{val:.3g}", (tt, k + 0.15), fontsize=6)
        ax.set_yticks(range(len(LABS))); ax.set_yticklabels(LABS); ax.set_ylim(-0.5, len(LABS) - 0.2)
        ax.set_ylabel("lab ordered (value)")
        ax = axes[3, c]
        sp = shap_pp[idx]
        top = np.argsort(np.abs(sp).sum(0))[::-1][:6]
        for j in top:
            ax.plot(t, sp[:, j], lw=1.2, label=feat_names[j])
        ax.axhline(0, color="black", lw=0.6); ax.set_ylabel("SHAP (log-odds)"); ax.set_xlabel("hours since ICU admission")
        ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.suptitle("Case studies (LightGBM full, seed-averaged; red line = clinical onset). "
                 "Representative = median patient of each group.", y=1.0)
    fig.tight_layout(); fig.savefig(out_path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "interpretability"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, "data", "cache", "interpretability"))
    ap.add_argument("--max-patients", type=int, default=0, help="must match the value used for 07 (smoke tests)")
    args = ap.parse_args()
    npz_path = os.path.join(args.out_dir, "val_probs.npz")
    if not os.path.exists(npz_path):
        sys.exit(f"{npz_path} not found: run src/07_interp_physiology_vs_process.py first.")
    npz = dict(np.load(npz_path, allow_pickle=False))
    meta = pd.read_csv(args.splits).set_index("patient_id")
    meta_val = meta.loc[npz["patient_id"]].reset_index()               # same order as the saved predictions
    lengths = npz["lengths"]
    y_list = [pd.read_csv(resolve(fp), sep="|")["SepsisLabel"].to_numpy(dtype=int) for fp in meta_val["filepath"]]
    assert all(len(y) == L for y, L in zip(y_list, lengths)), "val_probs.npz does not match the val cohort"
    keep_mask = (meta_val["septic_at_admission"] == 0).to_numpy()

    # (1)
    profile = onset_profile(meta_val, y_list)
    h0, removed = hour0_sensitivity(npz, y_list, keep_mask, args)
    h0.to_csv(os.path.join(args.out_dir, "hour0_sensitivity_per_seed.csv"), index=False)
    cols = ["utility_score", "auroc", "auprc", "brier_score", "ece"]
    h0_sum = I07.summarise(h0, ["model", "train_set", "eval_set"], cols)
    h0_sum.to_csv(os.path.join(args.out_dir, "hour0_sensitivity_summary.csv"), index=False)

    # (2) + (3) on the seed-averaged LightGBM model
    probs = per_patient(np.mean([npz[f"lgbm_full_seed{s}"] for s in SEEDS], axis=0), lengths)
    th, _ = find_best_threshold(y_list, probs)
    summary, groups = alarm_summary(y_list, probs, th)
    not_adm = lambda items: [(i, s) for i, s in items if keep_mask[i]]   # case studies exclude septic-at-admission
    cases = [(name, pick_median(not_adm(groups[g]))) for name, g in
             [("True positive (median lead time)", "tp"), ("Missed case (median max risk)", "fn"),
              ("False positive (median # alarm hours)", "fp")]]
    cases = [(n, i) for n, i in cases if i is not None]
    shap_pp = per_patient(npz["shap_mean"], lengths)
    plot_cases(cases, meta_val, y_list, probs, shap_pp, list(npz["feature_names"]), th,
               os.path.join(args.out_dir, "fig_case_studies.png"))
    out = {"onset_profile_val": profile, "hour0_removed": removed, "alarm_summary_lightgbm": summary,
           "case_studies": {n: str(meta_val.iloc[i]["patient_id"]) for n, i in cases}}
    with open(os.path.join(args.out_dir, "case_studies_and_hour0.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)

    pd.set_option("display.width", 250)
    print("=== Onset profile of septic patients (val) ===\n" + json.dumps(profile, indent=2))
    print(f"\nRemoved as septic-at-admission: {removed}")
    print("\n=== Hour-0 sensitivity (mean ± std over seeds) ===\n" + h0_sum.to_string(index=False))
    print("\n=== Alarm-level summary (LightGBM, seed-averaged) ===\n" + json.dumps(summary, indent=2, default=float))
    print("\nCase studies: " + json.dumps(out["case_studies"]))
    print(f"Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
