"""Clinical baselines - qSOFA, SIRS, NEWS2 and a partial SOFA computed hour by hour from the same data.

Question: how much do the ML models add over the bedside scores a clinician already uses?

Scores (causal: last observation carried forward; a component never measured so far scores 0 = normal, as
in clinical practice). PhysioNet 2019 lacks some inputs, so every score is a documented approximation:
  * qSOFA (0-2)   : Resp >= 22, SBP <= 100. Altered mentation (GCS) is not available.
  * SIRS (0-4)    : Temp > 38 or < 36; HR > 90; Resp > 20 or PaCO2 < 32; WBC > 12 or < 4 (no band count).
  * NEWS2 (0-17)  : Resp, SpO2 (scale 1), supplemental O2 (proxy: FiO2 > 0.21), SBP, HR, Temp.
                    Consciousness (AVPU) is not available.
  * SOFA-partial  : coagulation (Platelets), liver (Bilirubin_total), renal (Creatinine), cardiovascular
    (0-13)          (MAP < 70 -> 1; vasopressors not available). Respiratory SOFA needs PaO2 (not available).
  * dSOFA-partial : SOFA-partial minus its minimum so far in the stay (acute increase, closest to the
                    Sepsis-3 definition behind the labels).

Evaluation on the same cohort as the README table (dev_subset `val`; `test` stays locked):
  * AUROC / AUPRC of the raw score (threshold-free), with patient-level bootstrap 95% CIs and paired
    differences against LightGBM and GRU-D (seed-averaged predictions saved by 07_interp_physiology_vs_process.py).
  * Utility at the standard clinical cut-off and at the best integer cut-off searched on `val` (optimistic,
    as the threshold search used for the ML models).
  * Brier / ECE after a monotone logistic recalibration fitted on `train` hours (scores are not probabilities).
  * Patient-level alarm summary at the standard cut-off (same definition as 08_case_studies_hour0.py).

Run:  python src/09_clinical_baselines.py      Outputs: results/clinical_baselines/
"""
import os, sys, json, time, argparse, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from metrics import compute_normalized_utility, expected_calibration_error  # noqa: E402


def _import_script(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SRC_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


I07 = _import_script("interp07", "07_interp_physiology_vs_process.py")
I08 = _import_script("cases08", "08_case_studies_hour0.py")
ROOT_DIR, CLINICAL_COLS, SEEDS = I07.ROOT_DIR, I07.CLINICAL_COLS, I07.SEEDS
STANDARD_CUTOFF = {"qSOFA": 2, "SIRS": 2, "NEWS2": 5, "SOFA-partial": 2, "dSOFA-partial": 2}
SCORE_COLORS = {"qSOFA": "#9467bd", "SIRS": "#8c564b", "NEWS2": "#e377c2", "SOFA-partial": "#bcbd22",
                "dSOFA-partial": "#17becf", "LightGBM": "#1f77b4", "GRU-D": "#d62728"}


# --------------------------------------------------------------------------------------------- scores
def _bands(x, edges, points):
    """Piecewise-constant points: points[i] for edges[i-1] < x <= edges[i]; NaN -> 0 (never measured)."""
    out = np.asarray(points)[np.searchsorted(edges, x, side="left")].astype(float)
    return np.where(np.isnan(x), 0.0, out)


def compute_scores(raw):
    """raw: (T, 34) clinical matrix with NaN. Returns {score_name: (T,) array}, all causal."""
    v = pd.DataFrame(raw, columns=CLINICAL_COLS).ffill()
    g = lambda c: v[c].to_numpy(dtype=float)
    hr, resp, temp, sbp, map_, spo2 = g("HR"), g("Resp"), g("Temp"), g("SBP"), g("MAP"), g("O2Sat")
    fio2 = g("FiO2"); fio2 = np.where(fio2 > 1.0, fio2 / 100.0, fio2)          # a few rows are charted in %
    wbc, paco2, plt_, bili, creat = g("WBC"), g("PaCO2"), g("Platelets"), g("Bilirubin_total"), g("Creatinine")
    with np.errstate(invalid="ignore"):
        qsofa = (resp >= 22).astype(float) + (sbp <= 100).astype(float)
        sirs = (((temp > 38) | (temp < 36)).astype(float) + (hr > 90).astype(float)
                + ((resp > 20) | (paco2 < 32)).astype(float) + ((wbc > 12) | (wbc < 4)).astype(float))
        on_o2 = (fio2 > 0.21).astype(float) * 2.0
        cv = (map_ < 70).astype(float)
    news2 = (_bands(resp, [8, 11, 20, 24], [3, 1, 0, 2, 3])
             + _bands(spo2, [91, 93, 95], [3, 2, 1, 0])
             + on_o2
             + _bands(sbp, [90, 100, 110, 219], [3, 2, 1, 0, 3])
             + _bands(hr, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])
             + _bands(temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2]))
    sofa = (np.where(np.isnan(plt_), 0, np.select([plt_ < 20, plt_ < 50, plt_ < 100, plt_ < 150], [4, 3, 2, 1], 0))
            + np.where(np.isnan(bili), 0, np.select([bili >= 12, bili >= 6, bili >= 2, bili >= 1.2], [4, 3, 2, 1], 0))
            + np.where(np.isnan(creat), 0, np.select([creat >= 5, creat >= 3.5, creat >= 2, creat >= 1.2], [4, 3, 2, 1], 0))
            + cv)
    dsofa = sofa - np.minimum.accumulate(sofa)
    return {"qSOFA": qsofa, "SIRS": sirs, "NEWS2": news2, "SOFA-partial": sofa, "dSOFA-partial": dsofa}


# ----------------------------------------------------------------------------------------- evaluation
def per_patient(flat, lengths):
    return I08.per_patient(flat, lengths)


def utility_at(y_list, s_list, cutoff):
    return compute_normalized_utility(y_list, [(s >= cutoff).astype(int) for s in s_list])


def best_cutoff(y_list, s_list):
    cands = np.unique(np.concatenate(s_list))
    cands = cands[cands > 0] if np.any(cands > 0) else cands
    res = [(float(c), utility_at(y_list, s_list, c)) for c in cands]
    return max(res, key=lambda r: r[1])


def recalibrate(train_scores, y_train, val_scores):
    # one feature and ~270k training hours: the default regularisation is negligible
    lr = LogisticRegression(max_iter=1000).fit(train_scores.reshape(-1, 1), y_train)
    return lr.predict_proba(val_scores.reshape(-1, 1))[:, 1]


def bootstrap(y_list, methods, ref_names, n_boot, seed=0):
    """Patient-level bootstrap of AUROC/AUPRC for each method, and paired differences vs each reference."""
    lengths = np.array([len(y) for y in y_list]); offs = np.concatenate([[0], np.cumsum(lengths)])
    rows = [np.arange(offs[i], offs[i + 1]) for i in range(len(y_list))]
    y = np.concatenate(y_list); rng = np.random.default_rng(seed)
    boot = {m: {"auroc": [], "auprc": []} for m in methods}
    for _ in range(n_boot):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(y_list), len(y_list))])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for m, s in methods.items():
            boot[m]["auroc"].append(roc_auc_score(yy, s[idx])); boot[m]["auprc"].append(average_precision_score(yy, s[idx]))
    out = []
    for m, s in methods.items():
        r = {"method": m, "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s)}
        for k in ("auroc", "auprc"):
            b = np.array(boot[m][k]); r[f"{k}_ci95"] = np.percentile(b, [2.5, 97.5]).round(4).tolist()
            for ref in ref_names:
                if ref in methods and ref != m:
                    d = np.array(boot[ref][k]) - b
                    r[f"{k}_gap_vs_{ref}"] = float(np.mean(d))
                    r[f"{k}_gap_vs_{ref}_ci95"] = np.percentile(d, [2.5, 97.5]).round(4).tolist()
        out.append(r)
    return pd.DataFrame(out)


# -------------------------------------------------------------------------------------------- figures
def fig_comparison(boot_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    d = boot_df.iloc[::-1]
    for ax, k, title in [(axes[0], "auroc", "AUROC"), (axes[1], "auprc", "AUPRC (hourly prevalence ≈ 2%)")]:
        lo = d[k] - d[f"{k}_ci95"].apply(lambda v: v[0]); hi = d[f"{k}_ci95"].apply(lambda v: v[1]) - d[k]
        ax.barh(d["method"], d[k], xerr=[lo, hi], capsize=3, color=[SCORE_COLORS[m] for m in d["method"]],
                edgecolor="black", linewidth=0.5)
        ax.set_title(title); ax.grid(axis="x", alpha=0.3)
        if k == "auroc":
            ax.set_xlim(0.45, max(0.9, float(d[k].max()) + 0.05)); ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    fig.suptitle("Clinical scores vs. ML models on the same val patients (patient-level bootstrap 95% CI)")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def fig_trajectories(methods, rel, out_path):
    hours = np.arange(-24, 4)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
    for ax, (m, s) in zip(axes.ravel(), methods.items()):
        sep = [s[rel == h].mean() if np.any(rel == h) else np.nan for h in hours]
        ax.plot(hours, sep, "-o", ms=3, color=SCORE_COLORS[m], label="septic patients")
        ax.axhline(s[np.isnan(rel)].mean(), color="black", ls="--", lw=1, label="non-septic (mean over stay)")
        ax.axvline(0, color="red", lw=0.8); ax.axvspan(-12, 3, color="green", alpha=0.08)
        ax.set_title(m); ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(methods):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("hours relative to clinical onset")
    fig.suptitle("Mean score / predicted risk around sepsis onset (val; green = utility reward window)")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "clinical_baselines"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, "data", "cache", "interpretability"))
    ap.add_argument("--ml-probs", default=os.path.join(ROOT_DIR, "results", "interpretability", "val_probs.npz"),
                    help="validation predictions saved by 07_interp_physiology_vs_process.py (optional)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--max-patients", type=int, default=0, help="cap per split (smoke tests only)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    meta = pd.read_csv(args.splits)
    train_p = I07.load_cohort(meta, "train", args.cache_dir, args.max_patients)
    val_p = I07.load_cohort(meta, "val", args.cache_dir, args.max_patients)
    y_val = [p["y"].astype(int) for p in val_p]
    y_tr_flat = np.concatenate([p["y"].astype(int) for p in train_p])
    lengths = [len(y) for y in y_val]
    tr_scores = [compute_scores(p["raw"]) for p in train_p]
    va_scores = [compute_scores(p["raw"]) for p in val_p]
    names = list(STANDARD_CUTOFF)
    print(f"train {len(train_p)} / val {len(val_p)} patients ({sum(y.max() for y in y_val)} septic in val)")

    rows, alarm_rows, flat_methods = [], [], {}
    for n in names:
        s_list = [d[n] for d in va_scores]; s_flat = np.concatenate(s_list)
        p_cal = recalibrate(np.concatenate([d[n] for d in tr_scores]), y_tr_flat, s_flat)
        k_best, u_best = best_cutoff(y_val, s_list)
        y_flat = np.concatenate(y_val)
        rows.append({"method": n, "standard_cutoff": f">= {STANDARD_CUTOFF[n]}",
                     "utility_standard_cutoff": round(utility_at(y_val, s_list, STANDARD_CUTOFF[n]), 4),
                     "best_cutoff_on_val": f">= {k_best:g}", "utility_best_cutoff": round(u_best, 4),
                     "auroc": round(roc_auc_score(y_flat, s_flat), 4), "auprc": round(average_precision_score(y_flat, s_flat), 4),
                     "brier_recalibrated": round(brier_score_loss(y_flat, p_cal), 4),
                     "ece_recalibrated": round(expected_calibration_error(y_flat, p_cal), 4),
                     "hours_alarmed_at_standard_%": round(100 * float(np.mean(s_flat >= STANDARD_CUTOFF[n])), 2)})
        summary, _ = I08.alarm_summary(y_val, s_list, STANDARD_CUTOFF[n])
        alarm_rows.append({"method": n, **summary})
        flat_methods[n] = s_flat
        print(f"[{n}] AUROC {rows[-1]['auroc']:.4f} AUPRC {rows[-1]['auprc']:.4f} "
              f"utility@std {rows[-1]['utility_standard_cutoff']:.4f} utility@best {u_best:.4f} (cut-off >= {k_best:g})")

    refs = []
    if os.path.exists(args.ml_probs):
        npz = dict(np.load(args.ml_probs, allow_pickle=False))
        if list(npz["patient_id"]) == [p["patient_id"] for p in val_p]:
            for m, prefix in [("LightGBM", "lgbm_full"), ("GRU-D", "grud_full")]:
                keys = [f"{prefix}_seed{s}" for s in SEEDS]
                if all(k in npz for k in keys):
                    flat_methods[m] = np.mean([npz[k] for k in keys], axis=0); refs.append(m)
        else:
            print("WARNING: val_probs.npz does not match this val cohort; ML models left out of the comparison.")
    else:
        print(f"NOTE: {args.ml_probs} not found; run 07_interp_physiology_vs_process.py to add the ML comparison.")

    table = pd.DataFrame(rows); table.to_csv(os.path.join(args.out_dir, "clinical_scores_val.csv"), index=False)
    alarms = pd.DataFrame(alarm_rows); alarms.to_csv(os.path.join(args.out_dir, "clinical_scores_alarm_summary.csv"), index=False)
    print(f"\n[Bootstrap] {args.n_boot} patient-level resamples...")
    boot_df = bootstrap(y_val, flat_methods, refs, args.n_boot)
    boot_df.to_csv(os.path.join(args.out_dir, "auroc_auprc_bootstrap.csv"), index=False)
    fig_comparison(boot_df, os.path.join(args.out_dir, "fig_clinical_vs_ml.png"))
    fig_trajectories(flat_methods, I07.hour_relative_to_onset(val_p), os.path.join(args.out_dir, "fig_score_trajectories.png"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"standard_cutoffs": STANDARD_CUTOFF, "ml_references": refs,
                                "runtime_min": round((time.time() - t0) / 60, 1)}, f, indent=2)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n=== Clinical scores on val (dev_subset) ===\n" + table.to_string(index=False))
    show = boot_df.copy()
    for c in [c for c in show.columns if c.endswith("ci95")]:
        show[c] = show[c].apply(lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, list) else "")
    print("\n=== AUROC / AUPRC with 95% CI (gap = reference - method) ===\n" + show.round(4).to_string(index=False))
    print("\n=== Patient-level alarms at the standard cut-off ===\n"
          + alarms[["method", "sensitivity_patient_level", "non_septic_patients_with_any_alarm_%",
                    "false_alarm_hours_per_non_septic_patient_day", "patients_alarmed_per_detected_case"]].round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
