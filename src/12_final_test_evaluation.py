"""Final, one-shot evaluation on the locked `test` split.

Protocol (fixed before looking at `test`, as agreed by the team):
  * Training data: `dev_subset` train patients (same as every validation result in the README/poster).
  * Models: LightGBM (values + masks + delta_t), GRU-D and SeFT, trained with the UNCHANGED code of
    metrics_cross_hospital.py / 03_train_grud.py / 04_train_seft.py, seeds [42, 100, 2026].
  * Everything that is tuned is tuned on `dev_subset` val only:
      - alarm threshold: metrics.find_best_threshold (grid [0.02, 0.50]; see 11_threshold_analysis.py);
      - Platt recalibration (logistic regression on logit(p)); see 10_calibration.py;
      - cut-offs of the clinical scores (NEWS2, SIRS, qSOFA), as in 09_clinical_baselines.py.
  * Test set: ALL patients of the `test` split by default (--test-scope full, 6,051 patients), or only its
    dev_subset part (--test-scope dev).
  * Uncertainty: mean ± std over seeds, and patient-level bootstrap 95% CIs (seed-averaged predictions),
    including paired differences between methods.

Platt scaling is monotone, so it does not change AUROC, AUPRC or the alarms (the threshold is mapped with it);
it only changes calibration metrics, which are reported both before and after recalibration.

The script refuses to touch `test` unless --unlock-test is given. Run it ONCE:
    python src/12_final_test_evaluation.py --unlock-test
(~45 min on CPU). Outputs: results/final_test/ (per-seed metrics, bootstrap CIs, predictions, figure).
"""
import os, sys, json, time, pickle, argparse, platform, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader
from tqdm import tqdm

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from metrics import evaluate_predictions, find_best_threshold  # noqa: E402


def _import_script(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SRC_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


I07 = _import_script("interp07", "07_interp_physiology_vs_process.py")
I08 = _import_script("cases08", "08_case_studies_hour0.py")
I09 = _import_script("clin09", "09_clinical_baselines.py")
I10 = _import_script("calib10", "10_calibration.py")
I11 = _import_script("thresh11", "11_threshold_analysis.py")
GRUD_MOD = I07.GRUD_MOD
ROOT_DIR, SEEDS = I07.ROOT_DIR, I07.SEEDS
ML_MODELS = ["LightGBM", "GRU-D", "SeFT"]
CLINICAL = ["NEWS2", "SIRS", "qSOFA"]
COLORS = {"LightGBM": "#1f77b4", "GRU-D": "#d62728", "SeFT": "#2ca02c", "NEWS2": "#e377c2", "SIRS": "#8c564b",
          "qSOFA": "#9467bd"}


# ------------------------------------------------------------------------------------------------ data
def load_test(meta, scope, cache_dir, max_patients=0):
    sub = meta[meta["split"] == "test"]
    if scope == "dev":
        sub = sub[sub["dev_subset"] == 1]
    sub = sub.reset_index(drop=True)
    if max_patients and len(sub) > max_patients:
        sub = sub.sample(max_patients, random_state=42).reset_index(drop=True)
    cache = os.path.join(cache_dir, f"test_{scope}_{len(sub)}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    pats = []
    for _, row in tqdm(sub.iterrows(), total=len(sub), desc="Loading test"):
        raw, mask, x_last, delta_t, demo, y = GRUD_MOD.prepare_patient_sequence(pd.read_csv(I07.resolve(row["filepath"]), sep="|"))
        pats.append({"patient_id": row["patient_id"], "hospital": row["hospital"],
                     "septic_at_admission": int(row["septic_at_admission"]), "raw": raw, "mask": mask,
                     "x_last": x_last, "delta_t": delta_t, "demo": demo, "y": y})
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(pats, f)
    return pats


# ---------------------------------------------------------------------------------------------- models
def run_lightgbm(train_p, val_p, test_p, seed):
    X_tr, y_tr = I07.to_tab(train_p); X_va, _ = I07.to_tab(val_p); X_te, _ = I07.to_tab(test_p)
    clf = lgb.LGBMClassifier(**I07.LGBM_PARAMS, random_state=seed).fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_te)[:, 1]


def run_grud(train_p, val_p, test_p, seed):
    cm, cs, dm, ds = GRUD_MOD.compute_train_stats(train_p)
    norm = lambda pats, trunc: GRUD_MOD.normalize_patients(pats, cm, cs, dm, ds, truncate=trunc)
    loader = lambda data, shuffle: DataLoader(GRUD_MOD.SepsisSeqDataset(data), batch_size=64, shuffle=shuffle,
                                              collate_fn=GRUD_MOD.collate_patients)
    val_loader = loader(norm(val_p, False), False)
    y_val = [p["y"].astype(int) for p in val_p]
    _, val_probs, model = GRUD_MOD.train_single_seed(seed, loader(norm(train_p, True), True), val_loader, y_val)
    test_probs = GRUD_MOD.predict_grud(model, loader(norm(test_p, False), False))
    return np.concatenate(val_probs), np.concatenate(test_probs)


def run_seft(S04, train_p, val_p, test_p, seed):
    cm, cs, dm, ds = S04.compute_train_stats(train_p)
    norm = lambda pats, trunc: S04.normalize_patients(pats, cm, cs, dm, ds, truncate=trunc)
    loader = lambda data, shuffle: DataLoader(S04.SepsisSeqDataset(data), batch_size=64, shuffle=shuffle,
                                              collate_fn=S04.collate_patients)
    val_loader = loader(norm(val_p, False), False)
    y_val = [p["y"].astype(int) for p in val_p]
    _, val_probs, model = S04.train_single_seed(seed, loader(norm(train_p, True), True), val_loader, y_val)
    test_probs = S04.predict_seft(model, loader(norm(test_p, False), False))
    return np.concatenate(val_probs), np.concatenate(test_probs)


# --------------------------------------------------------------------------------------------- helpers
def platt_fit(y, p):
    return I10.fit_logistic_1d(I10.logit(p), y)


def platt_apply(ab, p):
    a, b = ab
    return 1 / (1 + np.exp(-(a + b * I10.logit(p))))


def evaluate_ml(y_val_list, y_te_list, p_val, p_te, lengths_val, lengths_te):
    """Threshold and Platt map from val; metrics on test (raw and recalibrated)."""
    pv, pt = I08.per_patient(p_val, lengths_val), I08.per_patient(p_te, lengths_te)
    th, val_u = find_best_threshold(y_val_list, pv)
    res = evaluate_predictions(y_te_list, pt, threshold=th)
    y_te = np.concatenate(y_te_list)
    ab = platt_fit(np.concatenate(y_val_list), p_val)
    raw_cal, platt_cal = I10.calibration_metrics(y_te, p_te), I10.calibration_metrics(y_te, platt_apply(ab, p_te))
    alarms, _ = I08.alarm_summary(y_te_list, pt, th)
    return {"threshold_from_val": th, "val_utility": val_u, "test_utility": res["utility_score"],
            "test_auroc": res["auroc"], "test_auprc": res["auprc"],
            "test_brier": raw_cal["brier"], "test_ece": raw_cal["ece_uniform10"],
            "test_pred_over_obs": raw_cal["citl_ratio_pred_over_obs"], "test_calibration_slope": raw_cal["calibration_slope"],
            "test_brier_platt": platt_cal["brier"], "test_ece_platt": platt_cal["ece_uniform10"],
            "test_pred_over_obs_platt": platt_cal["citl_ratio_pred_over_obs"],
            "test_calibration_slope_platt": platt_cal["calibration_slope"],
            "test_sensitivity_patient": alarms["sensitivity_patient_level"],
            "test_non_septic_alarmed_%": alarms["non_septic_patients_with_any_alarm_%"],
            "test_alarmed_per_detected": alarms["patients_alarmed_per_detected_case"],
            "test_median_lead_time_h": alarms["median_lead_time_h_(first_alarm_in_window_to_onset)"]}


def bootstrap_test(y_te_list, scores, thresholds, n_boot, refs, seed=0):
    """Patient-level bootstrap on test: AUROC, AUPRC and utility (threshold fixed from val) per method,
    plus paired differences method - ref. scores: {method: flat test scores}."""
    eng = I11.UtilityEngine(y_te_list)
    gains = {m: eng.per_patient_gain(s, thresholds[m]) for m, s in scores.items()}
    denom = eng.optimal - eng.inaction
    lengths = np.array([len(y) for y in y_te_list]); offs = np.concatenate([[0], np.cumsum(lengths)])
    rows = [np.arange(offs[i], offs[i + 1]) for i in range(len(y_te_list))]
    y = np.concatenate(y_te_list); n = len(y_te_list); rng = np.random.default_rng(seed)
    boot = {m: {"auroc": [], "auprc": [], "utility": []} for m in scores}
    for _ in tqdm(range(n_boot), desc="Bootstrap"):
        pi = rng.integers(0, n, n)
        idx = np.concatenate([rows[i] for i in pi]); yy = y[idx]
        if yy.min() == yy.max():
            continue
        for m, s in scores.items():
            boot[m]["auroc"].append(roc_auc_score(yy, s[idx])); boot[m]["auprc"].append(average_precision_score(yy, s[idx]))
            boot[m]["utility"].append(gains[m][pi].sum() / denom[pi].sum())
    point = {m: {"auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s),
                 "utility": gains[m].sum() / denom.sum()} for m, s in scores.items()}
    rows_out, diffs = [], []
    for m in scores:
        r = {"method": m, "threshold_or_cutoff_from_val": thresholds[m]}
        for k in ("utility", "auroc", "auprc"):
            b = np.array(boot[m][k]); r[k] = point[m][k]; r[f"{k}_ci95"] = np.percentile(b, [2.5, 97.5]).round(4).tolist()
        rows_out.append(r)
        if m not in refs:                                   # differences only between the listed methods
            continue
        for ref in refs[refs.index(m) + 1:]:
            if ref not in scores:
                continue
            d = {"method": m, "reference": ref}
            for k in ("utility", "auroc", "auprc"):
                dd = np.array(boot[m][k]) - np.array(boot[ref][k])
                d[f"{k}_diff"] = point[m][k] - point[ref][k]
                d[f"{k}_diff_ci95"] = np.percentile(dd, [2.5, 97.5]).round(4).tolist()
            diffs.append(d)
    return pd.DataFrame(rows_out), pd.DataFrame(diffs)


def fig_final(boot_df, y_te, p_avg, platt_avg, out_path, n_patients, n_septic):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    d = boot_df.iloc[::-1]
    for ax, k, title in [(axes[0], "utility", "Utility score (threshold / cut-off from val)"), (axes[1], "auroc", "AUROC")]:
        lo = d[k] - d[f"{k}_ci95"].apply(lambda v: v[0]); hi = d[f"{k}_ci95"].apply(lambda v: v[1]) - d[k]
        ax.barh(d["method"], d[k], xerr=[lo, hi], capsize=4, color=[COLORS.get(m, "grey") for m in d["method"]],
                edgecolor="black", linewidth=0.5)
        for yy, (v, ci) in enumerate(zip(d[k], d[f"{k}_ci95"])):
            ax.text(max(v, ci[1]), yy + 0.3, f" {v:.3f}", va="center", ha="left", fontsize=8)
        ax.set_title(title); ax.grid(axis="x", alpha=0.3)
    axes[1].set_xlim(0.5, 1.0)
    ax = axes[2]; lim = [5e-4, 1.0]
    ax.plot(lim, lim, color="grey", ls="--", lw=1, label="perfect calibration")
    rows = None
    for m, p in p_avg.items():
        for q, ls, lab in [(p, "-", m), (platt_avg[m], ":", f"{m} + Platt (fit on val)")]:
            edges = np.unique(np.quantile(q, np.linspace(0, 1, 11)))
            idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(edges) - 2)
            mp = [q[idx == b].mean() for b in range(len(edges) - 1)]; ob = [y_te[idx == b].mean() for b in range(len(edges) - 1)]
            ax.plot(mp, ob, ls, marker="o", ms=3, color=COLORS[m], label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.grid(alpha=0.3, which="both")
    ax.set_xlabel("mean predicted risk (10 quantile bins)"); ax.set_ylabel("observed rate"); ax.set_title("Calibration on test")
    ax.legend(fontsize=7)
    fig.suptitle(f"Final evaluation on the locked test split ({n_patients} patients, {n_septic} septic; "
                 f"seed-averaged predictions, patient-level bootstrap 95% CI)")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unlock-test", action="store_true", help="required: confirms the one-shot use of the test split")
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "final_test"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, "data", "cache", "interpretability"))
    ap.add_argument("--test-scope", choices=["full", "dev"], default="full")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-seft", action="store_true")
    ap.add_argument("--max-patients", type=int, default=0, help="cap per split (smoke tests only)")
    args = ap.parse_args()
    if not args.unlock_test:
        sys.exit("The test split is locked. Re-run with --unlock-test once the protocol is frozen (run it only once).")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time()
    meta = pd.read_csv(args.splits)
    train_p = I07.load_cohort(meta, "train", args.cache_dir, args.max_patients)
    val_p = I07.load_cohort(meta, "val", args.cache_dir, args.max_patients)
    test_p = load_test(meta, args.test_scope, args.cache_dir, args.max_patients)
    assert not ({p["patient_id"] for p in test_p} & {p["patient_id"] for p in train_p + val_p}), "patient overlap"
    y_val_list = [p["y"].astype(int) for p in val_p]; y_te_list = [p["y"].astype(int) for p in test_p]
    len_val = [len(y) for y in y_val_list]; len_te = [len(y) for y in y_te_list]
    y_val, y_te = np.concatenate(y_val_list), np.concatenate(y_te_list)
    n_septic = int(sum(y.max() for y in y_te_list))
    print(f"train {len(train_p)} | val {len(val_p)} | test ({args.test_scope}) {len(test_p)} patients, {n_septic} septic")

    models = [m for m in ML_MODELS if not (m == "SeFT" and args.skip_seft)]
    S04 = _import_script("seft04", "04_train_seft.py") if "SeFT" in models else None
    preds, rows = {m: {} for m in models}, []
    for m in models:
        for seed in SEEDS:
            print(f"\n[{m} | seed {seed}]")
            if m == "LightGBM":
                pv, pt = run_lightgbm(train_p, val_p, test_p, seed)
            elif m == "GRU-D":
                pv, pt = run_grud(train_p, val_p, test_p, seed)
            else:
                pv, pt = run_seft(S04, train_p, val_p, test_p, seed)
            preds[m][seed] = (pv, pt)
            rows.append({"model": m, "seed": seed, **evaluate_ml(y_val_list, y_te_list, pv, pt, len_val, len_te)})
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    np.savez_compressed(os.path.join(args.out_dir, "predictions.npz"),
                        val_patient_id=np.array([p["patient_id"] for p in val_p]), val_lengths=np.array(len_val),
                        test_patient_id=np.array([p["patient_id"] for p in test_p]), test_lengths=np.array(len_te),
                        test_hospital=np.array([p["hospital"] for p in test_p]),
                        **{f"{m}_seed{s}_{part}": preds[m][s][i] for m in models for s in SEEDS
                           for i, part in enumerate(["val", "test"])})
    per_seed = pd.DataFrame(rows); per_seed.to_csv(os.path.join(args.out_dir, "test_per_seed.csv"), index=False)
    summary = I07.summarise(per_seed, ["model"], [c for c in per_seed.columns if c not in ("model", "seed")])
    summary.to_csv(os.path.join(args.out_dir, "test_summary_mean_std.csv"), index=False)

    # seed-averaged predictions + clinical scores, patient-level bootstrap -----------------------------
    avg_val = {m: np.mean([preds[m][s][0] for s in SEEDS], axis=0) for m in models}
    avg_te = {m: np.mean([preds[m][s][1] for s in SEEDS], axis=0) for m in models}
    thresholds = {m: find_best_threshold(y_val_list, I08.per_patient(avg_val[m], len_val))[0] for m in models}
    platt = {m: platt_fit(y_val, avg_val[m]) for m in models}
    sc_val = {k: np.concatenate([I09.compute_scores(p["raw"])[k] for p in val_p]) for k in CLINICAL}
    sc_te = {k: np.concatenate([I09.compute_scores(p["raw"])[k] for p in test_p]) for k in CLINICAL}
    for k in CLINICAL:
        thresholds[k] = I09.best_cutoff(y_val_list, I08.per_patient(sc_val[k], len_val))[0]
    scores = {**avg_te, **sc_te}
    boot_df, diff_df = bootstrap_test(y_te_list, scores, thresholds, args.n_boot, refs=models + ["NEWS2"])
    boot_df.to_csv(os.path.join(args.out_dir, "test_bootstrap_ci.csv"), index=False)
    diff_df.to_csv(os.path.join(args.out_dir, "test_paired_differences.csv"), index=False)

    hosp = np.repeat(np.array([p["hospital"] for p in test_p]), len_te); hrows = []
    for m in models:
        for h in ("A", "B"):
            sel = hosp == h; ys = [y for y, p in zip(y_te_list, test_p) if p["hospital"] == h]
            u = evaluate_predictions(ys, I08.per_patient(avg_te[m][sel], [len(y) for y in ys]), threshold=thresholds[m])
            c_raw = I10.calibration_metrics(y_te[sel], avg_te[m][sel])
            c_pl = I10.calibration_metrics(y_te[sel], platt_apply(platt[m], avg_te[m][sel]))
            hrows.append({"model": m, "hospital": h, "utility": u["utility_score"], "auroc": u["auroc"], "auprc": u["auprc"],
                          "observed_rate": round(c_raw["observed_rate"], 4),
                          "pred_over_obs": round(c_raw["citl_ratio_pred_over_obs"], 3),
                          "pred_over_obs_platt": round(c_pl["citl_ratio_pred_over_obs"], 3)})
    by_h = pd.DataFrame(hrows); by_h.to_csv(os.path.join(args.out_dir, "test_by_hospital.csv"), index=False)

    fig_final(boot_df, y_te, avg_te, {m: platt_apply(platt[m], avg_te[m]) for m in models},
              os.path.join(args.out_dir, "fig_final_test.png"), len(test_p), n_septic)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "lightgbm": lgb.__version__, "torch": torch.__version__}
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"seeds": SEEDS, "models": models, "clinical_scores": CLINICAL,
                                "n_train": len(train_p), "n_val": len(val_p), "n_test": len(test_p),
                                "n_test_septic": n_septic, "thresholds_seed_averaged": thresholds,
                                "versions": versions, "runtime_min": round((time.time() - t0) / 60, 1)}, f, indent=2)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = ["model", "threshold_from_val", "val_utility", "test_utility", "test_auroc", "test_auprc", "test_brier",
            "test_ece", "test_calibration_slope", "test_brier_platt", "test_ece_platt", "test_calibration_slope_platt"]
    print("\n=== TEST, per seed (mean ± std over seeds) ===\n" + summary[cols].to_string(index=False))
    burden = ["model", "test_sensitivity_patient", "test_non_septic_alarmed_%", "test_alarmed_per_detected", "test_median_lead_time_h"]
    print("\n=== TEST, alarm burden ===\n" + summary[burden].to_string(index=False))
    print("\n=== TEST, seed-averaged predictions with patient-level bootstrap 95% CI ===\n" + boot_df.to_string(index=False))
    print("\n=== TEST, paired differences (method - reference) ===\n" + diff_df.to_string(index=False))
    print("\n=== TEST, by hospital (seed-averaged) ===\n" + by_h.to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
