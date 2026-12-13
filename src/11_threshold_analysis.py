"""Alarm-threshold analysis: is the threshold grid of metrics.find_best_threshold wide enough?

metrics.find_best_threshold searches np.linspace(0.02, 0.50, 49). For LightGBM the selected threshold is 0.02,
i.e. the lower edge of the grid, so the optimum may lie below it and the reported utility may be underestimated.
This script (it does NOT modify metrics.py) quantifies that:
  * utility vs. threshold on an extended log grid (0.001-0.5, plus the repo grid), per model and seed;
  * the optimum on the repo grid vs. on the extended grid (both selected on val, hence optimistic);
  * an honest estimate of both selection rules with 5-fold PATIENT-level cross-fitting inside val
    (threshold chosen on 4/5 of the patients, utility measured on the held-out 1/5);
  * alarm burden at each threshold (patient-level sensitivity, non-septic patients alarmed, false-alarm hours);
  * the optimal threshold per hospital (calibration showed that Hospital B is over-predicted).

The utility is vectorised: for every hour we precompute the utility of an alarm and of no alarm (they depend
only on the labels), which reproduces metrics.compute_normalized_utility exactly (checked at start-up).

Inputs: results/interpretability/val_probs.npz (LightGBM, GRU-D; script 07) and
        results/calibration/seft_val_probs.npz (SeFT; script 10). The `test` split stays locked.
Run:  python src/11_threshold_analysis.py      Outputs: results/threshold/
"""
import os, sys, json, time, argparse, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from metrics import compute_normalized_utility  # noqa: E402


def _import_script(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SRC_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


I07 = _import_script("interp07", "07_interp_physiology_vs_process.py")
I08 = _import_script("cases08", "08_case_studies_hour0.py")
ROOT_DIR, SEEDS = I07.ROOT_DIR, I07.SEEDS
REPO_GRID = np.linspace(0.02, 0.50, 49)                                   # metrics.find_best_threshold
EXT_GRID = np.unique(np.round(np.concatenate([np.logspace(-3, np.log10(0.5), 121), REPO_GRID]), 6))
MODEL_COLORS = {"LightGBM": "#1f77b4", "GRU-D": "#d62728", "SeFT": "#2ca02c"}
# constants of metrics.compute_patient_utility
DT_EARLY, DT_OPTIMAL, DT_LATE, MAX_U_TP, MIN_U_FN, U_FP, U_TN = -12, -6, 3.0, 1.0, -2.0, -0.05, 0.0


# --------------------------------------------------------------------------------- vectorised utility
def hourly_utilities(labels):
    """Per-hour utility of predicting 1 (u1) and 0 (u0), same rules as metrics.compute_patient_utility."""
    labels = np.asarray(labels, dtype=int); T = len(labels); t = np.arange(T, dtype=float)
    if not labels.any():
        return np.full(T, U_FP), np.full(T, U_TN)
    dt = t - (int(np.argmax(labels == 1)) - DT_OPTIMAL)
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b3 = -m3 * DT_OPTIMAL
    inside = dt <= DT_LATE
    u1 = np.where(dt >= DT_OPTIMAL, np.maximum(m2 * dt + b2, U_FP), np.maximum(m1 * dt + b1, U_FP))
    u0 = np.where(dt >= DT_OPTIMAL, m3 * dt + b3, 0.0)
    return np.where(inside, u1, 0.0), np.where(inside, u0, 0.0)


class UtilityEngine:
    def __init__(self, y_list):
        self.lengths = np.array([len(y) for y in y_list]); self.starts = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])
        u1, u0 = zip(*[hourly_utilities(y) for y in y_list])
        self.gain = np.concatenate(u1) - np.concatenate(u0)              # utility added by an alarm at that hour
        self.inaction = np.array([u.sum() for u in u0])
        self.optimal = np.array([compute_util_optimal(y) for y in y_list])

    def per_patient_gain(self, p, th):
        return np.add.reduceat(np.where(p >= th, self.gain, 0.0), self.starts)

    def normalized(self, p, th, sel=None):
        g = self.per_patient_gain(p, th)
        sel = slice(None) if sel is None else sel
        return float(g[sel].sum() / (self.optimal[sel].sum() - self.inaction[sel].sum()))

    def curve(self, p, grid, sel=None):
        return np.array([self.normalized(p, th, sel) for th in grid])


def compute_util_optimal(y):
    """Utility of the optimal policy (alarm exactly in [onset-12 h, onset+3 h]), as compute_normalized_utility."""
    u1, u0 = hourly_utilities(y)
    return float(np.where(optimal_mask(y), u1, u0).sum())


def optimal_mask(y):
    y = np.asarray(y, dtype=int); out = np.zeros(len(y), dtype=bool)
    if y.any():
        dt = np.arange(len(y)) - (int(np.argmax(y == 1)) - DT_OPTIMAL)
        out[(dt >= DT_EARLY) & (dt <= DT_LATE)] = True
    return out


def crossfit_utility(engine, p, grid, n_patients, n_folds=5, seed=0):
    """Threshold chosen on 4/5 of the patients, utility on the held-out 1/5; pooled over folds."""
    fold = np.random.default_rng(seed).permutation(n_patients) % n_folds
    gains, chosen = np.zeros(n_patients), []
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        th = grid[int(np.argmax(engine.curve(p, grid, tr)))]
        chosen.append(float(th))
        gains[te] = engine.per_patient_gain(p, th)[te]
    return float(gains.sum() / (engine.optimal.sum() - engine.inaction.sum())), chosen


# -------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "threshold"))
    ap.add_argument("--ml-probs", default=os.path.join(ROOT_DIR, "results", "interpretability", "val_probs.npz"))
    ap.add_argument("--seft-probs", default=os.path.join(ROOT_DIR, "results", "calibration", "seft_val_probs.npz"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    npz = dict(np.load(args.ml_probs, allow_pickle=False))
    pids, lengths = list(npz["patient_id"]), npz["lengths"]
    meta = pd.read_csv(args.splits).set_index("patient_id").loc[pids].reset_index()
    y_list = [pd.read_csv(I07.resolve(fp), sep="|")["SepsisLabel"].to_numpy(dtype=int) for fp in meta["filepath"]]
    assert [len(y) for y in y_list] == list(lengths)
    preds = {"LightGBM": {s: npz[f"lgbm_full_seed{s}"] for s in SEEDS}}
    if all(f"grud_full_seed{s}" in npz for s in SEEDS):
        preds["GRU-D"] = {s: npz[f"grud_full_seed{s}"] for s in SEEDS}
    if os.path.exists(args.seft_probs):
        z = dict(np.load(args.seft_probs, allow_pickle=False))
        if list(z["patient_id"]) == pids:
            preds["SeFT"] = {s: z[f"seft_seed{s}"] for s in SEEDS}
    engine = UtilityEngine(y_list)
    n = len(y_list); hosp = meta["hospital"].to_numpy()

    # exactness check against metrics.py
    p_chk = preds["LightGBM"][SEEDS[0]]; per = I08.per_patient(p_chk, lengths)
    for th in (0.005, 0.02, 0.1):
        ref = compute_normalized_utility(y_list, [(q >= th).astype(int) for q in per])
        assert abs(ref - engine.normalized(p_chk, th)) < 1e-9, (th, ref, engine.normalized(p_chk, th))
    print("Vectorised utility matches metrics.compute_normalized_utility exactly.")

    rows, curves, hosp_rows = [], {}, []
    for m, d in preds.items():
        curves[m] = np.array([engine.curve(p, EXT_GRID) for p in d.values()])
        for s, p in d.items():
            c_repo, c_ext = engine.curve(p, REPO_GRID), engine.curve(p, EXT_GRID)
            th_r, th_e = float(REPO_GRID[np.argmax(c_repo)]), float(EXT_GRID[np.argmax(c_ext)])
            cf_r, ch_r = crossfit_utility(engine, p, REPO_GRID, n)
            cf_e, ch_e = crossfit_utility(engine, p, EXT_GRID, n)
            per = I08.per_patient(p, lengths)
            al_r, _ = I08.alarm_summary(y_list, per, th_r); al_e, _ = I08.alarm_summary(y_list, per, th_e)
            rows.append({"model": m, "seed": s,
                         "repo_threshold": th_r, "repo_utility_insample": c_repo.max(), "repo_utility_crossfit": cf_r,
                         "ext_threshold": th_e, "ext_utility_insample": c_ext.max(), "ext_utility_crossfit": cf_e,
                         "ext_thresholds_chosen_per_fold": ch_e,
                         "repo_alarm_hours_%": 100 * float(np.mean(p >= th_r)), "ext_alarm_hours_%": 100 * float(np.mean(p >= th_e)),
                         "repo_sensitivity_patient": al_r["sensitivity_patient_level"], "ext_sensitivity_patient": al_e["sensitivity_patient_level"],
                         "repo_non_septic_alarmed_%": al_r["non_septic_patients_with_any_alarm_%"],
                         "ext_non_septic_alarmed_%": al_e["non_septic_patients_with_any_alarm_%"],
                         "repo_alarmed_per_detected": al_r["patients_alarmed_per_detected_case"],
                         "ext_alarmed_per_detected": al_e["patients_alarmed_per_detected_case"]})
            for h in ("A", "B"):
                sel = hosp == h
                c_h = engine.curve(p, EXT_GRID, sel)
                hosp_rows.append({"model": m, "seed": s, "hospital": h, "best_threshold": float(EXT_GRID[np.argmax(c_h)]),
                                  "utility_at_own_best": float(c_h.max()),
                                  "utility_at_pooled_ext_threshold": engine.normalized(p, th_e, sel)})
        print(f"[{m}] done")

    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out_dir, "threshold_per_seed.csv"), index=False)
    num = [c for c in df.columns if c not in ("model", "seed", "ext_thresholds_chosen_per_fold")]
    summary = I07.summarise(df, ["model"], num)
    summary.to_csv(os.path.join(args.out_dir, "threshold_summary.csv"), index=False)
    hdf = pd.DataFrame(hosp_rows)
    hsum = I07.summarise(hdf, ["model", "hospital"], ["best_threshold", "utility_at_own_best", "utility_at_pooled_ext_threshold"])
    hsum.to_csv(os.path.join(args.out_dir, "threshold_by_hospital.csv"), index=False)
    pd.DataFrame({"threshold": EXT_GRID, **{f"{m}_mean": c.mean(0) for m, c in curves.items()},
                  **{f"{m}_std": c.std(0, ddof=1) for m, c in curves.items()}}).to_csv(
        os.path.join(args.out_dir, "utility_curves.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(REPO_GRID.min(), REPO_GRID.max(), color="grey", alpha=0.12, label="repo search grid [0.02, 0.50]")
    for m, c in curves.items():
        mu, sd = c.mean(0), c.std(0, ddof=1)
        ax.plot(EXT_GRID, mu, color=MODEL_COLORS[m], label=m); ax.fill_between(EXT_GRID, mu - sd, mu + sd, color=MODEL_COLORS[m], alpha=0.2)
        k = int(np.argmax(mu)); ax.plot(EXT_GRID[k], mu[k], "*", ms=12, color=MODEL_COLORS[m])
    ax.set_xscale("log"); ax.set_xlabel("alarm threshold on predicted risk"); ax.set_ylabel("normalised utility (val)")
    ax.set_ylim(bottom=max(-0.5, float(min(c.mean(0).min() for c in curves.values())))); ax.axhline(0, color="black", lw=0.6)
    ax.set_title("Utility vs. alarm threshold (mean ± std over seeds; star = optimum)"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "fig_utility_vs_threshold.png"), dpi=200); plt.close(fig)

    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"repo_grid": [0.02, 0.5, 49], "extended_grid": [float(EXT_GRID.min()), float(EXT_GRID.max()), len(EXT_GRID)],
                                "models": list(preds), "runtime_min": round((time.time() - t0) / 60, 1)}, f, indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    show = ["model", "repo_threshold", "repo_utility_insample", "repo_utility_crossfit", "ext_threshold", "ext_utility_insample", "ext_utility_crossfit"]
    print("\n=== Threshold selection (val, mean ± std over seeds) ===\n" + summary[show].to_string(index=False))
    burden = ["model", "repo_alarm_hours_%", "ext_alarm_hours_%", "repo_sensitivity_patient", "ext_sensitivity_patient",
              "repo_non_septic_alarmed_%", "ext_non_septic_alarmed_%", "repo_alarmed_per_detected", "ext_alarmed_per_detected"]
    print("\n=== Alarm burden at each optimum ===\n" + summary[burden].to_string(index=False))
    print("\n=== Per-hospital optimum (extended grid) ===\n" + hsum.to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
