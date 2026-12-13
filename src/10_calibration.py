"""Calibration of LightGBM, GRU-D and SeFT on the validation split.

"A clinician acts on a probability, so it should mean what it says" (course guidelines). This script checks it:
  * reliability diagrams with QUANTILE bins (most hourly risks are < 0.1, so uniform bins would put almost every
    hour in the first bin) and patient-level bootstrap 95% CIs of the observed rate in each bin;
  * Brier score, ECE (10 uniform bins, as metrics.py) and ECE with 15 quantile bins;
  * calibration-in-the-large (mean predicted risk vs. observed rate) and calibration slope / intercept
    (logistic regression of the label on logit(p): slope < 1 = over-confident, > 1 = under-confident);
  * calibration per hospital (A: 8.8% vs. B: 5.7% septic patients);
  * recalibration (Platt scaling and isotonic regression) with 5-fold PATIENT-level cross-fitting inside val,
    so a recalibrator is never fitted and evaluated on the same patients.

Predictions: LightGBM and GRU-D are read from results/interpretability/val_probs.npz (07_interp_physiology_vs_process.py).
SeFT is retrained with the unchanged code of 04_train_seft.py (dev_subset, seeds [42, 100, 2026], 8 epochs,
best epoch by val AUPRC as in that script) unless its predictions are already cached in the output folder.
The `test` split stays locked.

Run:  python src/10_calibration.py   (~1 min, plus SeFT training the first time; --skip-seft to leave it out)
Outputs: results/calibration/
"""
import os, sys, json, time, argparse, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from metrics import expected_calibration_error  # noqa: E402


def _import_script(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SRC_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


I07 = _import_script("interp07", "07_interp_physiology_vs_process.py")
ROOT_DIR, SEEDS = I07.ROOT_DIR, I07.SEEDS
MODEL_COLORS = {"LightGBM": "#1f77b4", "GRU-D": "#d62728", "SeFT": "#2ca02c"}
EPS = 1e-6


# ------------------------------------------------------------------------------------------ predictions
def train_seft(meta, val_p, cache_path):
    """Retrain SeFT with 04_train_seft.py's own functions; returns {seed: flat val probabilities}."""
    if os.path.exists(cache_path):
        z = dict(np.load(cache_path, allow_pickle=False))
        if list(z["patient_id"]) == [p["patient_id"] for p in val_p]:
            print(f"Using cached SeFT predictions: {cache_path}")
            return {s: z[f"seft_seed{s}"] for s in SEEDS}
    S04 = _import_script("seft04", "04_train_seft.py")
    train_p = S04.load_patients(meta, "train")                       # dev_subset, as its default run
    val_s = S04.load_patients(meta, "val")
    assert [p["patient_id"] for p in val_s] == [p["patient_id"] for p in val_p], "val cohort mismatch"
    y_val = [p["y"].astype(int) for p in val_s]
    cm, cs, dm, ds = S04.compute_train_stats(train_p)
    train_norm = S04.normalize_patients(train_p, cm, cs, dm, ds, True)
    val_loader = DataLoader(S04.SepsisSeqDataset(S04.normalize_patients(val_s, cm, cs, dm, ds, False)),
                            batch_size=64, shuffle=False, collate_fn=S04.collate_patients)
    out = {}
    for seed in SEEDS:
        print(f"[SeFT | seed {seed}]")
        train_loader = DataLoader(S04.SepsisSeqDataset(train_norm), batch_size=64, shuffle=True, collate_fn=S04.collate_patients)
        _, probs, _ = S04.train_single_seed(seed, train_loader, val_loader, y_val)
        out[seed] = np.concatenate(probs)
    np.savez_compressed(cache_path, patient_id=np.array([p["patient_id"] for p in val_p]),
                        **{f"seft_seed{s}": v for s, v in out.items()})
    return out


# ---------------------------------------------------------------------------------------------- metrics
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_logistic_1d(x, y, iters=50):
    """Unpenalised logistic regression y ~ a + b*x by Newton-Raphson. Returns (a, b)."""
    X = np.column_stack([np.ones_like(x), x]); w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (y - p); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g); w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(w[0]), float(w[1])


def ece_quantile(y, p, n_bins=15):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(np.mean(idx == b) * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(len(edges) - 1) if np.any(idx == b)))


def calibration_metrics(y, p):
    a, b = fit_logistic_1d(logit(p), y)
    return {"brier": brier_score_loss(y, p), "ece_uniform10": expected_calibration_error(y, p),
            "ece_quantile15": ece_quantile(y, p), "mean_predicted": float(p.mean()), "observed_rate": float(y.mean()),
            "citl_ratio_pred_over_obs": float(p.mean() / y.mean()), "calibration_slope": b, "calibration_intercept": a}


def reliability_curve(y, p, rows, n_bins=15, n_boot=200, seed=0):
    """Quantile-bin reliability curve with patient-level bootstrap CI of the observed rate per bin."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    mean_p = np.array([p[idx == b].mean() for b in range(nb)])
    obs = np.array([y[idx == b].mean() for b in range(nb)])
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        r = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        yi, bi = y[r], idx[r]
        boots.append([yi[bi == b].mean() if np.any(bi == b) else np.nan for b in range(nb)])
    lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)
    return pd.DataFrame({"mean_predicted": mean_p, "observed": obs, "obs_ci_low": lo, "obs_ci_high": hi,
                         "n_hours": [int(np.sum(idx == b)) for b in range(nb)]})


def crossfit_recalibration(y, p, pat_of_row, n_folds=5, seed=0):
    """Out-of-fold Platt and isotonic recalibrated probabilities (folds by patient)."""
    rng = np.random.default_rng(seed)
    pats = np.unique(pat_of_row); fold_of_pat = dict(zip(pats, rng.permutation(len(pats)) % n_folds))
    fold = np.array([fold_of_pat[q] for q in pat_of_row])
    platt, iso = np.zeros_like(p), np.zeros_like(p)
    for k in range(n_folds):
        tr, te = fold != k, fold == k
        a, b = fit_logistic_1d(logit(p[tr]), y[tr])
        platt[te] = 1 / (1 + np.exp(-(a + b * logit(p[te]))))
        iso[te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[tr], y[tr]).predict(p[te])
    return platt, iso


# ---------------------------------------------------------------------------------------------- figures
def fig_reliability(curves, hist, out_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    lim = [5e-4, 1.0]
    ax.plot(lim, lim, color="grey", ls="--", lw=1, label="perfect calibration")
    for m, c in curves.items():
        ax.errorbar(c["mean_predicted"], c["observed"], yerr=[c["observed"] - c["obs_ci_low"], c["obs_ci_high"] - c["observed"]],
                    fmt="-o", ms=4, capsize=2, color=MODEL_COLORS.get(m), label=m)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("mean predicted risk (quantile bin)"); ax.set_ylabel("observed rate of SepsisLabel = 1")
    ax.set_title("Reliability diagram (log-log, 15 quantile bins, 95% CI)"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    ax = axes[1]
    bins = np.logspace(-4, 0, 40)
    for m, p in hist.items():
        ax.hist(np.clip(p, 1e-4, 1), bins=bins, histtype="step", lw=1.5, color=MODEL_COLORS.get(m), label=m)
    ax.set_xscale("log"); ax.set_xlabel("predicted risk"); ax.set_ylabel("validation hours"); ax.set_title("Distribution of predicted risk")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def fig_by_hospital(curves_h, out_path):
    models = list(curves_h)
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.8), squeeze=False)
    lim = [5e-4, 1.0]
    for ax, m in zip(axes[0], models):
        ax.plot(lim, lim, color="grey", ls="--", lw=1)
        for h, ls in [("A", "-"), ("B", "--")]:
            c = curves_h[m][h]
            ax.errorbar(c["mean_predicted"], c["observed"], yerr=[c["observed"] - c["obs_ci_low"], c["obs_ci_high"] - c["observed"]],
                        fmt="o" + ls, ms=3, capsize=2, color=MODEL_COLORS.get(m), alpha=1.0 if h == "A" else 0.55, label=f"Hospital {h}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.grid(alpha=0.3, which="both")
        ax.set_title(m); ax.set_xlabel("mean predicted risk"); ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("observed rate")
    fig.suptitle("Calibration per hospital (val, seed-averaged predictions, 10 quantile bins)")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "calibration"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, "data", "cache", "interpretability"))
    ap.add_argument("--ml-probs", default=os.path.join(ROOT_DIR, "results", "interpretability", "val_probs.npz"))
    ap.add_argument("--skip-seft", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--max-patients", type=int, default=0, help="cap per split (smoke tests only)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    meta = pd.read_csv(args.splits)
    val_p = I07.load_cohort(meta, "val", args.cache_dir, args.max_patients)
    pids = [p["patient_id"] for p in val_p]
    y = np.concatenate([p["y"].astype(int) for p in val_p])
    lengths = np.array([len(p["y"]) for p in val_p]); offs = np.concatenate([[0], np.cumsum(lengths)])
    rows = [np.arange(offs[i], offs[i + 1]) for i in range(len(val_p))]
    pat_of_row = np.repeat(np.arange(len(val_p)), lengths)
    hosp_of_row = np.repeat(np.array([p["hospital"] for p in val_p]), lengths)

    preds = {}                                                           # model -> {seed: flat probs}
    if not os.path.exists(args.ml_probs):
        sys.exit(f"{args.ml_probs} not found: run src/07_interp_physiology_vs_process.py first.")
    npz = dict(np.load(args.ml_probs, allow_pickle=False))
    assert list(npz["patient_id"]) == pids, "val_probs.npz does not match the val cohort"
    for m, prefix in [("LightGBM", "lgbm_full"), ("GRU-D", "grud_full")]:
        if all(f"{prefix}_seed{s}" in npz for s in SEEDS):
            preds[m] = {s: npz[f"{prefix}_seed{s}"] for s in SEEDS}
    if not args.skip_seft:
        preds["SeFT"] = train_seft(meta, val_p, os.path.join(args.out_dir, "seft_val_probs.npz"))

    # per-seed metrics (mean ± std) ------------------------------------------------------------------
    per_seed = pd.DataFrame([{"model": m, "seed": s, **calibration_metrics(y, p)} for m, d in preds.items() for s, p in d.items()])
    per_seed.to_csv(os.path.join(args.out_dir, "calibration_per_seed.csv"), index=False)
    cols = ["brier", "ece_uniform10", "ece_quantile15", "mean_predicted", "citl_ratio_pred_over_obs",
            "calibration_slope", "calibration_intercept"]
    summary = I07.summarise(per_seed, ["model"], cols)
    summary.to_csv(os.path.join(args.out_dir, "calibration_summary.csv"), index=False)

    # seed-averaged predictions: curves, per hospital, recalibration ----------------------------------
    avg = {m: np.mean([d[s] for s in SEEDS], axis=0) for m, d in preds.items()}
    curves = {m: reliability_curve(y, p, rows, 15, args.n_boot) for m, p in avg.items()}
    pd.concat({m: c for m, c in curves.items()}, names=["model", "bin"]).to_csv(os.path.join(args.out_dir, "reliability_curves.csv"))
    fig_reliability(curves, avg, os.path.join(args.out_dir, "fig_reliability.png"),
                    "Calibration on val (dev_subset, seed-averaged predictions, patient-level bootstrap)")

    hosp_rows, curves_h = [], {}
    for m, p in avg.items():
        curves_h[m] = {}
        for h in ("A", "B"):
            sel = hosp_of_row == h
            rows_h = [r for r, pp in zip(rows, val_p) if pp["hospital"] == h]
            local = np.concatenate(rows_h); remap = {old: new for new, old in enumerate(local)}
            rows_local = [np.array([remap[i] for i in r]) for r in rows_h]
            curves_h[m][h] = reliability_curve(y[local], p[local], rows_local, 10, args.n_boot)
            cm = calibration_metrics(y[sel], p[sel])
            hosp_rows.append({"model": m, "hospital": h, **{k: round(v, 4) for k, v in cm.items()}})
    by_h = pd.DataFrame(hosp_rows); by_h.to_csv(os.path.join(args.out_dir, "calibration_by_hospital.csv"), index=False)
    fig_by_hospital(curves_h, os.path.join(args.out_dir, "fig_reliability_by_hospital.png"))

    recal_rows = []
    for m, p in avg.items():
        platt, iso = crossfit_recalibration(y, p, pat_of_row)
        for name, q in [("uncalibrated", p), ("Platt (5-fold by patient)", platt), ("isotonic (5-fold by patient)", iso)]:
            cm = calibration_metrics(y, np.clip(q, EPS, 1 - EPS))
            recal_rows.append({"model": m, "recalibration": name, "auroc": round(roc_auc_score(y, q), 4),
                               **{k: round(v, 4) for k, v in cm.items()}})
    recal = pd.DataFrame(recal_rows); recal.to_csv(os.path.join(args.out_dir, "recalibration_crossfit.csv"), index=False)

    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"seeds": SEEDS, "models": list(preds), "n_val_patients": len(val_p),
                                "runtime_min": round((time.time() - t0) / 60, 1)}, f, indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n=== Calibration per model (val, mean ± std over seeds) ===\n" + summary.to_string(index=False))
    print(f"\nObserved hourly rate of SepsisLabel = 1 in val: {y.mean():.4f}")
    print("\n=== Calibration by hospital (seed-averaged) ===\n"
          + by_h[["model", "hospital", "observed_rate", "mean_predicted", "citl_ratio_pred_over_obs", "calibration_slope",
                  "ece_quantile15", "brier"]].to_string(index=False))
    print("\n=== Recalibration with patient-level cross-fitting (seed-averaged) ===\n"
          + recal[["model", "recalibration", "auroc", "brier", "ece_uniform10", "ece_quantile15", "citl_ratio_pred_over_obs",
                   "calibration_slope"]].to_string(index=False))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
