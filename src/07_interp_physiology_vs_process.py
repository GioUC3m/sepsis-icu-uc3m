"""Interpretability I - Is the model detecting physiology or clinician behaviour?

Two complementary analyses that are confronted with each other (course requirement):
  (A) Post-hoc attribution: TreeSHAP (LightGBM `pred_contrib`) on the validation hours.
      * global importance per feature and per feature family (values / masks / delta_t / demographics);
      * temporal attribution: which families and variables drive the risk, and how many hours before the
        clinical onset (onset = first positive label + 6 h, the same definition as the utility score);
      * stability of the SHAP ranking across seeds.
  (B) Perturbation tests of the same hypothesis (Agniel et al., BMJ 2018):
      * retraining ablations - LightGBM and GRU-D with and without measurement-process information;
      * test-time permutation of feature blocks, and per variable of its VALUE vs its MEASUREMENT PROCESS
        (mask + delta_t). If SHAP is right, permuting the features SHAP ranks high must hurt the model.

Setting identical to the default (non cross-hospital) run of 03_train_grud.py so numbers are comparable with
the README table: dev_subset patients of splits/patient_splits.csv, train on `train`, evaluate on `val` (the
`test` split stays locked), seeds [42, 100, 2026], alarm threshold searched on `val` (as in
metrics.evaluate_predictions; optimistic, but the same for every variant).

Run:  python src/07_interp_physiology_vs_process.py   (add --skip-grud for a fast run; ~40 min with GRU-D on CPU)
Outputs: results/interpretability/
"""
import os, sys, json, time, pickle, argparse, importlib.util
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader
from tqdm import tqdm

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
from metrics import evaluate_predictions  # noqa: E402
from metrics_cross_hospital import to_tabular_features, split_flat_predictions  # noqa: E402


def _import_script(alias, filename):
    """Import a repo script whose filename starts with a digit (e.g. 03_train_grud.py) without running main."""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(SRC_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRUD_MOD = _import_script("train_grud", "03_train_grud.py")
CLINICAL_COLS, DEMO_COLS, SEEDS = GRUD_MOD.CLINICAL_COLS, GRUD_MOD.DEMO_COLS, GRUD_MOD.SEEDS
NC, ND = len(CLINICAL_COLS), len(DEMO_COLS)
IDX = {"values": np.arange(0, NC), "demographics": np.arange(NC, NC + ND),
       "masks": np.arange(NC + ND, 2 * NC + ND), "delta_t": np.arange(2 * NC + ND, 3 * NC + ND)}
FEATURE_NAMES = CLINICAL_COLS + DEMO_COLS + [f"mask_{c}" for c in CLINICAL_COLS] + [f"dt_{c}" for c in CLINICAL_COLS]
FAMILY_OF = {i: fam for fam, idx in IDX.items() for i in idx}
FAMILY_COLORS = {"values": "#1f77b4", "demographics": "#7f7f7f", "masks": "#d62728", "delta_t": "#ff9896"}
# Same LightGBM configuration as evaluate_lgbm_subset() in metrics_cross_hospital.py (the README dev_subset row).
LGBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                   colsample_bytree=0.8, n_estimators=250, n_jobs=-1, verbose=-1)
DT_OPTIMAL = -6  # clinical onset = first positive label - DT_OPTIMAL (as in metrics.py)


# ------------------------------------------------------------------------------------------------ data
def resolve(path):
    """Paths in the split manifests are relative to the repository root (same convention as 03/06)."""
    return path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)


def load_cohort(meta, split, cache_dir, max_patients=0):
    sub = meta[(meta["split"] == split) & (meta["dev_subset"] == 1)].reset_index(drop=True)
    if max_patients and len(sub) > max_patients:
        sub = sub.sample(max_patients, random_state=42).reset_index(drop=True)
    cache = os.path.join(cache_dir, f"{split}_dev_{len(sub)}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    pats = []
    for _, row in tqdm(sub.iterrows(), total=len(sub), desc=f"Loading {split}"):
        raw, mask, x_last, delta_t, demo, y = GRUD_MOD.prepare_patient_sequence(pd.read_csv(resolve(row["filepath"]), sep="|"))
        pats.append({"patient_id": row["patient_id"], "hospital": row["hospital"],
                     "septic_at_admission": int(row["septic_at_admission"]), "raw": raw, "mask": mask,
                     "x_last": x_last, "delta_t": delta_t, "demo": demo, "y": y})
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(pats, f)
    return pats


def to_tab(pats):
    """Tabular features shared with metrics_cross_hospital.py: ffill values, demo, mask, delta_t."""
    X, y_list = to_tabular_features(pats)
    return X, np.concatenate(y_list)


split_flat = split_flat_predictions


def hour_relative_to_onset(pats):
    """Per row: hours relative to clinical onset for septic patients (NaN for non-septic patients)."""
    rel = []
    for p in pats:
        t = np.arange(len(p["y"]), dtype=float)
        rel.append(t - (np.argmax(p["y"] == 1) - DT_OPTIMAL) if p["y"].max() == 1 else np.full(len(t), np.nan))
    return np.concatenate(rel)


# ------------------------------------------------------------------------------------ LightGBM variants
def lgbm_variants(X_tr, X_va):
    """Feature sets for the retraining ablation. Returns {name: (X_tr, X_va, description)}."""
    keep = lambda fams: np.concatenate([IDX[f] for f in fams])
    vd = keep(["values", "demographics"])
    # 'no missingness at all': forward-filled values whose remaining NaNs (before the first measurement) are
    # imputed with the TRAIN median, so neither NaN patterns nor masks/delta_t can reveal what was measured.
    med = np.nanmedian(X_tr[:, vd], axis=0)
    fill = lambda X: np.where(np.isnan(X[:, vd]), med, X[:, vd])
    return {"full (values+masks+delta_t)": (X_tr, X_va, "reference model of the README"),
            "values only (ffill, NaN kept)": (X_tr[:, vd], X_va[:, vd], "no masks/delta_t; NaN before 1st measurement still visible"),
            "values only (ffill + median)": (fill(X_tr), fill(X_va), "no measurement-process information at all"),
            "process only (masks+delta_t+demo)": (X_tr[:, keep(["demographics", "masks", "delta_t"])],
                                                  X_va[:, keep(["demographics", "masks", "delta_t"])],
                                                  "no clinical values at all: only WHEN things were measured")}


def summarise(df, by, cols):
    agg = df.groupby(by, sort=False)[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for c in cols:
        out[c] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(agg[(c, "mean")], agg[(c, "std")])]
    return out.reset_index()


def quick_scores(y, p):
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p)}


# ---------------------------------------------------------------------------------------- GRU-D variants
class GRUDAblation(GRUD_MOD.GRUD):
    """GRU-D of 03_train_grud.py with switches to remove measurement-process information.

    use_mask_input=False : the recurrent cell never receives the mask (mask is still used to impute x_hat).
    use_decay=False      : no input/hidden decay -> delta_t is ignored, x_hat = plain forward fill.
    With both False the model is a GRU on forward-filled values (+ demographics).
    """
    use_mask_input, use_decay = True, True

    def forward(self, x_raw, x_last, mask, delta_t, demo):
        B, T, _ = x_raw.shape
        h = torch.zeros(B, self.hidden_dim, device=x_raw.device)
        logits, w_gx = [], torch.relu(self.w_gamma_x)
        for t in range(T):
            m_t, dt_t, x_t, xl_t, d_t = mask[:, t, :], delta_t[:, t, :], x_raw[:, t, :], x_last[:, t, :], demo[:, t, :]
            if self.use_decay:
                gamma_x = torch.exp(-torch.relu(dt_t * w_gx + self.b_gamma_x))
                h_hat = torch.exp(-torch.relu(self.fc_gamma_h(dt_t))) * h
            else:
                gamma_x, h_hat = torch.ones_like(x_t), h
            x_hat = m_t * x_t + (1.0 - m_t) * (gamma_x * xl_t)
            m_in = m_t if self.use_mask_input else torch.zeros_like(m_t)
            h = self.gru_cell(torch.cat([x_hat, m_in, d_t], dim=-1), h_hat)
            logits.append(self.out(self.dropout(h)).squeeze(-1))
        return torch.stack(logits, dim=1)


class GRUDNoMaskInput(GRUDAblation):
    use_mask_input, use_decay = False, True


class GRUNoProcess(GRUDAblation):
    use_mask_input, use_decay = False, False


GRUD_VARIANTS = {"GRU-D full": GRUD_MOD.GRUD, "GRU-D without mask input": GRUDNoMaskInput,
                 "GRU (ffill, no mask, no decay)": GRUNoProcess}


def train_grud_variant(cls, seed, train_norm, val_loader, y_val_list, epochs=8):
    """Same optimisation and best-epoch selection (val AUPRC) as train_single_seed() in 03_train_grud.py."""
    GRUD_MOD.set_seed(seed)
    model = cls(NC, ND, 48)
    train_loader = DataLoader(GRUD_MOD.SepsisSeqDataset(train_norm), batch_size=64, shuffle=True, collate_fn=GRUD_MOD.collate_patients)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(reduction="none")
    best_auprc, best_probs = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for raw, x_last, mask, dt, demo, y, valid, _ in train_loader:
            opt.zero_grad()
            loss = (crit(model(raw, x_last, mask, dt, demo), y) * valid).sum() / valid.sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        probs = GRUD_MOD.predict_grud(model, val_loader)
        auprc = average_precision_score(np.concatenate(y_val_list), np.concatenate(probs))
        print(f"    epoch {epoch}/{epochs} val AUPRC {auprc:.4f}")
        if auprc > best_auprc:
            best_auprc, best_probs = auprc, probs
    return best_probs


# --------------------------------------------------------------------------------------------- figures
def fig_ablation(abl, out_path):
    metrics = [("utility_score", "Utility score"), ("auroc", "AUROC"), ("auprc", "AUPRC")]
    variants = list(dict.fromkeys(abl["variant"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.55 * len(variants) + 1.8), sharey=True)
    colors = ["#2ca02c" if "full" in v else "#d62728" if "process only" in v else "#1f77b4" for v in variants]
    for ax, (c, title) in zip(axes, metrics):
        g = abl.groupby("variant", sort=False)[c]
        ax.barh(variants, g.mean().reindex(variants), xerr=g.std().reindex(variants), color=colors, capsize=3,
                edgecolor="black", linewidth=0.5)
        ax.set_title(title); ax.grid(axis="x", alpha=0.3); ax.invert_yaxis()
    fig.suptitle("Retraining ablation: how much performance comes from WHEN variables are measured? (val, mean ± std over seeds)")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def fig_value_vs_process(pv, out_path):
    d = pv.groupby(["variable", "block"])["auprc_drop"].mean().unstack().fillna(0)
    d = d.loc[(d["value"] + d["process"]).sort_values(ascending=True).index].tail(20)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(y + 0.2, d["value"], 0.4, label="permute VALUE (ffill)", color=FAMILY_COLORS["values"])
    ax.barh(y - 0.2, d["process"], 0.4, label="permute MEASUREMENT PROCESS (mask + delta_t)", color=FAMILY_COLORS["masks"])
    ax.set_yticks(y); ax.set_yticklabels(d.index); ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("AUPRC drop on val when permuted (mean over seeds × repeats)")
    ax.set_title("Per-variable permutation importance:\nphysiology (value) vs clinician behaviour (measurement)")
    ax.legend(loc="lower right", fontsize=8); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def fig_shap_global(shap_glob, fam_share, out_path):
    top = shap_glob.head(20).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].barh(top["feature"], top["mean_abs_shap"], xerr=top["std_over_seeds"], capsize=2,
                 color=[FAMILY_COLORS[f] for f in top["family"]], edgecolor="black", linewidth=0.4)
    axes[0].set_xlabel("mean |SHAP| (log-odds), val hours"); axes[0].set_title("Top-20 features (TreeSHAP, LightGBM full)")
    axes[0].grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    axes[0].legend(handles, FAMILY_COLORS.keys(), loc="lower right", fontsize=8)
    axes[1].bar(fam_share["family"], fam_share["share_mean"], yerr=fam_share["share_std"], capsize=3,
                color=[FAMILY_COLORS[f] for f in fam_share["family"]], edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("share of total |SHAP|"); axes[1].set_title("Attribution by feature family")
    axes[1].tick_params(axis="x", rotation=30); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def fig_temporal(temporal_fam, risk_curve, heat, out_path):
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(risk_curve.index, risk_curve["septic"], "-o", ms=3, color="#d62728", label="septic patients")
    ax0.axhline(risk_curve.attrs["non_septic_mean"], color="#1f77b4", ls="--", label="non-septic patients (mean over stay)")
    ax0.axvline(0, color="black", lw=0.8); ax0.axvspan(-12, 3, color="green", alpha=0.08, label="utility reward window")
    ax0.set_xlabel("hours relative to clinical onset"); ax0.set_ylabel("mean predicted risk"); ax0.legend(fontsize=8)
    ax0.set_title("Predicted risk before and after onset"); ax0.grid(alpha=0.3)
    ax1 = fig.add_subplot(gs[0, 1])
    for fam in ["values", "masks", "delta_t", "demographics"]:
        ax1.plot(temporal_fam.index, temporal_fam[fam], "-o", ms=3, color=FAMILY_COLORS[fam], label=fam)
        ax1.axhline(temporal_fam.attrs["non_septic"][fam], color=FAMILY_COLORS[fam], ls=":", lw=1)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_xlabel("hours relative to clinical onset"); ax1.set_ylabel("mean |SHAP| summed over family")
    ax1.set_title("Which family drives the alarm, and when? (dotted = non-septic level)"); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
    ax2 = fig.add_subplot(gs[1, :])
    lim = np.nanmax(np.abs(heat.to_numpy())) or 1.0
    im = ax2.imshow(heat.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax2.set_yticks(range(len(heat))); ax2.set_yticklabels(heat.index)
    ax2.set_xticks(range(0, heat.shape[1], 3)); ax2.set_xticklabels(heat.columns[::3])
    ax2.set_xlabel("hours relative to clinical onset (septic patients, val)")
    ax2.set_title("Mean signed SHAP per variable (value + mask + delta_t); red = pushes risk up")
    fig.colorbar(im, ax=ax2, fraction=0.02)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=os.path.join(ROOT_DIR, "splits", "patient_splits.csv"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "interpretability"))
    ap.add_argument("--cache-dir", default=os.path.join(ROOT_DIR, "data", "cache", "interpretability"))
    ap.add_argument("--skip-grud", action="store_true", help="skip the GRU-D retraining ablation (slowest part)")
    ap.add_argument("--n-repeats", type=int, default=3, help="permutation repeats per seed")
    ap.add_argument("--max-patients", type=int, default=0, help="cap per split (smoke tests only)")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time()
    meta = pd.read_csv(args.splits)
    train_p = load_cohort(meta, "train", args.cache_dir, args.max_patients)
    val_p = load_cohort(meta, "val", args.cache_dir, args.max_patients)
    y_val_list = [p["y"].astype(int) for p in val_p]
    X_tr, y_tr = to_tab(train_p)
    X_va, y_va = to_tab(val_p)
    rel = hour_relative_to_onset(val_p)
    print(f"train: {len(train_p)} patients / {len(y_tr)} hours | val: {len(val_p)} patients / {len(y_va)} hours")

    # (B1) LightGBM retraining ablation + (A) SHAP and (B2) permutation on the full model ---------------
    abl_rows, blk_rows, pv_rows, shap_abs, shap_signed_full, probs_store = [], [], [], [], [], {}
    variants = lgbm_variants(X_tr, X_va)
    for seed in SEEDS:
        for name, (Xt, Xv, _) in variants.items():
            clf = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(Xt, y_tr)
            p = clf.predict_proba(Xv)[:, 1]
            res = evaluate_predictions(y_val_list, split_flat(p, val_p))
            abl_rows.append({"model": "LightGBM", "variant": name, "seed": seed, **res})
            print(f"[LightGBM | seed {seed}] {name}: utility={res['utility_score']:.4f} AUROC={res['auroc']:.4f} AUPRC={res['auprc']:.4f}")
            if not name.startswith("full"):
                continue
            probs_store[f"lgbm_full_seed{seed}"] = p
            base = quick_scores(y_va, p)
            # (A) TreeSHAP in log-odds; last column is the expected value
            contrib = clf.booster_.predict(Xv, pred_contrib=True)[:, :-1]
            shap_abs.append(np.abs(contrib).mean(axis=0))
            shap_signed_full.append(contrib)
            # (B2) test-time permutation (rows shuffled over all val hours; columns of a block move together)
            rng = np.random.default_rng(seed)
            blocks = {"values": IDX["values"], "masks + delta_t": np.concatenate([IDX["masks"], IDX["delta_t"]]),
                      "demographics": IDX["demographics"]}
            for bname, cols in blocks.items():
                for r in range(args.n_repeats):
                    Xp = Xv.copy(); Xp[:, cols] = Xv[rng.permutation(len(Xv))][:, cols]
                    pp = clf.predict_proba(Xp)[:, 1]
                    res_p = evaluate_predictions(y_val_list, split_flat(pp, val_p), threshold=res["threshold"])
                    blk_rows.append({"seed": seed, "repeat": r, "block_permuted": bname,
                                     "utility_drop": res["utility_score"] - res_p["utility_score"],
                                     "auroc_drop": base["auroc"] - res_p["auroc"], "auprc_drop": base["auprc"] - res_p["auprc"]})
            for j, var in enumerate(CLINICAL_COLS):
                for bname, cols in {"value": [j], "process": [NC + ND + j, 2 * NC + ND + j]}.items():
                    for r in range(args.n_repeats):
                        Xp = Xv.copy(); Xp[:, cols] = Xv[rng.permutation(len(Xv))][:, cols]
                        s = quick_scores(y_va, clf.predict_proba(Xp)[:, 1])
                        pv_rows.append({"seed": seed, "repeat": r, "variable": var, "block": bname,
                                        "auroc_drop": base["auroc"] - s["auroc"], "auprc_drop": base["auprc"] - s["auprc"]})

    # (B1') GRU-D retraining ablation ---------------------------------------------------------------
    if not args.skip_grud:
        cm, cs, dm, ds = GRUD_MOD.compute_train_stats(train_p)          # train statistics only
        train_norm = GRUD_MOD.normalize_patients(train_p, cm, cs, dm, ds, True)
        val_loader = DataLoader(GRUD_MOD.SepsisSeqDataset(GRUD_MOD.normalize_patients(val_p, cm, cs, dm, ds, False)),
                                batch_size=64, shuffle=False, collate_fn=GRUD_MOD.collate_patients)
        for name, cls in GRUD_VARIANTS.items():
            for seed in SEEDS:
                print(f"[{name} | seed {seed}]")
                probs = train_grud_variant(cls, seed, train_norm, val_loader, y_val_list, args.epochs)
                res = evaluate_predictions(y_val_list, probs)
                abl_rows.append({"model": "GRU-D", "variant": name, "seed": seed, **res})
                print(f"  -> utility={res['utility_score']:.4f} AUROC={res['auroc']:.4f} AUPRC={res['auprc']:.4f}")
                if cls is GRUD_MOD.GRUD:
                    probs_store[f"grud_full_seed{seed}"] = np.concatenate(probs)

    # ------------------------------------------------------------------------------- tables & figures
    cols = ["utility_score", "auroc", "auprc", "brier_score", "ece"]
    abl = pd.DataFrame(abl_rows); abl.to_csv(os.path.join(args.out_dir, "ablation_per_seed.csv"), index=False)
    abl_sum = summarise(abl, ["model", "variant"], cols); abl_sum.to_csv(os.path.join(args.out_dir, "ablation_summary.csv"), index=False)
    blk = pd.DataFrame(blk_rows); blk.to_csv(os.path.join(args.out_dir, "permutation_blocks_per_run.csv"), index=False)
    blk_sum = summarise(blk, ["block_permuted"], ["utility_drop", "auroc_drop", "auprc_drop"])
    blk_sum.to_csv(os.path.join(args.out_dir, "permutation_blocks_summary.csv"), index=False)
    pv = pd.DataFrame(pv_rows); pv.to_csv(os.path.join(args.out_dir, "permutation_per_variable.csv"), index=False)

    shap_abs = np.vstack(shap_abs)                                         # seeds x features
    shap_glob = pd.DataFrame({"feature": FEATURE_NAMES, "family": [FAMILY_OF[i] for i in range(len(FEATURE_NAMES))],
                              "mean_abs_shap": shap_abs.mean(0), "std_over_seeds": shap_abs.std(0, ddof=1)})
    shap_glob = shap_glob.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_glob.to_csv(os.path.join(args.out_dir, "shap_global.csv"), index=False)
    fam = np.vstack([[s[IDX[f]].sum() / s.sum() for f in IDX] for s in shap_abs])
    fam_share = pd.DataFrame({"family": list(IDX), "share_mean": fam.mean(0), "share_std": fam.std(0, ddof=1)})
    fam_share.to_csv(os.path.join(args.out_dir, "shap_family_share.csv"), index=False)

    # stability across seeds and agreement SHAP <-> permutation (per variable: value and process)
    rho_seeds = [spearmanr(shap_abs[i], shap_abs[j])[0] for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))]
    sh = shap_abs.mean(0)
    shap_value = pd.Series(sh[IDX["values"]], index=CLINICAL_COLS)
    shap_process = pd.Series(sh[IDX["masks"]] + sh[IDX["delta_t"]], index=CLINICAL_COLS)
    perm = pv.groupby(["variable", "block"])["auprc_drop"].mean().unstack()
    agreement = {"spearman_shap_ranking_between_seeds": {"pairs": rho_seeds, "mean": float(np.mean(rho_seeds))},
                 "spearman_shap_vs_permutation_values": float(spearmanr(shap_value, perm.loc[CLINICAL_COLS, "value"])[0]),
                 "spearman_shap_vs_permutation_process": float(spearmanr(shap_process, perm.loc[CLINICAL_COLS, "process"])[0]),
                 "top10_overlap_values": len(set(shap_value.nlargest(10).index) & set(perm["value"].nlargest(10).index)),
                 "top10_overlap_process": len(set(shap_process.nlargest(10).index) & set(perm["process"].nlargest(10).index))}
    with open(os.path.join(args.out_dir, "attribution_agreement.json"), "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)

    # temporal attribution (seed-averaged SHAP) for septic patients, hours -24..+6 around clinical onset
    contrib = np.mean(shap_signed_full, axis=0)
    p_mean = np.mean([probs_store[f"lgbm_full_seed{s}"] for s in SEEDS], axis=0)
    hours = np.arange(-24, 7)
    septic_rows, non_rows = ~np.isnan(rel), np.isnan(rel)
    temporal_fam = pd.DataFrame({f: [np.abs(contrib[(rel == h)][:, IDX[f]]).sum(1).mean() if np.any(rel == h) else np.nan
                                     for h in hours] for f in IDX}, index=hours)
    temporal_fam.attrs["non_septic"] = {f: float(np.abs(contrib[non_rows][:, IDX[f]]).sum(1).mean()) for f in IDX}
    temporal_fam.to_csv(os.path.join(args.out_dir, "shap_temporal_family.csv"))
    risk_curve = pd.DataFrame({"septic": [p_mean[rel == h].mean() if np.any(rel == h) else np.nan for h in hours],
                               "n_patients": [int(np.sum(rel == h)) for h in hours]}, index=hours)
    risk_curve.attrs["non_septic_mean"] = float(p_mean[non_rows].mean())
    per_var = np.stack([contrib[:, IDX["values"]] + contrib[:, IDX["masks"]] + contrib[:, IDX["delta_t"]]], 0)[0]
    top_vars = (shap_value + shap_process).nlargest(15).index.tolist()
    heat = pd.DataFrame({h: [per_var[rel == h][:, CLINICAL_COLS.index(v)].mean() if np.any(rel == h) else np.nan
                             for v in top_vars] for h in hours}, index=top_vars)
    heat.to_csv(os.path.join(args.out_dir, "shap_temporal_top_variables.csv"))
    np.savez_compressed(os.path.join(args.out_dir, "val_probs.npz"),
                        patient_id=np.array([p["patient_id"] for p in val_p]),
                        lengths=np.array([len(p["y"]) for p in val_p]), shap_mean=contrib.astype(np.float32),
                        feature_names=np.array(FEATURE_NAMES), **probs_store)

    fig_ablation(abl, os.path.join(args.out_dir, "fig_ablation.png"))
    fig_value_vs_process(pv, os.path.join(args.out_dir, "fig_value_vs_process_permutation.png"))
    fig_shap_global(shap_glob, fam_share, os.path.join(args.out_dir, "fig_shap_global.png"))
    fig_temporal(temporal_fam, risk_curve, heat, os.path.join(args.out_dir, "fig_shap_temporal.png"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"seeds": SEEDS, "lgbm_params": LGBM_PARAMS, "n_train": len(train_p), "n_val": len(val_p),
                                "runtime_min": round((time.time() - t0) / 60, 1)}, f, indent=2)

    pd.set_option("display.width", 250)
    print("\n=== Retraining ablation (val, mean ± std over seeds) ===\n" + abl_sum.to_string(index=False))
    print("\n=== Test-time block permutation on LightGBM full (drop vs. unpermuted) ===\n" + blk_sum.to_string(index=False))
    print("\n=== SHAP share by family ===\n" + fam_share.round(4).to_string(index=False))
    print("\n=== Top-15 features by mean |SHAP| ===\n" + shap_glob.head(15).round(4).to_string(index=False))
    print("\n=== Agreement / stability ===\n" + json.dumps(agreement, indent=2))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
