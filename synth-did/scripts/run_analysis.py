#!/usr/bin/env python3
"""
Synthetic Difference-in-Differences (SDID) — JSON Pipeline

Accepts a structured JSON config with metadata + panel data reference.
Runs SDID estimation per evaluation metric (block & staggered adoption),
outputs a three-section Markdown report with plots and weight tables.

Usage:
  python3 run_analysis.py --input <config.json> --output-dir <dir> \
      [--seed 42] [--vcov-method placebo|bootstrap|jackknife|none] \
      [--n-reps 200] [--compare]
"""

import sys, os, argparse, subprocess, warnings, json, re
from pathlib import Path

warnings.filterwarnings("ignore")


def ensure_package(pkg_name, pip_name=None):
    if pip_name is None:
        pip_name = pkg_name
    try:
        __import__(pkg_name)
    except ImportError:
        print(f"Installing missing package: {pip_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "--user", pip_name, "-q"])


for mod in ["pandas", "numpy", "scipy", "matplotlib"]:
    ensure_package(mod)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir))
from sdid import Synthdid

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def err_exit(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def safe_name_of(name):
    return re.sub(r"[^a-zA-Z0-9_一-鿿]", "_", name)


# ---------------------------------------------------------------------------
# Clarke et al. (2023) SDID event study (pre-trend diagnosis)
#
# delta_t = (Ybar_t^Tr - Ybar_t^Co) - (Ybar_baseline^Tr - Ybar_baseline^Co)
# where Ybar_t^Co uses omega weights and the baselines use lambda weights
# over pre-treatment periods. SEs come from the same resampling scheme as
# the main inference (placebo / bootstrap / jackknife); CIs follow the
# 2-sigma rule [delta_t +/- 1.96 * SE].
# ---------------------------------------------------------------------------

def compute_delta(traj_treated, traj_synth, lamb, T0):
    """delta_t series from treated/synthetic trajectories and lambda weights."""
    gap = np.asarray(traj_treated, dtype=float) - np.asarray(traj_synth,
                                                             dtype=float)
    base = float(np.sum(np.asarray(lamb, dtype=float) * gap[:T0]))
    return gap - base


def delta_from_fit(res):
    """Overall (att_wt-weighted) delta series from an sdid() result dict."""
    att_info = res["att_info"]
    deltas = []
    for i in range(len(att_info)):
        N0, T0 = int(att_info.N0.iloc[i]), int(att_info.T0.iloc[i])
        Y = np.asarray(res["Y_beta"][i], dtype=float)
        traj_t = Y[N0:, :].mean(axis=0)
        traj_c = res["weights"]["omega"][i] @ Y[:N0, :]
        deltas.append(compute_delta(traj_t, traj_c,
                                    res["weights"]["lambda"][i], T0))
    w = att_info.att_wt.to_numpy(dtype=float)
    return np.sum(np.vstack(deltas) * w[:, None], axis=0)


def resample_att_delta(data_ref, method, n_reps, seed):
    """Refit SDID under resampling, collecting ATT and delta series per rep.

    Mirrors sdid.py's placebo_se / bootstrap_se draw-for-draw so that the
    resulting ATT standard error is identical to model.vcov(method).
    """
    from sdid import sdid as sdid_core
    rng = np.random.default_rng(seed)
    atts, deltas = [], []

    if method == "placebo":
        tr_years = data_ref.query(
            "time == tyear and tyear != 0").time.to_numpy()
        N_tr = len(tr_years)
        df_co = data_ref.query("treated == 0")
        units_co = np.unique(df_co.unit)
        if len(units_co) < N_tr:
            raise ValueError(
                f"Placebo inference needs at least {N_tr} control units; "
                f"only {len(units_co)} available. Use bootstrap instead.")
        for _ in range(n_reps):
            pu = rng.choice(units_co, size=N_tr, replace=False)
            py = pd.DataFrame({"unit": pu, "tyear1": tr_years})
            aux = df_co.merge(py, on="unit", how="left")
            aux["tyear"] = aux["tyear1"].fillna(0)
            aux["treatment"] = np.where(
                (aux.tyear != 0) & (aux.time >= aux.tyear), 1, 0)
            aux = aux.drop(columns=["tyear1"])
            res = sdid_core(aux, "unit", "time", "treatment", "outcome")
            atts.append(res["att"])
            deltas.append(delta_from_fit(res))
    elif method == "bootstrap":
        unique_id = np.unique(data_ref.unit)
        N = len(unique_id)
        while len(atts) < n_reps:
            sid = rng.choice(unique_id, replace=True, size=N)
            parts = []
            for j, s in enumerate(sid):
                dc = data_ref[data_ref.unit == s].copy()
                dc["unit"] = f"{s}__{j}"
                parts.append(dc)
            sdf = pd.concat(parts, ignore_index=True)
            if len(np.unique(sdf.treatment)) != 2:
                continue
            res = sdid_core(sdf, "unit", "time", "treatment", "outcome")
            atts.append(res["att"])
            deltas.append(delta_from_fit(res))
    else:
        raise ValueError(f"resample_att_delta does not support {method}")
    return np.array(atts), np.vstack(deltas)


def jackknife_delta(data_ref, model, delta_point, T_full):
    """Fixed-weight leave-one-unit-out delta series (jackknife).

    Mirrors jackknife_se: weights are kept fixed, one unit is dropped at a
    time. Requires >= 2 treated units per adoption cohort.
    """
    att_info = model.att_info
    for i in range(len(att_info)):
        if int(att_info.N1.iloc[i]) < 2:
            raise ValueError(
                "Jackknife inference needs more than one treated unit per "
                f"adoption period; period {att_info.time.iloc[i]} has "
                f"{int(att_info.N1.iloc[i])}.")
    units = pd.unique(data_ref.unit)
    deltas = []
    for u in units:
        sub = data_ref[data_ref.unit != u]
        cohort_deltas = []
        for i in range(len(att_info)):
            tyear = att_info.time.iloc[i]
            T0 = int(att_info.T0.iloc[i])
            full = data_ref[data_ref.tyear.isin([0, tyear])]
            Y_full = full.pivot_table(index="unit", columns="time",
                                      values="outcome", sort=False)
            order = list(Y_full.index)
            N0 = int(att_info.N0.iloc[i])
            omega = np.asarray(model.weights["omega"][i], dtype=float)
            N0_sub = N0
            if u in order:
                pos = order.index(u)
                Y_sub = Y_full.drop(index=u).to_numpy(dtype=float)
                if pos < N0:
                    omega = np.delete(omega, pos)
                    N0_sub = N0 - 1
            else:
                Y_sub = Y_full.to_numpy(dtype=float)
            traj_t = Y_sub[N0_sub:, :].mean(axis=0)
            traj_c = omega @ Y_sub[:N0_sub, :]
            cohort_deltas.append(compute_delta(
                traj_t, traj_c, model.weights["lambda"][i], T0))
        w = att_info.att_wt.to_numpy(dtype=float)
        deltas.append(np.sum(np.vstack(cohort_deltas) * w[:, None], axis=0))
    return np.vstack(deltas)


# ---------------------------------------------------------------------------
# Per-metric SDID run
# ---------------------------------------------------------------------------

def run_sdid_for_metric(df, mcol, id_col, treat_col, time_idx_col,
                        time_labels, covar_cols, cov_method, display_name,
                        vcov_method, n_reps, seed, compare, output_dir,
                        es_enabled=True, bonferroni=False):
    """Fit SDID (+ optional SC/DID comparison) for one metric column."""
    cols = [id_col, time_idx_col, treat_col, mcol] + list(covar_cols)
    mdf = (df[cols]
           .rename(columns={id_col: "unit", time_idx_col: "time",
                            treat_col: "treatment", mcol: "outcome"}))
    model = Synthdid(mdf, "unit", "time", "treatment", "outcome",
                     covariates=covar_cols or None)
    model.fit(cov_method=cov_method)

    # --- Inference (+ event-study resampling in the same loop) ---
    se_note = ""
    method_used = vcov_method
    delta_mat = None      # resample delta series, shape (n_reps, T)
    jk_pending = False    # compute jackknife delta series after delta_point
    if vcov_method != "none":
        try:
            if vcov_method in ("placebo", "bootstrap") and es_enabled:
                att_arr, delta_mat = resample_att_delta(
                    model.data_ref, vcov_method, n_reps, seed)
                model.se = float(np.sqrt(
                    np.sum((att_arr - att_arr.mean()) ** 2) / len(att_arr)))
            elif vcov_method == "jackknife" and es_enabled:
                model.vcov(method="jackknife", n_reps=n_reps, seed=seed)
                jk_pending = True
            else:
                model.vcov(method=vcov_method, n_reps=n_reps, seed=seed)
        except ValueError as exc:
            if vcov_method in ("placebo", "jackknife"):
                print(f"  {vcov_method} inference unavailable ({exc}); "
                      "falling back to bootstrap.")
                if es_enabled:
                    att_arr, delta_mat = resample_att_delta(
                        model.data_ref, "bootstrap", n_reps, seed)
                    model.se = float(np.sqrt(
                        np.sum((att_arr - att_arr.mean()) ** 2)
                        / len(att_arr)))
                    jk_pending = False
                else:
                    model.vcov(method="bootstrap", n_reps=n_reps, seed=seed)
                method_used = "bootstrap"
                se_note = (f"{vcov_method} 不可用（{exc}），"
                           f"已回退为 bootstrap")
            else:
                raise
    model.summary()

    # --- Optional SC / DID comparison (point estimates only) ---
    cmp_rows = []
    if compare:
        sc = Synthdid(mdf, "unit", "time", "treatment", "outcome",
                      covariates=covar_cols or None).fit(
                          synth=True, cov_method=cov_method)
        dd = Synthdid(mdf, "unit", "time", "treatment", "outcome").fit(
            did=True)
        cmp_rows = [("SC", sc.att), ("DID", dd.att)]

    # --- Per-cohort trajectories & weights ---
    att_info = model.att_info
    n_cohorts = len(att_info)
    T_full = int(mdf["time"].max())
    x_all = np.arange(1, T_full + 1)

    cohort_stats = []
    for i in range(n_cohorts):
        info = att_info.iloc[i]
        N0, T0 = int(info.N0), int(info.T0)
        tyear_idx = int(info.time)
        omega = model.weights["omega"][i]
        lamb = model.weights["lambda"][i]
        units_order = model.Y_units[i]

        # Raw-scale outcome matrix for interpretable trajectories
        cohort_units = list(units_order)
        raw = (model.data_ref[model.data_ref.unit.isin(cohort_units)]
               .pivot_table(index="unit", columns="time", values="outcome",
                            sort=False))
        raw = raw.reindex(index=cohort_units, columns=x_all)
        Y_raw = raw.to_numpy(dtype=float)
        treated_traj = Y_raw[N0:, :].mean(axis=0)
        synth_traj = omega @ Y_raw[:N0, :]

        post_mask = x_all >= tyear_idx
        post_treated = float(np.nanmean(treated_traj[post_mask]))
        post_synth = float(np.nanmean(synth_traj[post_mask]))
        cohort_stats.append({
            "cohort": i, "tyear_idx": tyear_idx,
            "tyear_label": time_labels.get(tyear_idx, str(tyear_idx)),
            "N0": N0, "T0": T0, "N1": int(info.N1), "T1": int(info.T1),
            "att_time": float(info.att_time), "att_wt": float(info.att_wt),
            "treated_traj": treated_traj, "synth_traj": synth_traj,
            "post_treated": post_treated, "post_synth": post_synth,
            "omega": omega, "lambda": lamb, "units": list(units_order[:N0]),
        })

    # Weighted post-period means across cohorts
    wt = att_info.att_wt.to_numpy(dtype=float)
    post_treated_mean = float(np.sum(
        [c["post_treated"] for c in cohort_stats] * wt))
    post_synth_mean = float(np.sum(
        [c["post_synth"] for c in cohort_stats] * wt))
    att = model.att
    pp = (att / post_synth_mean * 100) if post_synth_mean != 0 else float("nan")

    # --- Trend plot (subplots per cohort) ---
    sname = safe_name_of(display_name)
    fig, axes = plt.subplots(
        n_cohorts, 1, figsize=(9, 4.2 * n_cohorts), squeeze=False)
    for i, c in enumerate(cohort_stats):
        ax = axes[i][0]
        ax.plot(x_all, c["treated_traj"], label="处理组", color="#e74c3c",
                linewidth=2)
        ax.plot(x_all, c["synth_traj"], label="合成对照 (SDID)",
                color="#3498db", linewidth=2)
        ax.axvline(x=c["tyear_idx"] - 0.5, linestyle="dashed", color="black",
                   linewidth=1)
        # lambda time-weight shading (pre periods)
        ymin = min(np.nanmin(c["treated_traj"]), np.nanmin(c["synth_traj"]))
        ymax = max(np.nanmax(c["treated_traj"]), np.nanmax(c["synth_traj"]))
        height = ymax - ymin if ymax > ymin else 1.0
        base = ymin - height / 5
        pre_x = x_all[:c["T0"]]
        ax.fill_between(pre_x, base, base + c["lambda"] * height / 3,
                        color="gray", alpha=0.6)
        ax.set_ylim(bottom=base)
        step = max(1, len(x_all) // 12)
        ticks = x_all[::step]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(time_labels.get(t, t)) for t in ticks],
                           rotation=45, ha="right", fontsize=8)
        title = f"SDID: 处理组 vs 合成对照 — {display_name}"
        if n_cohorts > 1:
            title += f"（队列 {c['tyear_label']} 起干预）"
        ax.set_title(title)
        ax.set_xlabel("时期")
        ax.set_ylabel(display_name)
        ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    trend_path = os.path.join(output_dir, f"sdid_trend_{sname}.png")
    fig.savefig(trend_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Weights plot: unit (omega) + time (lambda) per cohort ---
    fig, axes = plt.subplots(
        n_cohorts, 2, figsize=(12, 3.6 * n_cohorts), squeeze=False)
    for i, c in enumerate(cohort_stats):
        ax_u, ax_t = axes[i]
        wdf = (pd.DataFrame({"unit": c["units"], "weight": c["omega"]})
               .sort_values("weight", ascending=False))
        top = wdf.head(15)
        rest = wdf.iloc[15:]["weight"].sum()
        if rest > 1e-9:
            top = pd.concat([top, pd.DataFrame(
                {"unit": [f"其余 {len(wdf) - 15} 个"], "weight": [rest]})])
        ax_u.barh(range(len(top)), top["weight"], color="#3498db")
        ax_u.set_yticks(range(len(top)))
        ax_u.set_yticklabels([str(u) for u in top["unit"]], fontsize=8)
        ax_u.invert_yaxis()
        ttl = "对照单元权重 ω"
        if n_cohorts > 1:
            ttl += f"（队列 {c['tyear_label']}）"
        ax_u.set_title(ttl, fontsize=10)
        pre_labels = [str(time_labels.get(t, t)) for t in x_all[:c["T0"]]]
        step = max(1, len(pre_labels) // 12)
        ax_t.bar(range(c["T0"]), c["lambda"], color="#7f8c8d")
        ax_t.set_xticks(range(0, c["T0"], step))
        ax_t.set_xticklabels(pre_labels[::step], rotation=45, ha="right",
                             fontsize=8)
        ax_t.set_title("AA期时间权重 λ", fontsize=10)
    fig.tight_layout()
    weights_fig_path = os.path.join(output_dir, f"sdid_weights_{sname}.png")
    fig.savefig(weights_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Weights CSVs ---
    uw_rows, tw_rows = [], []
    for c in cohort_stats:
        for u, w in zip(c["units"], c["omega"]):
            uw_rows.append({"metric": display_name,
                            "cohort_start": c["tyear_label"],
                            "unit": u, "omega_weight": w})
        for t, lw in zip(x_all[:c["T0"]], c["lambda"]):
            tw_rows.append({"metric": display_name,
                            "cohort_start": c["tyear_label"],
                            "time": time_labels.get(t, t),
                            "lambda_weight": lw})
    uw_path = os.path.join(output_dir, f"sdid_unit_weights_{sname}.csv")
    tw_path = os.path.join(output_dir, f"sdid_time_weights_{sname}.csv")
    pd.DataFrame(uw_rows).to_csv(uw_path, index=False)
    pd.DataFrame(tw_rows).to_csv(tw_path, index=False)

    # --- Clarke et al. (2023) SDID event study (pre-trend diagnosis) ---
    es_result = {"enabled": es_enabled}
    if es_enabled:
        first_adopt = min(c["tyear_idx"] for c in cohort_stats)
        deltas_c = [compute_delta(c["treated_traj"], c["synth_traj"],
                                  c["lambda"], c["T0"])
                    for c in cohort_stats]
        delta_point = np.sum(
            np.vstack(deltas_c) * wt[:, None], axis=0)

        # SE per period from resampling / jackknife
        delta_se = None
        if delta_mat is not None:
            delta_se = np.sqrt(
                np.sum((delta_mat - delta_mat.mean(axis=0)) ** 2, axis=0)
                / delta_mat.shape[0])
        elif jk_pending:
            jk = jackknife_delta(model.data_ref, model, delta_point, T_full)
            n_units = jk.shape[0]
            delta_se = np.sqrt(
                (n_units - 1) / n_units
                * np.sum((jk - delta_point) ** 2, axis=0))

        from scipy.stats import norm as _norm
        if delta_se is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(delta_se > 0, delta_point / delta_se, np.nan)
                p_vals = 2 * (1 - _norm.cdf(np.abs(z)))
            ci_lo = delta_point - 1.96 * delta_se
            ci_hi = delta_point + 1.96 * delta_se
        else:
            p_vals = np.full(T_full, np.nan)
            ci_lo = ci_hi = None

        # Verdict on pre periods (before the first adoption)
        pre_mask = x_all < first_adopt
        pre_p = p_vals[pre_mask]
        n_pre = int(np.sum(~np.isnan(pre_p)))
        corrected_p = None
        if n_pre > 0:
            if bonferroni:
                thr = 0.05 / n_pre
                n_sig = int(np.sum(pre_p < thr))
                corrected_p = float(min(np.nanmin(pre_p) * n_pre, 1.0))
                verdict = "通过" if n_sig == 0 else "不通过"
            else:
                n_sig = int(np.sum(pre_p < 0.05))
                verdict = "通过" if n_sig == 0 else f"存疑，事前有{n_sig}期显著"
        else:
            n_sig = None
            verdict = "未做推断（inference.method=none）"

        # CSV
        es_path = os.path.join(output_dir, f"sdid_event_study_{sname}.csv")
        pd.DataFrame({
            "metric": display_name,
            "time": [time_labels.get(t, t) for t in x_all],
            "period": np.where(pre_mask, "pre", "post"),
            "delta": delta_point,
            "se": delta_se if delta_se is not None else np.nan,
            "ci_lower": ci_lo if ci_lo is not None else np.nan,
            "ci_upper": ci_hi if ci_hi is not None else np.nan,
            "p_value": p_vals,
        }).to_csv(es_path, index=False)

        # Plot: delta_t with gray CI band (Clarke et al. 2023 style)
        fig, ax = plt.subplots(figsize=(9, 5))
        if ci_lo is not None:
            ax.fill_between(x_all, ci_lo, ci_hi, color="gray", alpha=0.35,
                            label="95% CI (2-sigma)")
        if n_cohorts > 1:
            for c, d_c in zip(cohort_stats, deltas_c):
                ax.plot(x_all, d_c, color="#95a5a6", linewidth=1, alpha=0.7,
                        label=f"队列 {c['tyear_label']}")
        ax.plot(x_all, delta_point, "o-", color="#8e44ad", linewidth=2,
                markersize=5, label="δ_t（SDID 事件研究）")
        ax.axhline(y=0, color="black", linewidth=1, alpha=0.4)
        ax.axvline(x=first_adopt - 0.5, linestyle="dashed", color="black",
                   linewidth=1)
        step = max(1, len(x_all) // 12)
        ticks = x_all[::step]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(time_labels.get(t, t)) for t in ticks],
                           rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("时期")
        ax.set_ylabel(f"δ（{display_name} 组间差距 − 事前基线差距）")
        ax.set_title(f"SDID 事件研究 — {display_name}")
        vtxt = f"平行趋势：{verdict}"
        if corrected_p is not None:
            vtxt = f"Bonferroni 修正后P值: {corrected_p:.4f}\n" + vtxt
        ax.text(0.02, 0.98, vtxt, transform=ax.transAxes, fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9))
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        es_fig = f"sdid_event_{sname}.png"
        fig.savefig(os.path.join(output_dir, es_fig), dpi=150,
                    bbox_inches="tight")
        plt.close(fig)

        es_result.update({
            "fig": es_fig, "csv": f"sdid_event_study_{sname}.csv",
            "n_pre": n_pre, "n_sig": n_sig, "verdict": verdict,
            "corrected_p": corrected_p,
        })

    # --- Summary values ---
    se = model.se
    if se is not None and se > 0:
        t_stat = att / se
        from scipy.stats import norm
        p_val = 2 * (1 - norm.cdf(abs(t_stat)))
    else:
        t_stat, p_val = float("nan"), float("nan")

    return {
        "outcome": display_name, "att": att, "se": se, "t": t_stat,
        "p_value": p_val, "pp": pp,
        "post_treated_mean": post_treated_mean,
        "post_synth_mean": post_synth_mean,
        "n_cohorts": n_cohorts, "cohort_stats": cohort_stats,
        "vcov_method_used": method_used, "se_note": se_note,
        "compare": cmp_rows,
        "trend_file": f"sdid_trend_{sname}.png",
        "weights_fig_file": f"sdid_weights_{sname}.png",
        "unit_weights_file": f"sdid_unit_weights_{sname}.csv",
        "time_weights_file": f"sdid_time_weights_{sname}.csv",
        "event_study": es_result,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Synthetic Difference-in-Differences — JSON Pipeline")
    parser.add_argument("--input", required=True, help="JSON config file")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vcov-method", default=None,
                        choices=["placebo", "bootstrap", "jackknife", "none"],
                        help="Override inference method in JSON config")
    parser.add_argument("--n-reps", type=int, default=None,
                        help="Override resampling replications in JSON config")
    parser.add_argument("--compare", action="store_true",
                        help="Also report SC and DID point estimates")
    parser.add_argument("--no-event-study", action="store_true",
                        help="Skip the SDID event-study pre-trend diagnosis")
    parser.add_argument("--bonferroni", action="store_true",
                        help="Apply Bonferroni multiple-testing correction "
                             "to pre-period event-study tests (default off)")
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        j = json.load(f)

    bg = j.get("background", {})
    design = j.get("evaluation_design", {})
    mapping = j.get("column_mapping", {})
    metric_info = j.get("metric_info", [])
    inference = j.get("inference", {})
    raw_data = j.get("data", [])

    vcov_method = args.vcov_method or inference.get("method", "placebo")
    n_reps = args.n_reps or int(inference.get("n_reps", 200))
    compare = args.compare
    covariates = j.get("covariates", {}) or {}
    covar_cols = list(covariates.get("numeric", []) or [])
    covar_cat = list(covariates.get("categorical", []) or [])
    cov_method = j.get("cov_method", "optimized")
    es_enabled = not args.no_event_study
    bonferroni = args.bonferroni
    seed = args.seed

    # --- Load data: CSV path / SQL / inline records ---
    if isinstance(raw_data, str):
        if " " in raw_data.strip() and any(
                kw in raw_data.upper() for kw in ["SELECT", "FROM"]):
            print("Detected SQL query in data field. Executing via bigdata...")
            sql_exec = os.path.join(script_dir, "sql_executor.py")
            csv_path = os.path.join(output_dir, "sql_result.csv")
            subprocess.check_call([sys.executable, sql_exec, raw_data,
                                   output_dir])
            raw_data = pd.read_csv(csv_path, na_values=["", "-", "NA"])
        else:
            csv_path = raw_data
            if not os.path.isabs(csv_path):
                csv_path = os.path.join(
                    os.path.dirname(os.path.abspath(args.input)), csv_path)
            print(f"Reading data from CSV: {csv_path}")
            raw_data = pd.read_csv(csv_path, na_values=["", "-", "NA"])
    df = pd.DataFrame(raw_data)
    print(f"Loaded: {len(df)} rows, {len(df.columns)} columns")

    # --- Parse metadata ---
    aa_start, aa_end = design.get("aa_period", ["", ""])
    ab_start, ab_end = design.get("ab_period", ["", ""])
    id_col = mapping.get("id_column", "unit")
    treated_col = mapping.get("treatment_indicator_column", "treated")
    date_col = mapping.get("date_column", "time")
    if not metric_info:
        err_exit("metric_info is empty. Provide at least one metric.")
    for m in metric_info:
        if m.get("type") == "复合指标":
            err_exit(
                f"Metric '{m.get('name')}' is a compound metric (复合指标). "
                "SDID 目前不支持复合指标评估（比率型指标的特殊处理待后续迭代）。"
                "请改用原子指标；如需评估复合指标，可使用 diff-in-diff 技能"
                "（Ratio-DID）。")
    eval_metrics = [m["name"] for m in metric_info]
    metric_cols = [m["field"] for m in metric_info]
    metric_map = {name: metric_cols[i] for i, name in enumerate(eval_metrics)}

    # --- Filter to AA+AB window ---
    def _coerce(val):
        try:
            return type(df[date_col].iloc[0])(val)
        except (ValueError, TypeError):
            try:
                return pd.to_datetime(val)
            except Exception:
                return val

    if not aa_start or not ab_start:
        err_exit("aa_period / ab_period missing in evaluation_design.")
    aa_start_c, aa_end_c = _coerce(aa_start), _coerce(aa_end)
    ab_start_c = _coerce(ab_start)
    ab_end_c = _coerce(ab_end) if ab_end else df[date_col].max()
    try:
        in_aa = (df[date_col] >= aa_start_c) & (df[date_col] <= aa_end_c)
        in_ab = (df[date_col] >= ab_start_c) & (df[date_col] <= ab_end_c)
        df = df[in_aa | in_ab].copy()
    except TypeError:
        err_exit(f"Cannot compare date column (dtype={df[date_col].dtype}) "
                 "with aa/ab_period. Agent review needed: date format "
                 "mismatch.")
    print(f"Filtered to AA–AB: {len(df)} rows")
    if not len(df):
        err_exit("No data left after filtering to AA/AB window.")

    csv_min, csv_max = df[date_col].min(), df[date_col].max()
    if aa_start_c < csv_min or aa_end_c > csv_max:
        err_exit(f"AA period [{aa_start}, {aa_end}] is not a subset of data "
                 f"range [{csv_min}, {csv_max}]. Agent review needed.")
    if ab_start_c < csv_min or ab_end_c > csv_max:
        err_exit(f"AB period [{ab_start}, {ab_end}] is not a subset of data "
                 f"range [{csv_min}, {csv_max}]. Agent review needed.")
    if not df[in_aa].shape[0] or not df[in_ab].shape[0]:
        err_exit("AA or AB period has no data after filtering.")

    # --- Normalize treatment indicator to 0/1 int ---
    true_vals = {True, 1, "True", "TRUE", "true", "1", "Yes", "YES", "yes"}
    df[treated_col] = df[treated_col].apply(
        lambda v: 1 if v in true_vals else 0).astype(int)
    if df[treated_col].sum() == 0:
        err_exit(f"No treated cells found in column '{treated_col}'. "
                 "Agent review needed.")

    # --- Aggregate duplicate unit-time rows (mean for metrics, max for
    #     treatment, first for categoricals) so the panel is unique per
    #     unit-time cell ---
    numeric_keep = [c for c in df.columns
                    if c not in (id_col, date_col, treated_col)
                    and c not in covar_cat
                    and pd.api.types.is_numeric_dtype(df[c])]
    dup_n = int(df.duplicated(subset=[id_col, date_col]).sum())
    if dup_n:
        print(f"INFO: {dup_n} duplicate unit-time rows aggregated by mean.")
        df = (df[[id_col, date_col, treated_col] + numeric_keep + covar_cat]
              .groupby([id_col, date_col], as_index=False)
              .agg({**{c: "mean" for c in numeric_keep},
                    **{c: "first" for c in covar_cat},
                    treated_col: "max"}))

    # --- Absorbing-state check: treatment must be non-decreasing per unit ---
    df = df.sort_values([id_col, date_col]).reset_index(drop=True)
    viol = df.groupby(id_col)[treated_col].apply(
        lambda s: (s.diff().dropna() < 0).any())
    if viol.any():
        err_exit(f"Treatment indicator is not absorbing (1->0) for unit(s): "
                 f"{viol[viol].index.tolist()}. Fix the CSV so treatment "
                 "switches 0->1 at adoption and stays 1.")

    # --- Treated units & adoption times ---
    treated_units = (df.loc[df[treated_col] == 1, id_col]
                     .unique().tolist())
    tyear_map = (df[df[treated_col] == 1]
                 .groupby(id_col)[date_col].min().to_dict())
    early = [u for u, t0 in tyear_map.items() if t0 < ab_start_c]
    if early:
        err_exit(f"Treated unit(s) {early} adopt before ab_period start "
                 f"({ab_start}). Adjust the treatment indicator or periods.")
    n_staggered = len(set(tyear_map.values())) > 1
    if n_staggered:
        print(f"INFO: staggered adoption detected — "
              f"{len(set(tyear_map.values()))} adoption cohorts.")

    # --- Complete the unit x time grid (missing rows become NaN) ---
    all_times = sorted(df[date_col].unique())
    all_units = sorted(df[id_col].unique())
    grid = pd.MultiIndex.from_product([all_units, all_times],
                                      names=[id_col, date_col])
    df = df.set_index([id_col, date_col]).reindex(grid).reset_index()
    df[treated_col] = df.apply(
        lambda r: int(r[id_col] in tyear_map
                      and r[date_col] >= tyear_map[r[id_col]]), axis=1)

    # --- Missing values: interpolate within unit, then drop/abort ---
    fill_cols = [metric_map[n] for n in eval_metrics] + covar_cols
    for c in fill_cols:
        if c not in df.columns:
            err_exit(f"Column '{c}' not found in data. Check metric_info / "
                     "covariates.")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in covar_cat:
        if c not in df.columns:
            err_exit(f"Categorical covariate column '{c}' not found in "
                     "data. Check covariates.categorical.")
    na_before = {c: int(df[c].isna().sum())
                 for c in fill_cols + covar_cat}
    for c in fill_cols:
        df[c] = df.groupby(id_col)[c].transform(
            lambda x: x.interpolate(method="linear").ffill().bfill())
    for c in covar_cat:
        df[c] = df.groupby(id_col)[c].transform(
            lambda x: x.ffill().bfill())
    na_after = {c: int(df[c].isna().sum()) for c in fill_cols + covar_cat}

    bad_units = set()
    for c in fill_cols + covar_cat:
        na_units = df.groupby(id_col)[c].apply(lambda x: x.isna().any())
        bad_units.update(na_units[na_units].index.tolist())
    bad_treated = [u for u in bad_units if u in set(treated_units)]
    if bad_treated:
        err_exit(f"Treated unit(s) {bad_treated} have unresolvable missing "
                 "values (entire unit-series empty). Agent review needed.")
    bad_controls = sorted(bad_units - set(treated_units))
    if bad_controls:
        print(f"Dropping {len(bad_controls)} control unit(s) with "
              f"unresolvable NAs: {bad_controls}")
        df = df[~df[id_col].isin(bad_controls)]

    # --- One-hot encode categorical covariates (drop first level) ---
    dummy_cols = []
    cat_level_info = []
    treated_set = set(treated_units)
    control_units_now = sorted(set(df[id_col].unique()) - treated_set)
    for c in covar_cat:
        levels = sorted(df[c].astype(str).unique())
        # A level seen only in treated units is collinear with the
        # treatment indicator and would absorb the treatment effect.
        for lv in levels:
            if df.loc[df[c].astype(str) == lv, id_col].isin(
                    control_units_now).sum() == 0:
                print(f"WARNING: level '{lv}' of categorical covariate "
                      f"'{c}' appears only in treated units; it is "
                      "collinear with treatment and may absorb the "
                      "treatment effect. Consider removing this covariate.")
        dummies = pd.get_dummies(df[c].astype(str), prefix=c,
                                 drop_first=True, dtype=float)
        df = pd.concat([df, dummies], axis=1)
        dummy_cols.extend(dummies.columns.tolist())
        cat_level_info.append((c, levels, dummies.columns.tolist()))
        # Time-invariant categorical covariates are absorbed by the unit
        # fixed effects in the projected TWFE step (no additional effect).
        if cov_method == "projected":
            nun = df.groupby(id_col)[c].nunique()
            if (nun <= 1).all():
                print(f"INFO: categorical covariate '{c}' is time-invariant; "
                      "under cov_method='projected' its dummies are absorbed "
                      "by unit fixed effects.")
    covar_cols_all = covar_cols + dummy_cols

    # --- Integer time coding (1..T) for the estimator ---
    time_labels = {i + 1: t for i, t in enumerate(all_times)}
    time_code = {t: i + 1 for i, t in enumerate(all_times)}
    df["__time_idx"] = df[date_col].map(time_code).astype(int)
    df["__treat"] = df[treated_col].astype(int)

    aa_n = int(df[(df[date_col] >= aa_start_c)
                  & (df[date_col] <= aa_end_c)][date_col].nunique())
    ab_n = int(df[(df[date_col] >= ab_start_c)
                  & (df[date_col] <= ab_end_c)][date_col].nunique())
    n_treated = len(treated_units)
    n_control = len(set(df[id_col].unique()) - set(treated_units))

    # --- Run SDID per metric ---
    all_results = []
    for name in eval_metrics:
        mcol = metric_map[name]
        print(f"\n{'=' * 50}\nAnalyzing: {name} (column: {mcol})\n{'=' * 50}")
        res = run_sdid_for_metric(
            df, mcol, id_col, "__treat", "__time_idx", time_labels,
            covar_cols_all, cov_method, name, vcov_method, n_reps, seed,
            compare, output_dir, es_enabled=es_enabled,
            bonferroni=bonferroni)
        all_results.append(res)
        se_str = f"{res['se']:.4f}" if res["se"] is not None else "N/A"
        print(f"  ATT: {res['att']:.4f}  SE: {se_str}  "
              f"PP: {res['pp']:+.2f}%  p-value: {res['p_value']:.4f}")

    # --- Estimates CSV ---
    est_rows = []
    for res in all_results:
        est_rows.append({
            "metric": res["outcome"], "estimator": "SDID",
            "ATT": res["att"], "std_err": res["se"], "t": res["t"],
            "p_value": res["p_value"],
            "post_treated_mean": res["post_treated_mean"],
            "post_synth_mean": res["post_synth_mean"],
            "relative_pct": res["pp"],
            "n_treated": n_treated, "n_control": n_control,
            "n_pre_periods": aa_n, "n_post_periods": ab_n,
            "n_cohorts": res["n_cohorts"],
            "inference": res["vcov_method_used"],
        })
        for est_name, est_att in res["compare"]:
            est_rows.append({
                "metric": res["outcome"], "estimator": est_name,
                "ATT": est_att, "std_err": None, "t": None, "p_value": None,
                "post_treated_mean": None, "post_synth_mean": None,
                "relative_pct": None,
                "n_treated": n_treated, "n_control": n_control,
                "n_pre_periods": aa_n, "n_post_periods": ab_n,
                "n_cohorts": res["n_cohorts"], "inference": None,
            })
    est_path = os.path.join(output_dir, "sdid_estimates.csv")
    pd.DataFrame(est_rows).to_csv(est_path, index=False)
    print(f"Saved: {est_path}")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print("\n--- Generating Report ---")
    sec1 = f"""## 1. 背景

| 业务背景 | 业务目标 | 策略变动 |
|----------|----------|----------|
| {bg.get("business_background", "")} | {bg.get("business_objective", "")} | {bg.get("policy_change", "")} |
"""
    aa_str = f"{aa_start} 至 {aa_end}，共{aa_n}期"
    ab_str = f"{ab_start} 至 {ab_end}，共{ab_n}期"
    total_period = f"{aa_start} 至 {ab_end}"
    treated_display = (bg.get("treated_unit_info")
                       or ", ".join(str(u) for u in treated_units))
    control_display = bg.get("control_units_info") or "—"
    design_note = "交错采用 (staggered adoption)" if n_staggered else "区块设计 (block design)"
    cov_parts = []
    if covar_cols:
        cov_parts.append("、".join(covar_cols) + "（数值）")
    for c, levels, dcols in cat_level_info:
        cov_parts.append(f"{c}（类别，{len(levels)} 水平 → "
                         f"{len(dcols)} 哑变量，基准={levels[0]}）")
    cov_str = "、".join(cov_parts) if cov_parts else "无"
    has_cov = bool(covar_cols or dummy_cols)
    sec2 = f"""## 2. 评估方案与数据审查

| 评估对象 | 对照对象 | 评估指标 | 评估方法 | 评估周期 |
|----------|----------|----------|----------|----------|
| {treated_display} | {control_display} | {"、".join(eval_metrics)} | SDID（合成双重差分） | {total_period} |

- AA期：{aa_str}
- AB期：{ab_str}
- 采用设计：{design_note}；处理单元 {n_treated} 个，对照单元 {n_control} 个
- 协变量：{cov_str}{f"（{cov_method} 调整）" if has_cov else ""}
- 标准误推断：{vcov_method}（n_reps={n_reps}，seed={seed}）
"""

    sec3_rows = []
    notes = []
    for res in all_results:
        pv = res["p_value"]
        if np.isnan(pv):
            p_str = "N/A"
        elif pv < 0.05:
            p_str = f"{pv:.4f}<br>显著"
        else:
            p_str = f"{pv:.4f}<br>不显著"
        se_str = f"{res['se']:.4f}" if res["se"] is not None else "N/A"
        if res["se"] is not None:
            ci_str = (f"[{res['att'] - 1.96 * res['se']:+.4f}, "
                      f"{res['att'] + 1.96 * res['se']:+.4f}]")
        else:
            ci_str = "N/A"
        att_str = f"{res['att']:+.4f}"
        pp_str = f"{res['pp']:+.2f}%" if not np.isnan(res["pp"]) else "N/A"
        trend_img = f"![]({res['trend_file']})"
        weights_img = f"![]({res['weights_fig_file']})"
        # Pre-trend diagnosis (Clarke et al. 2023 SDID event study) cells
        es = res["event_study"]
        if es.get("enabled"):
            es_fig = f"![]({es['fig']})"
            n_pre_str = str(es.get("n_pre", 0))
            n_sig_str = ("—" if es.get("n_sig") is None
                         else str(es["n_sig"]))
            verdict_str = es.get("verdict", "")
            if bonferroni:
                cp = es.get("corrected_p")
                cp_str = f"{cp:.4f}" if cp is not None else "—"
        else:
            es_fig, n_pre_str, n_sig_str, verdict_str = "—", "—", "—", "—"
            cp_str = "—"
        row = (f"| {res['outcome']} | {att_str} | {se_str} | {ci_str} "
               f"| {p_str} | {pp_str} | {trend_img} | {weights_img} "
               f"| {es_fig} | {n_pre_str} | {n_sig_str} ")
        if bonferroni:
            row += f"| {cp_str} "
        row += f"| {verdict_str} |"
        sec3_rows.append(row)
        if res["se_note"]:
            notes.append(f"**{res['outcome']}**：{res['se_note']}")

    if bonferroni:
        es_cols = ("事件研究图 | 事前检验期数 | 显著期数（Bonferroni） "
                   "| 修正后P值 | 平行趋势判定")
        es_sep = ("------------|--------------|-----------------------"
                  "|----------|--------------")
    else:
        es_cols = "事件研究图 | 事前检验期数 | 显著期数(α=0.05) | 平行趋势判定"
        es_sep = "------------|--------------|------------------|--------------"
    sec3_lines = [
        "## 3. 评估分析",
        "",
        f"| 评估指标 | SDID ATT | 标准误 | 95%置信区间 | P-value | 相对ATT "
        f"| 趋势图 | 权重图 | {es_cols} |",
        f"|----------|----------|--------|-------------|---------|---------"
        f"|--------|--------|{es_sep}|",
        "\n".join(sec3_rows),
    ]

    es_any = any(r["event_study"].get("enabled") for r in all_results)
    if es_any:
        sec3_lines += [
            "",
            "> **事件研究图的判读建议**（Clarke et al. 2023）：δ_t =（当期组间差距）"
            "−（λ 加权的事前基线组间差距），置信区间按 2-sigma 法则构造；除置信区间外，"
            "重点观察事前点估计的整体趋势，以及 λ 时间权重大于零的时期是否存在异常点。"
            "判定规则与 diff-in-diff 一致：逐期检验事前 δ_t（α=0.05），"
            "显著期数为 0 → 通过，否则存疑。",
            "> **事前检验中，Bonferroni 多重检验修正默认关闭**；"
            "开启方式：命令行 `--bonferroni`。",
        ]

    # Cohort decomposition (staggered designs)
    if any(r["n_cohorts"] > 1 for r in all_results):
        sec3_lines += ["", "### 分队列 ATT 分解（staggered adoption）", ""]
        for res in all_results:
            if res["n_cohorts"] <= 1:
                continue
            sec3_lines.append(f"**{res['outcome']}**")
            sec3_lines.append("")
            sec3_lines.append("| 干预起始期 | 队列ATT | 权重 | N0 | T0 | N1 | T1 |")
            sec3_lines.append("|------------|---------|------|----|----|----|----|")
            for c in res["cohort_stats"]:
                sec3_lines.append(
                    f"| {c['tyear_label']} | {c['att_time']:+.4f} "
                    f"| {c['att_wt']:.4f} | {c['N0']} | {c['T0']} "
                    f"| {c['N1']} | {c['T1']} |")
            sec3_lines.append("")

    # SC / DID comparison
    if compare:
        sec3_lines += ["", "### 估计量对比（点估计，仅供参考）", "",
                       "| 评估指标 | SDID ATT | SC ATT | DID ATT |",
                       "|----------|----------|--------|---------|"]
        for res in all_results:
            cmp_dict = dict(res["compare"])
            sec3_lines.append(
                f"| {res['outcome']} | {res['att']:+.4f} "
                f"| {cmp_dict.get('SC', float('nan')):+.4f} "
                f"| {cmp_dict.get('DID', float('nan')):+.4f} |")

    # Data-quality notes
    miss_parts = [f"{c}：{na_before[c]} → {na_after[c]}"
                  for c in fill_cols + covar_cat if na_before[c] > 0]
    if miss_parts:
        notes.append("**缺失值处理（数值列单元内线性插值，类别列单元内前后填充）：** "
                     + "；".join(miss_parts))
    if bad_controls:
        notes.append(f"**丢弃对照单元：** {len(bad_controls)} 个"
                     f"（{', '.join(str(u) for u in bad_controls)}）")
    if notes:
        sec3_lines += [""] + notes

    sec3 = "\n".join(sec3_lines)
    report = (f"{sec1}\n{sec2}\n{sec3}\n\n---\n"
              "*Analysis run using SDID (Arkhangelsky et al. 2021)*")
    report_path = os.path.join(output_dir, "sdid_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved: {report_path}")
    print("\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()

