"""
Synthetic Difference-in-Differences (SDID) estimator.

Adapted from synthdid.py (https://github.com/d2cml-ai/synthdid.py, MIT License),
implementing the estimator of Arkhangelsky, Athey, Hirshberg, Imbens & Wager
(2021, AER 111(12): 4088-4118), with staggered-adoption support following
Clarke, Pailanir, Athey & Wager (2023, The Stata Journal).

Modernized for pandas >= 2.x / numpy >= 1.26:
- panel_matrices rewritten without DataFrameGroupBy.apply (pandas 3.0 drops
  grouping columns from apply results, which breaks the original package).
- Missing outcomes are rejected explicitly instead of silently filled with 0.
- Placebo resampling samples control units without replacement.
- Inference uses a dedicated numpy Generator for reproducible seeds.

Requirements: numeric, contiguous, integer-coded time column (e.g. 1..T).
Treatment must be a 0/1 absorbing indicator. Every unit used in estimation
must have a non-missing outcome at every period of the analysis window
(the calling pipeline is responsible for ensuring this).
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def panel_matrices(data, unit, time, treatment, outcome, covariates=None):
    """Long panel -> estimation-ready frame + adoption break points.

    Returns (data_ref, break_points) where data_ref has columns
    [unit, time, outcome, treatment, treated, ty, tyear] (+ covariates),
    sorted so that control units come first; break_points is the sorted
    array of adoption times (tyear) among treated units.
    """
    treat_vals = set(pd.unique(data[treatment]))
    if not treat_vals.issubset({0, 1}) or len(treat_vals) != 2:
        raise ValueError(
            f"Treatment column '{treatment}' must contain both 0 and 1; "
            f"found {sorted(treat_vals)}."
        )

    cols = [unit, time, outcome, treatment] + list(covariates or [])
    df = data[cols].copy()
    df = df.rename(columns={unit: "unit", time: "time",
                            outcome: "outcome", treatment: "treatment"})

    if df["outcome"].isna().any():
        bad = df.loc[df["outcome"].isna(), "unit"].unique().tolist()
        raise ValueError(
            f"Outcome column has missing values for unit(s) {bad}. "
            "Fix missing data before estimation."
        )

    df["treated"] = df.groupby("unit")["treatment"].transform("max")
    ty = df["time"].where(df["treatment"] == 1)
    df["ty"] = ty
    tyear = ty.groupby(df["unit"]).transform("min")
    df["tyear"] = np.where(df["treated"] == 1, tyear, 0.0)

    break_points = np.sort(df.loc[df["treated"] == 1, "tyear"].unique())

    df = df.sort_values(["treated", "unit", "time"]).reset_index(drop=True)
    keep = ["unit", "time", "outcome", "treatment", "treated", "ty", "tyear"]
    if covariates is not None:
        keep += list(covariates)
    return df[keep], break_points


def collapse_form(Y, N0, T0):
    """Collapse the (N x T) outcome matrix to (N0+1) x (T0+1) form."""
    Y = pd.DataFrame(np.asarray(Y, dtype=float))
    N, T = Y.shape
    row_mean = Y.iloc[0:N0, T0:T].mean(axis=1)
    col_mean = Y.iloc[N0:N, 0:T0].mean(axis=0)
    overall_mean = Y.iloc[N0:N, T0:T].mean().values[0]
    result_top = pd.concat([Y.iloc[0:N0, 0:T0], row_mean], axis=1)
    result_bottom = pd.concat([col_mean.T, pd.Series(overall_mean)], axis=0)
    return pd.concat([result_top, pd.DataFrame(result_bottom).T], axis=0)


def projected(data, outcome, unit, time, covariates):
    """Remove covariate variation by OLS projection on control units."""
    k = len(covariates)
    X = np.array(data[covariates], dtype=float)
    y = np.atleast_2d(np.array(data[outcome], dtype=float)).T

    df_c = data[data.tyear == 0]
    dummies = pd.get_dummies(df_c[[unit, time]].astype(str),
                             columns=[unit, time], drop_first=True)
    df_c = pd.concat([df_c.reset_index(drop=True),
                      dummies.reset_index(drop=True)], axis=1)
    o_h_cov = list(covariates) + list(dummies.columns)

    y_c = np.atleast_2d(df_c[outcome].to_numpy(dtype=float)).T
    X_c = df_c[o_h_cov].to_numpy(dtype=float)
    X_c = np.c_[X_c, np.ones(X_c.shape[0])]

    all_beta = np.linalg.lstsq(X_c, y_c, rcond=None)[0]
    beta = all_beta[:k]

    data = data.copy()
    data[outcome] = y - X @ beta
    return data, beta, X


# ---------------------------------------------------------------------------
# Frank-Wolfe weight solvers
# ---------------------------------------------------------------------------

def fw_step(A, b, x, eta, alpha=None):
    x = np.array(x, dtype=float)
    Ax = A @ x
    half_grad = (Ax - b) @ A + eta * x
    i = int(np.argmin(half_grad))
    if alpha is not None:
        x *= (1 - alpha)
        x[i] += alpha
        return x
    d_x = -x.copy()
    d_x[i] = 1 - x[i]
    if np.all(d_x == 0):
        return x
    d_err = A[:, i] - Ax
    step_upper = -half_grad @ d_x
    step_bot = np.sum(d_err ** 2) + eta * np.sum(d_x ** 2)
    step = step_upper / step_bot if step_bot > 0 else 0.0
    constrained_step = min(1.0, max(0.0, step))
    return x + constrained_step * d_x


def sc_weight_fw(A, b, x=None, intercept=True, zeta=1.0,
                 min_decrease=1e-3, max_iter=1000):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n, k = A.shape
    if x is None:
        x = np.full(k, 1.0 / k)
    if intercept:
        A = A - A.mean(axis=0)
        b = b - b.mean()
    t = 0
    vals = np.array([])
    eta = n * float(zeta) ** 2
    vals_iter = False
    while (t < max_iter) and ((t < 2) or vals_iter):
        t += 1
        x = fw_step(A, b, x, eta=eta)
        err = A @ x - b
        vals = np.append(vals, float(zeta) ** 2 * np.sum(x ** 2)
                         + np.sum(err ** 2) / n)
        nt = len(vals)
        if nt > 1:
            vals_iter = vals[nt - 2] - vals[nt - 1] > min_decrease ** 2
    return {"params": x, "vals": vals}


def sc_weight_covariates(Y, X_covariates, lambda_est=None, omega_est=None,
                         beta_est=None, zeta_lambda=0.0, zeta_omega=0.0,
                         lambda_intercept=True, omega_intercept=True,
                         max_iter=1000, min_decrease=1e-3,
                         update_lambda=True, update_omega=True):
    Y = np.asarray(Y, dtype=float)
    N, T = Y.shape
    N0, T0 = N - 1, T - 1

    if lambda_est is None:
        lambda_est = np.full(T0, 1.0 / T0)
    if omega_est is None:
        omega_est = np.full(N0, 1.0 / N0)
    if beta_est is None:
        beta_est = np.zeros(len(X_covariates))

    def update_weights(Y_, lambda_estimation, omega_estimation):
        if lambda_intercept:
            Y_lambda = Y_[:N0, :] - Y_[:N0, :].mean(axis=0)
        else:
            Y_lambda = Y_[:N0, :]
        if omega_intercept:
            Y_omega = Y_[:, :T0].T - Y_[:, :T0].T.mean(axis=0)
        else:
            Y_omega = Y_[:, :T0].T

        lambda_ = lambda_estimation
        omega_ = omega_estimation
        if update_lambda:
            lambda_ = fw_step(Y_lambda[:, 0:T0], Y_lambda[:, T0],
                              lambda_estimation, eta=N0 * zeta_lambda ** 2)
        if update_omega:
            omega_ = fw_step(Y_omega[:, 0:N0], Y_omega[:, N0],
                             omega_estimation, eta=T0 * zeta_omega ** 2)

        err_lambda = Y_lambda @ np.concatenate((lambda_, [-1]))
        err_omega = Y_omega @ np.concatenate((omega_, [-1]))
        val = (zeta_omega ** 2 * np.sum(omega_ ** 2)
               + zeta_lambda ** 2 * np.sum(lambda_ ** 2)
               + np.sum(err_omega ** 2) / T0
               + np.sum(err_lambda ** 2) / N0)
        return {"val": val, "lambda": lambda_, "omega": omega_,
                "err_lambda": err_lambda, "err_omega": err_omega}

    t = 0
    vals = np.array([])
    y_beta = Y - np.sum(
        np.multiply(X_covariates, beta_est[:, np.newaxis, np.newaxis]), axis=0)
    weights = update_weights(y_beta, lambda_est, omega_est)
    vals_iter = False

    while (t < max_iter) and ((t < 2) or vals_iter):
        t += 1
        coef_grad_beta = []
        for x_cov in X_covariates:
            s_lambda = np.dot(weights["err_lambda"], x_cov[:N0, :]) \
                @ np.concatenate([weights["lambda"], [-1]]) / N0
            s_omega = np.dot(weights["err_omega"], x_cov[:, :T0].T) \
                @ np.concatenate([weights["omega"], [-1]]) / T0
            coef_grad_beta.append(s_lambda + s_omega)
        grad_beta = -np.array(coef_grad_beta)
        alpha = 1.0 / (t + 1)
        beta_est = beta_est - alpha * grad_beta
        y_beta = Y - np.sum(
            np.multiply(X_covariates, beta_est[:, np.newaxis, np.newaxis]),
            axis=0)
        weights = update_weights(y_beta, weights["lambda"], weights["omega"])
        vals = np.append(vals, weights["val"])
        tn = len(vals)
        if tn >= 2:
            vals_iter = vals[tn - 2] - vals[tn - 1] > min_decrease ** 2

    return {"lambda": weights["lambda"], "omega": weights["omega"],
            "beta": beta_est, "vals": vals}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def sum_normalize(x):
    s = np.sum(x)
    if s != 0:
        return x / s
    return np.full(len(x), 1.0 / len(x))


def sparsify_function(v):
    v = np.asarray(v, dtype=float)
    v = np.where(v <= np.max(v) / 4, 0.0, v)
    return sum_normalize(v)


def att_mult(Y_beta, omega, _lambda, N1, T1):
    weights_omega = np.concatenate((-omega, np.full(N1, 1.0 / N1)))
    weights_lambda = np.concatenate((-_lambda, np.full(T1, 1.0 / T1)))
    return weights_omega @ np.asarray(Y_beta, dtype=float) @ weights_lambda


# ---------------------------------------------------------------------------
# Core estimation (block + staggered adoption)
# ---------------------------------------------------------------------------

def sdid(data, unit, time, treatment, outcome, covariates=None,
         cov_method="optimized", eta_lambda=1e-6, omega_intercept=True,
         lambda_intercept=True, max_iter=10000, sparsify=sparsify_function,
         max_iter_pre_sparsify=100, synth=False, did=False):
    tdf, ttime = panel_matrices(data, unit, time, treatment, outcome,
                                covariates)
    tdf_raw = tdf
    if covariates is not None and cov_method == "projected":
        tdf, _, _ = projected(tdf, "outcome", "unit", "time", covariates)

    T_total = 0
    break_points = len(ttime)
    tau_hat = np.zeros(break_points)
    tau_hat_wt = np.zeros(break_points)
    N0s, T0s, N1s, T1s = [], [], [], []
    Y_beta, Y_units = [], []
    lambda_estimate, omega_estimate = [], []
    beta_covariate = []

    for i, time_eval in enumerate(ttime):
        df_y = tdf[tdf.tyear.isin([time_eval, 0])]
        N1 = len(np.unique(df_y.loc[df_y.treated == 1, "unit"]))
        T1 = int(np.max(tdf.time) - time_eval + 1)
        T_total += N1 * T1
        tau_hat_wt[i] = N1 * T1
        Y = df_y.pivot_table(index="unit", columns="time", values="outcome",
                             sort=False)
        if Y.isna().any().any():
            raise ValueError(
                "Panel is not complete: missing unit-time cells in the "
                "estimation window. Fix or drop incomplete units first."
            )
        Y_units.append(Y.index)
        N, T = Y.shape
        N0, T0 = int(N - N1), int(T - T1)
        N0s.append(N0)
        T0s.append(T0)
        N1s.append(N1)
        T1s.append(T1)
        Yc = collapse_form(Y, N0, T0)

        prediff = np.diff(np.asarray(Y.iloc[:N0, :T0], dtype=float), axis=1)
        noise_level = np.sqrt(np.var(prediff.flatten(), ddof=1))

        eta_omega = ((N - N0) * (T - T0)) ** (1 / 4)
        zeta_omega = eta_omega * noise_level
        zeta_lambda = eta_lambda * noise_level
        min_decrease = 1e-5 * noise_level

        Al, bl = Yc.iloc[:N0, :T0], Yc.iloc[:N0, T0]
        Ao, bo = Yc.T.iloc[:T0, :N0], Yc.T.iloc[:T0, N0]

        if covariates is None or cov_method == "projected":
            lambda_est = np.full(T0, 1.0 / T0)
            omega_est = np.full(N0, 1.0 / N0)
            if not did:
                if not synth:
                    lambda_opt = sc_weight_fw(
                        Al, bl, None, intercept=lambda_intercept,
                        zeta=zeta_lambda, min_decrease=min_decrease,
                        max_iter=max_iter_pre_sparsify)
                omega_opt = sc_weight_fw(
                    Ao, bo, None, intercept=omega_intercept,
                    zeta=zeta_omega, min_decrease=min_decrease,
                    max_iter=max_iter_pre_sparsify)

                if sparsify is not None:
                    if not synth:
                        lambda_opt = sc_weight_fw(
                            Al, bl, sparsify(lambda_opt["params"]),
                            intercept=lambda_intercept, zeta=zeta_lambda,
                            min_decrease=min_decrease, max_iter=max_iter)
                    omega_opt = sc_weight_fw(
                        Ao, bo, sparsify(omega_opt["params"]),
                        intercept=omega_intercept, zeta=zeta_omega,
                        min_decrease=min_decrease, max_iter=max_iter)

                if not synth:
                    lambda_est = lambda_opt["params"]
                omega_est = omega_opt["params"]

            omg = np.concatenate((-omega_est, np.full(N1, 1.0 / N1)))
            lmd = np.concatenate((-lambda_est, np.full(T1, 1.0 / T1)))
            tau_hat[i] = omg @ np.asarray(Y, dtype=float) @ lmd
            Y_beta.append(Y)

        if covariates is not None and cov_method == "optimized":
            Yc_arr = np.asarray(Yc, dtype=float)
            X, Xc = [], []
            for cov in covariates:
                X_i = df_y.pivot_table(index="unit", columns="time",
                                       values=cov, sort=False, fill_value=0)
                Xc.append(np.asarray(collapse_form(X_i, N0, T0), dtype=float))
                X.append(np.asarray(X_i, dtype=float))
            weights_cov = sc_weight_covariates(
                Yc_arr, Xc, zeta_lambda=zeta_lambda, zeta_omega=zeta_omega,
                lambda_intercept=lambda_intercept,
                omega_intercept=omega_intercept, min_decrease=min_decrease,
                max_iter=max_iter)
            lambda_est = weights_cov["lambda"]
            omega_est = weights_cov["omega"]
            beta_est = weights_cov["beta"]
            beta_covariate.append(beta_est)

            omg = np.concatenate((-omega_est, np.full(N1, 1.0 / N1)))
            lmd = np.concatenate((-lambda_est, np.full(T1, 1.0 / T1)))
            y_beta = np.asarray(Y, dtype=float) - np.sum(
                np.multiply(X, beta_est[:, np.newaxis, np.newaxis]), axis=0)
            Y_beta.append(pd.DataFrame(y_beta, index=Y.index,
                                       columns=Y.columns))
            tau_hat[i] = omg @ y_beta @ lmd

        lambda_estimate.append(lambda_est)
        omega_estimate.append(omega_est)

    weights = {"lambda": lambda_estimate, "omega": omega_estimate}
    tau_hat_wt = tau_hat_wt / T_total
    att = float(np.dot(tau_hat, tau_hat_wt))

    att_info = pd.DataFrame({
        "time": ttime,
        "att_time": tau_hat,
        "att_wt": tau_hat_wt,
        "N0": N0s, "T0": T0s, "N1": N1s, "T1": T1s,
    })
    return {
        "att": att,
        "att_info": att_info,
        "weights": weights,
        "beta_covariate": beta_covariate,
        "data_ref": tdf_raw,
        "break_points": ttime,
        "Y_beta": Y_beta,
        "Y_units": Y_units,
    }


# ---------------------------------------------------------------------------
# Variance estimation
# ---------------------------------------------------------------------------

def bootstrap_se(data_ref, n_reps=200, seed=None):
    rng = np.random.default_rng(seed)
    unique_id = np.unique(data_ref.unit)
    N = len(unique_id)

    def theta_bt():
        sample_id = rng.choice(unique_id, replace=True, size=N)
        parts = []
        for j, sid in enumerate(sample_id):
            data_c = data_ref[data_ref.unit == sid].copy()
            data_c["unit"] = f"{sid}__{j}"
            parts.append(data_c)
        sampled_df = pd.concat(parts, ignore_index=True)
        if len(np.unique(sampled_df.treatment)) != 2:
            return None
        return sdid(sampled_df, "unit", "time", "treatment",
                    "outcome")["att"]

    att_bt = np.array([])
    while len(att_bt) < n_reps:
        aux = theta_bt()
        if aux is not None:
            att_bt = np.append(att_bt, aux)
    return float(np.sqrt(np.sum((att_bt - att_bt.mean()) ** 2) / n_reps))


def placebo_se(data_ref, n_reps=200, seed=None):
    rng = np.random.default_rng(seed)
    tr_years = data_ref.query("time == tyear and tyear != 0").time.to_numpy()
    N_tr = len(tr_years)
    df_co = data_ref.query("treated == 0")
    units_df_co = np.unique(df_co.unit)
    N_co = len(units_df_co)
    if N_co < N_tr:
        raise ValueError(
            f"Placebo inference needs at least {N_tr} control units; "
            f"only {N_co} available. Use bootstrap instead."
        )

    def theta_pb():
        placebo_units = rng.choice(units_df_co, size=N_tr, replace=False)
        placebo_years = pd.DataFrame(
            {"unit": placebo_units, "tyear1": tr_years})
        aux_data = df_co.merge(placebo_years, on="unit", how="left")
        aux_data["tyear"] = aux_data["tyear1"].fillna(0)
        aux_data["treatment"] = np.where(
            (aux_data.tyear != 0) & (aux_data.time >= aux_data.tyear), 1, 0)
        aux_data = aux_data.drop(columns=["tyear1"])
        return sdid(aux_data, "unit", "time", "treatment", "outcome")["att"]

    att_pb = np.array([theta_pb() for _ in range(n_reps)])
    return float(np.sqrt(np.sum((att_pb - att_pb.mean()) ** 2) / n_reps))


def _jackknife_iteration(data, time_breaks, weights, unit_index):
    weighted_atts = np.array([])
    total_treated_unit_periods = int((data.treatment == 1).sum())

    for tyear_index, treatment_year in enumerate(time_breaks):
        tyear_data = data[data.tyear.isin([0, treatment_year])]
        N_treated = pd.unique(
            data.loc[data.tyear == treatment_year, "unit"]).shape[0]
        tyear_omegas = -weights["omega"][tyear_index]
        N_control = tyear_omegas.shape[0]
        tyear_omegas = np.concatenate(
            [tyear_omegas, np.full(N_treated, 1.0 / N_treated)])
        if unit_index < N_control:
            tyear_omegas = np.delete(tyear_omegas, unit_index)
        tyear_lambdas = -weights["lambda"][tyear_index]
        T_post = pd.unique(tyear_data.time).shape[0] - tyear_lambdas.shape[0]
        tyear_lambdas = np.concatenate(
            [tyear_lambdas, np.full(T_post, 1.0 / T_post)])
        data_matrix = tyear_data.pivot_table(
            values="outcome", index="unit", columns="time",
            sort=False).to_numpy()
        att = tyear_omegas @ data_matrix @ tyear_lambdas.T
        att_weight = (N_treated * T_post) / total_treated_unit_periods
        weighted_atts = np.concatenate([weighted_atts, [att * att_weight]])

    return np.array([weighted_atts.sum()])


def jackknife_se(data_ref, time_breaks, att, weights):
    for tyear in time_breaks:
        n_treated = pd.unique(
            data_ref.loc[data_ref.tyear == tyear, "unit"]).shape[0]
        if n_treated < 2:
            raise ValueError(
                "Jackknife inference needs more than one treated unit per "
                f"adoption period; period {tyear} has {n_treated}."
            )

    unique_units = pd.unique(data_ref.unit)
    jackknife_atts = np.array([])

    for unit_index, unit in enumerate(unique_units):
        iteration_att = _jackknife_iteration(
            data_ref[data_ref.unit != unit],
            time_breaks,
            weights,
            unit_index,
        )
        jackknife_atts = np.concatenate([jackknife_atts, iteration_att])

    total_units = unique_units.shape[0]
    var_jk = (total_units - 1) / total_units * np.sum(
        (jackknife_atts - att) ** 2)
    return float(np.sqrt(var_jk))


# ---------------------------------------------------------------------------
# Estimator class
# ---------------------------------------------------------------------------

class Synthdid:
    """SDID estimator with the synthdid.py API surface.

    Usage:
        model = Synthdid(df, "unit", "time", "treatment", "outcome")
        model.fit().vcov(method="placebo", n_reps=200, seed=42).summary()
        model.summary2  # DataFrame with ATT / Std. Err. / t / P>|t|

    .fit(synth=True) gives the synthetic control estimator,
    .fit(did=True) gives the standard diff-in-diff estimator.
    """

    def __init__(self, data, unit="unit", time="time", treatment="treatment",
                 outcome="outcome", covariates=None):
        self.data = data
        self.unit, self.time = unit, time
        self.treatment, self.outcome = treatment, outcome
        self.covariates = covariates
        self.se = None
        self.data_ref, self.ttime = panel_matrices(
            data, unit, time, treatment, outcome, covariates=covariates)

    def fit(self, cov_method="optimized", eta_lambda=1e-6,
            omega_intercept=True, lambda_intercept=True, max_iter=10000,
            sparsify=sparsify_function, max_iter_pre_sparsify=100,
            synth=False, did=False):
        result = sdid(
            self.data, self.unit, self.time, self.treatment, self.outcome,
            covariates=self.covariates, cov_method=cov_method,
            eta_lambda=eta_lambda, omega_intercept=omega_intercept,
            lambda_intercept=lambda_intercept, max_iter=max_iter,
            sparsify=sparsify,
            max_iter_pre_sparsify=max_iter_pre_sparsify,
            synth=synth, did=did)
        self.att = result["att"]
        self.att_info = result["att_info"]
        self.weights = result["weights"]
        self.beta_covariate = result["beta_covariate"]
        self.Y_betas = result["Y_beta"]
        self.Y_units = result["Y_units"]
        self.synth, self.did = synth, did
        return self

    def vcov(self, method="placebo", n_reps=200, seed=None):
        if method == "placebo":
            self.se = placebo_se(self.data_ref, n_reps=n_reps, seed=seed)
        elif method == "bootstrap":
            self.se = bootstrap_se(self.data_ref, n_reps=n_reps, seed=seed)
        elif method == "jackknife":
            self.se = jackknife_se(self.data_ref, self.ttime, self.att,
                                   self.weights)
        else:
            raise ValueError(f"Unknown vcov method: {method}")
        return self

    def summary(self):
        from scipy.stats import norm
        att = self.att
        se = self.se
        if se is not None:
            t = att / se
            p_val = 2 * (1 - norm.cdf(abs(t)))
        else:
            se, t, p_val = "-", "-", "-"
        self.summary2 = pd.DataFrame({
            "ATT": [att], "Std. Err.": [se],
            "t": [t], "P>|t|": [p_val],
        })
        return self
