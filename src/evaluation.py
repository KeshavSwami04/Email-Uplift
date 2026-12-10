"""Uplift evaluation metrics: Qini, AUUC, targeting budgets, and bootstrap CIs."""

import numpy as np
import pandas as pd

from src.data_preprocessing import RANDOM_STATE


def observed_uplift(y_vals: np.ndarray, t_vals: np.ndarray) -> float:
    """Observed difference in visit rate: treated minus control."""
    return float(y_vals[t_vals == 1].mean() - y_vals[t_vals == 0].mean())


def compute_qini(y_true, treatment, scores) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Qini curve Q(k) = Y_T(k) - Y_C(k) * (n_T(k) / n_C(k)) and Qini coefficient.

    Qini coefficient is defined as the area between Q(k) and the straight random-targeting
    line from (0, 0) to (N, Q(N)), divided by the number of evaluated rows N.
    """
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_arr = np.asarray(scores, dtype=float)

    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    t_sorted = t_arr[order]

    n = len(y_sorted)
    cum_t_n = np.concatenate(([0.0], np.cumsum(t_sorted == 1)))
    cum_c_n = np.concatenate(([0.0], np.cumsum(t_sorted == 0)))
    cum_t_v = np.concatenate(([0.0], np.cumsum(y_sorted * (t_sorted == 1))))
    cum_c_v = np.concatenate(([0.0], np.cumsum(y_sorted * (t_sorted == 0))))

    qini = np.zeros(n + 1)
    valid = cum_c_n > 0
    qini[valid] = cum_t_v[valid] - cum_c_v[valid] * (cum_t_n[valid] / cum_c_n[valid])

    random_line = np.linspace(0.0, qini[-1], n + 1)
    qini_coef = float(np.trapezoid(qini - random_line) / n)
    return qini, random_line, qini_coef


def compute_auuc(y_true, treatment, scores) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute the Uplift Curve and Area Under the Uplift Curve (AUUC).

    At cutoff k, the uplift curve is U(k) = (Y_T(k)/n_T(k) - Y_C(k)/n_C(k)) * (k / N),
    which equals the cumulative incremental visit rate per total customer.
    AUUC is the trapezoidal area under U(k) over x in [0, 1] (normalized by N);
    AUUC_excess is AUUC minus the random-targeting baseline area (0.5 * overall_ATE).
    """
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_arr = np.asarray(scores, dtype=float)

    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    t_sorted = t_arr[order]

    n = len(y_sorted)
    cum_t_n = np.concatenate(([0.0], np.cumsum(t_sorted == 1)))
    cum_c_n = np.concatenate(([0.0], np.cumsum(t_sorted == 0)))
    cum_t_v = np.concatenate(([0.0], np.cumsum(y_sorted * (t_sorted == 1))))
    cum_c_v = np.concatenate(([0.0], np.cumsum(y_sorted * (t_sorted == 0))))

    uplift_curve = np.zeros(n + 1)
    valid = (cum_t_n > 0) & (cum_c_n > 0)
    k_vals = np.arange(n + 1, dtype=float)
    uplift_curve[valid] = (
        (cum_t_v[valid] / cum_t_n[valid]) - (cum_c_v[valid] / cum_c_n[valid])
    ) * (k_vals[valid] / n)

    random_uplift_line = np.linspace(0.0, uplift_curve[-1], n + 1)
    auuc = float(np.trapezoid(uplift_curve) / n)
    auuc_excess = float(np.trapezoid(uplift_curve - random_uplift_line) / n)
    return uplift_curve, random_uplift_line, auuc, auuc_excess


def top_k_uplift_and_boot_ci(
    y_true,
    treatment,
    scores,
    top_frac: float = 0.30,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float, float, float]:
    """Compute top-k observed uplift vs overall uplift with test-sample bootstrap 95% CI.

    Note: resampling test rows captures test-set sampling uncertainty only;
    it treats the trained model's predictions as fixed.
    """
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    n = len(y_arr)
    k = int(top_frac * n)

    overall = observed_uplift(y_arr, t_arr)
    top_idx = np.argsort(-s_arr, kind="mergesort")[:k]
    top_u = observed_uplift(y_arr[top_idx], t_arr[top_idx])
    diff = top_u - overall

    boot_rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = boot_rng.integers(0, n, size=n)
        y_b, t_b, s_b = y_arr[idx], t_arr[idx], s_arr[idx]
        top_b = np.argsort(-s_b, kind="mergesort")[:k]
        boot_diffs[b] = observed_uplift(y_b[top_b], t_b[top_b]) - observed_uplift(y_b, t_b)

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    return overall, top_u, diff, float(ci_low), float(ci_high)


def evaluate_models_table(
    y_test,
    t_test,
    model_scores: dict[str, np.ndarray],
    budgets: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return main model comparison table and targeting-budget uplift table."""
    y_arr = np.asarray(y_test, dtype=float)
    t_arr = np.asarray(t_test, dtype=int)
    n = len(y_arr)
    overall = observed_uplift(y_arr, t_arr)

    summary_rows = []
    budget_rows = []

    for name, scores in model_scores.items():
        _, _, qini_coef = compute_qini(y_arr, t_arr, scores)
        _, _, auuc, auuc_excess = compute_auuc(y_arr, t_arr, scores)
        _, top30_u, diff30, ci_l, ci_h = top_k_uplift_and_boot_ci(
            y_arr, t_arr, scores, top_frac=0.30, n_boot=n_boot, seed=seed
        )
        summary_rows.append({
            "model": name,
            "qini_coef": round(qini_coef, 4),
            "auuc": round(auuc, 5),
            "auuc_excess": round(auuc_excess, 5),
            "overall_uplift_pp": round(overall * 100, 3),
            "top30_uplift_pp": round(top30_u * 100, 3),
            "top30_diff_pp": round(diff30 * 100, 3),
            "boot_95_ci_pp": f"[{ci_l * 100:.3f}, {ci_h * 100:.3f}]",
        })

        order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
        for frac in budgets:
            k = int(frac * n)
            idx = order[:k]
            u_k = observed_uplift(y_arr[idx], t_arr[idx])
            inc_visits = u_k * k
            budget_rows.append({
                "model": name,
                "budget_pct": int(frac * 100),
                "targeted_n": k,
                "uplift_pp": round(u_k * 100, 3),
                "est_incremental_visits": round(inc_visits, 1),
            })

    # Treat-none and Treat-all baselines
    summary_rows.append({
        "model": "Treat-All (send to 100%)",
        "qini_coef": 0.0,
        "auuc": round(0.5 * overall, 5),
        "auuc_excess": 0.0,
        "overall_uplift_pp": round(overall * 100, 3),
        "top30_uplift_pp": round(overall * 100, 3),
        "top30_diff_pp": 0.0,
        "boot_95_ci_pp": "[0.000, 0.000]",
    })
    summary_rows.append({
        "model": "Treat-None (send to 0%)",
        "qini_coef": 0.0,
        "auuc": 0.0,
        "auuc_excess": 0.0,
        "overall_uplift_pp": 0.0,
        "top30_uplift_pp": 0.0,
        "top30_diff_pp": round(-overall * 100, 3),
        "boot_95_ci_pp": "N/A",
    })

    return pd.DataFrame(summary_rows), pd.DataFrame(budget_rows)


def random_qini_distribution(y_test, t_test, n_runs: int = 200, seed: int = RANDOM_STATE) -> np.ndarray:
    """Repeat random rankings to measure chance variation in Qini coefficients."""
    rng = np.random.default_rng(seed)
    vals = np.empty(n_runs)
    for i in range(n_runs):
        _, _, vals[i] = compute_qini(y_test, t_test, rng.random(len(y_test)))
    return vals
