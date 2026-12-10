"""Visualization helpers for Qini and Uplift curves."""

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import compute_auuc, compute_qini


def plot_qini_and_uplift_curves(
    y_test,
    t_test,
    model_scores: dict[str, np.ndarray],
    title_prefix: str,
    save_path: str,
) -> None:
    """Plot Qini curves and Uplift curves side-by-side for all models."""
    n = len(y_test)
    x_pct = np.linspace(0, 100, n + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rand_qini_line = None
    rand_uplift_line = None

    for name, scores in model_scores.items():
        q_vals, q_rand, q_coef = compute_qini(y_test, t_test, scores)
        u_vals, u_rand, auuc, auuc_ex = compute_auuc(y_test, t_test, scores)
        rand_qini_line = q_rand
        rand_uplift_line = u_rand

        style = ":" if "Random" in name else "-"
        lw = 1.5 if "Random" in name else 2.0
        axes[0].plot(x_pct, q_vals, label=f"{name} (Qini={q_coef:.2f})", linestyle=style, linewidth=lw)
        axes[1].plot(x_pct, u_vals * 100, label=f"{name} (AUUC_ex={auuc_ex * 100:.3f})", linestyle=style, linewidth=lw)

    if rand_qini_line is not None:
        axes[0].plot(x_pct, rand_qini_line, label="Random Targeting Line", linestyle="--", color="black")
    if rand_uplift_line is not None:
        axes[1].plot(x_pct, rand_uplift_line * 100, label="Random Targeting Line", linestyle="--", color="black")

    axes[0].set_title(f"{title_prefix}: Qini Curves")
    axes[0].set_xlabel("Percentage of Test Customers Targeted (%)")
    axes[0].set_ylabel("Cumulative Incremental Visits Q(k)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title(f"{title_prefix}: Uplift Curves")
    axes[1].set_xlabel("Percentage of Test Customers Targeted (%)")
    axes[1].set_ylabel("Cumulative Incremental Visit Rate (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
