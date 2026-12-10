# Who Should Get a Marketing Email? Uplift Modelling on the Hillstrom Experiment

An end-to-end, leakage-free uplift modelling study on the 64,000-customer Hillstrom MineThatData email experiment, comparing S-, T-, and X-Learners (Logistic Regression and Random Forest) to determine when targeted emailing outperforms blanket or random sending.

---

## 1. Business Problem
Marketing emails increase customer visits, but sending emails to everyone can waste campaign budget and increase unsubscribe/fatigue risk if many customers would visit anyway ("sure things") or never respond. The business goal is to measure the causal impact of two email campaigns (`Mens E-Mail` and `Womens E-Mail`) and evaluate whether uplift models can rank customers by **incremental visit probability** under targeting budget constraints (10%, 20%, 30%, 50%).

## 2. Why Uplift Modelling Instead of Ordinary Classification
An ordinary classifier predicts $P(\text{visit} \mid X)$, which targets customers with high baseline visit propensity—even if an email does not change their behaviour. Uplift modelling estimates the Conditional Average Treatment Effect (CATE):

$$\tau(X) = P(\text{visit} \mid X, T=1) - P(\text{visit} \mid X, T=0)$$

This isolates **persuadable** customers whose visit probability actually increases because they received the email.

## 3. Dataset and Features
- **Source:** Kevin Hillstrom's MineThatData E-Mail Analytics Challenge (2008), `Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv` (64,000 rows, 12 columns, 0 missing values).
- **Arms (`segment`):** `Mens E-Mail` (`21,307`), `Womens E-Mail` (`21,387`), `No E-Mail` (`21,306`).
- **Features used (7):** `recency` (1–12 months), `history` (past 12-month spend in \$), `mens` (0/1), `womens` (0/1), `zip_code`, `newbie` (0/1), `channel`.
- **Excluded columns:** `history_segment` (redundant binned version of `history`), `segment` (treatment), `visit` (target), `conversion` and `spend` (post-treatment outcomes).
- **Duplicate rows:** 6,562 exact duplicate rows (10.25%) are retained because the dataset has no customer ID and discrete/zero-spend records legitimately collide. See [data/README.md](data/README.md).

## 4. Methodology and Experimental Design
1. **Exploratory & SQL Analysis:** Audited schema/duplicates and ran 5 `sqlite3` queries; verified feature balance descriptively across all three arms (<1 pp max share difference).
2. **Hypothesis Testing:** Implemented a two-proportion z-test (pooled SE for $z$, `math.erfc` for two-sided $p$, unpooled SE for 95% CIs) across 4 tests (`Mens` and `Womens` vs `No E-Mail` on `visit` and `conversion`) with Bonferroni correction ($\alpha = 0.0125$).
3. **Leakage-Free Split:** Split the full 3-arm dataset 70/30 (`random_state=42`, stratified on `segment + visit`) **before** any arm selection (`44,800` train / `19,200` test).
4. **Primary vs. Follow-Up Arm Selection:**
   - Primary analysis selected `Mens E-Mail` (`+7.663 pp` train visit lift vs `+4.528 pp` for `Womens E-Mail`) using training data only.
   - **Exploratory follow-up disclosure:** After `Mens E-Mail` showed weak targeting on test, a follow-up analysis was prompted to compare both arms on `train_all` only using 5×5 repeated stratified CV (`Womens` Qini `22.710 ± 5.109` vs `Mens` `2.568 ± 6.448`), and then evaluated `Womens E-Mail` once on its held-out test set without further tuning. Because this follow-up was triggered after inspecting `Mens` test results and shares the same `6,392` `No E-Mail` test rows, it is an exploratory finding rather than an independent confirmatory experiment.
5. **Preprocessing:** `StandardScaler` (`recency`, `history`) and `OneHotEncoder(handle_unknown="ignore")` (`zip_code`, `channel`) inside `sklearn` `ColumnTransformer` + `Pipeline`, fitted on training folds only.
6. **Exploratory Benchmark vs. Final Model Selection:** Hyperparameters within each learner were tuned via 5-fold CV on training data only, while all 6 learner configurations are compared side-by-side on the test set as an exploratory benchmark. Accordingly, the top-scoring models below are the strongest observed test-set results, not proof of universal superiority.

## 5. Models Implemented
- **S-Learner:** Single `LogisticRegression` or `RandomForestClassifier` with `treatment` as a feature.
- **T-Learner:** Separate treated and control `LogisticRegression` or `RandomForestClassifier` models tuned via 5-fold stratified CV (`neg_log_loss`).
- **X-Learner:** Cross-arm imputed treatment effects ($\tilde{D}^1 = Y^1 - \hat{\mu}_0(X^1)$, $\tilde{D}^0 = \hat{\mu}_1(X^0) - Y^0$) fitted with `Ridge` or `RandomForestRegressor` (5-fold CV) and combined with propensity weight $p = 0.5$.

## 6. Evaluation Metrics
- **Qini Curve & Qini Coefficient:** $Q(k) = Y_T(k) - Y_C(k) \cdot (n_T(k) / n_C(k))$. The Qini coefficient is the area between $Q(k)$ and the straight random-targeting line divided by $N_{\text{test}}$.
- **Uplift Curve & AUUC:** $U(k) = (\bar{Y}_T(k) - \bar{Y}_C(k)) \cdot (k / N_{\text{test}})$; `auuc_excess` subtracts the random baseline area ($0.5 \cdot \text{ATE}$).
- **Targeting Budgets (10%, 20%, 30%, 50%):** Observed uplift in the top $k\%$ ranked customers compared against Treat-All, Treat-None, and a seeded random score (`seed=42`), plus 200 repeated random rankings and a 1,000-resample test-set bootstrap 95% CI.

## 7. Actual Results

### Primary Analysis: `Mens E-Mail vs No E-Mail` (`N_test = 12,784`, 200 Random Qini 95% band: `[-23.348, 26.048]`)
| Model / Baseline | Qini Coef | AUUC Excess | Overall Uplift (pp) | Top 30% Uplift (pp) | Top 30% Diff (pp) | Bootstrap 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S-Learner (LR) | 25.6924 | 0.00393 | 7.650 | 9.148 | +1.498 | [-0.342, 3.643] |
| S-Learner (RF) | -1.3320 | -0.00008 | 7.650 | 8.696 | +1.046 | [-0.937, 2.794] |
| **T-Learner (LR)** | **33.7591** | **0.00531** | 7.650 | **10.178** | **+2.528** | **[0.579, 4.648]** |
| T-Learner (RF) | 4.5807 | 0.00089 | 7.650 | 9.569 | +1.919 | [-0.241, 3.627] |
| X-Learner (LR/Ridge) | 25.3352 | 0.00402 | 7.650 | 9.890 | +2.240 | [0.153, 4.247] |
| X-Learner (RF) | 6.0817 | 0.00092 | 7.650 | 8.735 | +1.085 | [-0.981, 3.006] |
| Random Score (`seed=42`) | 23.8609 | 0.00375 | 7.650 | 9.796 | +2.146 | [0.316, 3.971] |
| Treat-All (100%) | 0.0000 | 0.00000 | 7.650 | 7.650 | 0.000 | [0.000, 0.000] |
| Treat-None (0%) | 0.0000 | 0.00000 | 0.000 | 0.000 | -7.650 | N/A |

### Follow-Up Analysis: `Womens E-Mail vs No E-Mail` (`N_test = 12,808`, 200 Random Qini 95% band: `[-20.387, 18.785]`)
| Model / Baseline | Qini Coef | AUUC Excess | Overall Uplift (pp) | Top 30% Uplift (pp) | Top 30% Diff (pp) | Bootstrap 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S-Learner (LR) | 17.8876 | 0.00310 | 4.511 | 6.136 | +1.624 | [-0.293, 3.495] |
| S-Learner (RF) | 42.6317 | 0.00658 | 4.511 | 7.456 | +2.944 | [1.178, 4.742] |
| T-Learner (LR) | 49.5452 | 0.00763 | 4.511 | 5.543 | +1.031 | [-0.732, 2.875] |
| T-Learner (RF) | 50.2744 | 0.00779 | 4.511 | **7.567** | **+3.055** | **[1.399, 4.828]** |
| **X-Learner (LR/Ridge)** | **51.1118** | **0.00788** | 4.511 | 7.391 | +2.879 | [1.352, 4.615] |
| X-Learner (RF) | 40.5211 | 0.00626 | 4.511 | 5.589 | +1.078 | [-0.652, 2.807] |
| Random Score (`seed=42`) | 11.3059 | 0.00167 | 4.511 | 5.807 | +1.295 | [-0.374, 3.112] |
| Treat-All (100%) | 0.0000 | 0.00000 | 4.511 | 4.511 | 0.000 | [0.000, 0.000] |
| Treat-None (0%) | 0.0000 | 0.00000 | 0.000 | 0.000 | -4.511 | N/A |

## 8. Important Visualizations
![Mens E-Mail Qini and Uplift Curves](figures/mens_qini_uplift_comparison.png)
![Womens E-Mail Qini and Uplift Curves](figures/womens_qini_uplift_comparison.png)

## 9. Business Interpretation
- **Uncapped email volume:** Because `Mens E-Mail` raises visits broadly across customer segments (`+7.650 pp` average test lift), sending `Mens E-Mail` to 100% of customers generates the largest total visit volume (~978 incremental visits per 12,784 customers) if email sending cost is negligible.
- **Constrained budget (20%–30%):** When send volume is capped due to email fatigue, unsubscribe risk, or campaign cost, `Womens E-Mail` exhibits stronger customer heterogeneity. Ranking `Womens E-Mail` customers with `X-Learner (LR/Ridge)` or `T-Learner (RF)` lifts the top-30% response from `4.511 pp` to `7.391 pp` / `7.567 pp` (about 1.6×–1.7× the average rate).
- **Why `visit` is an imperfect proxy:** Website visits do not measure gross margin, order value, or unsubscribe cost. Production deployment would require per-email cost, profit margin per conversion, and long-term customer retention tracking.

## 10. Limitations and Assumptions
- **Historical dataset (2008):** Customer channel habits (`Phone`, `Web`, `Multichannel`) and email open/click behaviour from 2008 may not generalize directly to modern mobile-first email campaigns.
- **Test-sample-only bootstrap:** Bootstrap CIs resample test rows with fixed model predictions and do not capture model-training variability.
- **Shared control test arm in follow-up:** Both `Mens` and `Womens` evaluations share the same `6,392` `No E-Mail` test rows, and the `Womens` follow-up was triggered after inspecting `Mens` results.
- **Sparse conversion/spend:** Uplift was modelled on `visit` rather than `conversion` (~0.6%–1.3%) or `spend`.

## 11. How to Reproduce
```bash
pip install -r requirements.txt
```
Open and run `uplift.ipynb` from top to bottom (seed `42` is fixed throughout). Generated tables are saved under `results/` and plots under `figures/`.

## 12. Technologies Used
Python 3.14, `pandas==3.0.2`, `numpy==2.4.4`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`, `sqlite3`, Jupyter (`ipykernel==7.2.0`).
