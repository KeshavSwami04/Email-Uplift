# Interview Notes — Email Uplift Modelling

## 1. Business Problem & Why Uplift Modelling
- **Problem:** A retailer ran a 3-arm randomized email test (`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`, 64,000 customers) and wants to know whether emails increase visits and which customers should be targeted.
- **Why not ordinary classification (propensity modelling)?** A standard classifier predicts $P(\text{visit} \mid X)$. It ranks loyal "sure things" highest—customers who would visit anyway—wasting campaign budget and risking email fatigue. Uplift modelling estimates the **causal incremental effect** $\tau(X) = P(\text{visit} \mid X, T=1) - P(\text{visit} \mid X, T=0)$ to prioritize "persuadables."

## 2. Treatment, Control & Causal Effect
- **RCT setup:** Customers were randomly assigned (~33.3% each) to `Mens E-Mail`, `Womens E-Mail`, or `No E-Mail`. Descriptive balance checks across `recency`, `history`, `mens`, `womens`, `newbie`, `zip_code`, and `channel` show <1 pp category differences across arms, supporting valid randomization.
- **Causal estimand (CATE):** Under randomized assignment, $T \perp (Y(1), Y(0)) \mid X$, so $\tau(x) = E[Y \mid X=x, T=1] - E[Y \mid X=x, T=0]$ is an unbiased estimate of the Conditional Average Treatment Effect on `visit`.

## 3. S-, T-, and X-Learners (Differences & Trade-offs)
- **S-Learner ("Single"):** Fits one model with `treatment` as a feature. *Limitation:* `LogisticRegression` without explicit interaction terms forces nearly constant uplift across customers (`17.89` Qini on Womens vs `49.55` for T-Learner LR). `RandomForestClassifier` can split on `treatment`, but if `treatment` is weak relative to baseline predictors it may under-split on it.
- **T-Learner ("Two"):** Fits separate treated and control models. Naturally allows all features to interact with treatment. *Limitation:* Subtracting two independent models can amplify calibration/variance noise when treatment effects are small.
- **X-Learner:** Uses the T-learner base models $\hat{\mu}_1, \hat{\mu}_0$ to impute cross-arm treatment effects ($\tilde{D}^1 = Y^1 - \hat{\mu}_0(X^1)$, $\tilde{D}^0 = \hat{\mu}_1(X^0) - Y^0$), fits second-stage regressors $\hat{\tau}_1, \hat{\tau}_0$, and combines them with propensity weight $p = 0.5$. Achieved the strongest observed test-set result on `Womens E-Mail` (`51.11` Qini, top-30% uplift `7.391 pp`, CI `[1.352, 4.615]`), though comparing 6 learners on the test set is an exploratory benchmark rather than proof of universal superiority.

## 4. Why Logistic Regression and Random Forest
- **Logistic Regression:** Well-calibrated probabilities, low variance, fast, interpretable baseline; strong when uplift varies smoothly/linearly with features.
- **Random Forest:** Captures non-linear interactions (`recency` × `history` × `channel`), but requires strong regularization (`min_samples_leaf=100`, `max_depth=8` tuned via 5-fold CV `neg_log_loss`) to avoid overfitting noisy binary outcomes.

## 5. How Data Leakage Was Prevented
1. Split the full 3-arm dataset (`64,000` rows) 70/30 (`random_state=42`, stratified on `segment + visit`) **before** any arm selection or modelling.
2. Selected `Mens E-Mail` in Stage 4 using `train_all` only; later compared `Mens` vs `Womens` in 5×5 repeated stratified CV on `train_all` only before evaluating `Womens` once on `test_all`.
3. Excluded `conversion`, `spend` (post-treatment leakage), `segment` (treatment), and `history_segment` (redundant binned `history`).
4. Placed `StandardScaler` and `OneHotEncoder` inside `sklearn` `Pipeline`s so parameters are fitted only on training folds.

## 6. Evaluation Metrics: Qini, AUUC & Targeting Budgets
- **Qini curve:** $Q(k) = Y_T(k) - Y_C(k) \cdot (n_T(k) / n_C(k))$, measuring cumulative incremental visits in the top $k$ ranked customers. **Qini coefficient:** area between $Q(k)$ and the straight random line, divided by $N_{\text{test}}$.
- **Uplift curve & AUUC:** $U(k) = (\bar{Y}_T(k) - \bar{Y}_C(k)) \cdot (k / N_{\text{test}})$. `auuc_excess` subtracts the random baseline area ($0.5 \cdot \text{ATE}$).
- **Targeting budgets (10%, 20%, 30%, 50%):** Evaluates how much lift we capture if email volume is capped.

## 7. Confidence Intervals & Limitations
- Bootstrap 95% CIs (`1,000` resamples of test rows, `seed=42`) capture **test-sample uncertainty only**—they treat the fitted model predictions as fixed and do not include training-set refitting variance.
- **Repeated random rankings (200 runs):** Essential sanity check because a single random draw (`seed=42`) got Qini `23.86` on `Mens` purely by chance (inside the 95% random band `[-23.35, +26.05]`).

## 8. Key Findings & Business Meaning
- Both emails significantly increased visits (`Mens`: `+7.659 pp`, `Womens`: `+4.523 pp`, Bonferroni $p < 0.001$).
- `Mens E-Mail` is best for **broad/uncapped sending** (`+7.650 pp` test lift), where targeting models add little because uplift is fairly uniform.
- `Womens E-Mail` shows **stronger heterogeneity**: X-Learner (`51.11` Qini) and Random Forest T-Learner (`50.27` Qini) beat the 95% random band (`[-20.39, +18.79]`) by >2.5× and raise top-30% lift from `4.511 pp` to `7.391 pp` / `7.567 pp`.

## 9. Specific Implementation Interview Questions & Short Answers

1. **Why did `S-Learner (LR)` score `17.89` Qini on `Womens E-Mail` while `T-Learner (LR)` scored `49.55`?**  
   Without interaction terms, a single logistic regression only has one `treatment` coefficient, so predicted uplift varies only slightly through the sigmoid curvature. T-learner fits separate feature weights for treated and control, capturing linear treatment-feature interactions.
2. **Why did you keep the 6,562 exact duplicate rows?**  
   There is no customer ID, `recency` is discrete (1–12), several features are binary/categorical, and ~85% of rows have `visit=0, conversion=0, spend=0`. Different customers legitimately collide, so dropping them would distort the randomized counts.
3. **Why did you use `neg_log_loss` instead of accuracy or ROC-AUC in `GridSearchCV`?**  
   Uplift is $\hat{P}_1(X) - \hat{P}_0(X)$, so probability calibration matters directly, not just ranking within one arm. `neg_log_loss` penalizes overconfident probabilities.
4. **In your X-Learner, did computing $\tilde{D}^1 = Y^1 - \hat{\mu}_0(X^1)$ cause in-sample overfitting?**  
   No, because $\hat{\mu}_0$ was trained *only* on control rows ($T=0$), so evaluating $\hat{\mu}_0$ on treated rows ($X^1$) is completely out-of-sample.
5. **Why is the `Womens E-Mail` follow-up analysis slightly weaker methodologically than the primary `Mens E-Mail` test?**  
   Because we decided to investigate `Womens E-Mail` *after* seeing weak `Mens E-Mail` test results, and both test comparisons share the same `6,392` `No E-Mail` test rows. However, all `Womens` CV tuning used `train_all` only.
6. **If a single random ranking (`seed=42`) got `23.86` Qini on `Mens`, how do you know `Mens` LR (`33.76`) is real?**  
   We ran 200 random rankings to measure the null distribution (`[-23.35, +26.05]` 95% range). `33.76` exceeds the 97.5th percentile, and its top-30% bootstrap CI (`[0.58, 4.65]` pp) excludes zero—though the signal is still modest compared to `Womens`.
7. **Why not target based on `spend` or `conversion` directly?**  
   Conversion is ~1% (very sparse) and `spend` is zero-inflated with heavy outliers (up to `$499`), making individual-level uplift on `spend` extremely noisy with 64k rows.
8. **What happens if you add `history_segment` alongside `history`?**  
   `history_segment` is just a bucketed version of `history`, adding redundant collinear features that can hurt unpenalized/linear coefficients without adding information.
