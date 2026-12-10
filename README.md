# Hillstrom Email Uplift Modelling

## Problem
Marketing emails increase website visits, but sending emails to every customer may not be optimal if volume is limited or if only some customers respond to the campaign. This project uses uplift modelling on an A/B/n email experiment to measure overall email impact and test whether a machine learning model can rank customers by incremental visit lift better than random targeting.

## Data Source
- Dataset: Kevin Hillstrom's MineThatData E-Mail Analytics Challenge (`Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`), 64,000 customers and 12 columns.
- Treatment arms (`segment`): `Mens E-Mail` (21,307), `Womens E-Mail` (21,387), and `No E-Mail` (21,306).
- Outcome used for uplift: `visit` (binary indicator of website visit within two weeks).

## Method
1. **Data Checks & SQL:** Checked shape, data types, missing values (0), and exact duplicate rows (6,562, kept because there is no customer ID), then ran 5 summary queries in `sqlite3`.
2. **EDA & Randomisation Check:** Plotted outcome rates, `recency` and `history` distributions, and visit rates by feature; verified feature balance descriptively across all three arms.
3. **Hypothesis Testing:** Implemented a two-proportion z-test with NumPy and `math.erfc` (pooled SE for z, unpooled SE for 95% CIs) across 4 tests (`Mens E-Mail` and `Womens E-Mail` vs `No E-Mail` on `visit` and `conversion`) with Bonferroni correction ($\alpha = 0.0125$).
4. **Train/Test Split & Uplift Prep:** Split the full three-segment dataset 70/30 (`random_state=42`, stratified on `segment` + `visit`). Selected the stronger email arm (`Mens E-Mail`) on training data only, then filtered both splits to `Mens E-Mail` vs `No E-Mail` (`29,829` train, `12,784` test). Used 7 features (`recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`) inside `sklearn` `ColumnTransformer` + `Pipeline`.
5. **T-Learner Models:** Trained separate treated and control models for Logistic Regression and Random Forest using 5-fold stratified CV (`neg_log_loss`) on training data only, computing uplift as $\hat{P}(\text{visit} \mid \text{email}) - \hat{P}(\text{visit} \mid \text{no email})$.
6. **Test Evaluation:** Evaluated Qini curves, Qini coefficients (area between model curve and random-targeting line divided by `N_test`), top-30% observed uplift vs overall test uplift with 1,000-resample bootstrap 95% CIs, and a 200-run random-ranking sanity check.

## Results

### Primary Analysis: Mens E-Mail vs No E-Mail (`N_test = 12,784`)
| Model / Baseline | Qini Coefficient | Top 30% Uplift (pp) | Overall Uplift (pp) | Difference (pp) | Bootstrap 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression T-Learner | 33.7591 | 10.178 | 7.650 | +2.528 | [0.579, 4.648] |
| Random Forest T-Learner | 3.1515 | 9.152 | 7.650 | +1.502 | [-0.423, 3.342] |
| Random Score (`seed=42`) | 23.8609 | 9.796 | 7.650 | +2.146 | [0.316, 3.971] |

Across 200 random rankings on the `Mens E-Mail` test set, the Qini coefficient has a mean of `0.226`, standard deviation `13.158`, and 2.5%–97.5% range `[-23.348, 26.048]`. Logistic Regression shows a modest ranking signal above the 95% random band, while Random Forest performs no better than random targeting.

### Follow-Up Analysis: Which Email Arm Can Be Targeted?
This second analysis was added after the `Mens E-Mail` models showed weak targeting. Using `train_all` only with 5-fold CV repeated 5 times (stratified on `treatment + visit`), `Womens E-Mail vs No E-Mail` showed a clearly stronger targeting signal than `Mens E-Mail vs No E-Mail`:
- `Mens E-Mail vs No E-Mail` CV Qini: `2.568 ± 6.448` (random: `-1.586 ± 6.893`, diff: `4.154 ± 10.068`)
- `Womens E-Mail vs No E-Mail` CV Qini: `22.710 ± 5.109` (random: `-0.984 ± 5.766`, diff: `23.693 ± 7.499`)

We then trained Logistic Regression and Random Forest T-learners on `Womens E-Mail vs No E-Mail` training rows (`29,885` rows) and evaluated once on the held-out `Womens E-Mail vs No E-Mail` test rows (`12,808` rows), with no further tuning after seeing test results:

| Model / Baseline (`Womens E-Mail`) | Qini Coefficient | Top 30% Uplift (pp) | Overall Uplift (pp) | Difference (pp) | Bootstrap 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression T-Learner | 49.5452 | 5.543 | 4.511 | +1.031 | [-0.732, 2.875] |
| Random Forest T-Learner | 50.2669 | 7.268 | 4.511 | +2.756 | [0.961, 4.455] |
| Random Score (`seed=42`) | 11.3059 | 5.807 | 4.511 | +1.295 | [-0.374, 3.112] |

Across 200 random rankings on the `Womens E-Mail` test set, the Qini coefficient has a mean of `-0.540`, standard deviation `10.260`, and 2.5%–97.5% range `[-20.387, 18.785]`. Both `Womens E-Mail` models clearly exceed the 95% random band (`49.55` and `50.27` vs `18.79`), and Random Forest achieves a statistically clear top-30% gain (`+2.756 pp`, 95% CI `[0.961, 4.455] pp`).

![Qini Curves on Test Set](figures/qini_curves.png)

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `uplift.ipynb` from top to bottom in Jupyter.
