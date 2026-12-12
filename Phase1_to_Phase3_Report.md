# Supervised Credit Default Risk Classification — Project Report (Phases 1 to 3)

**Institution:** National University of Computer & Emerging Sciences (NUCES)  
**Department:** Department of Software Engineering  
**Scope Covered:** Data Acquisition through Phase 3 (Feature Engineering, Encoding & Class Imbalance Handling)

---

## Work Distribution

| Team Member | Roll Number | Assigned Scope & Contributions |
| :--- | :--- | :--- |
| Member 1 (Edit Name) | 23F-XXXX | Dataset verification, Phase 1 missingness taxonomy, anomaly/outlier remediation, and strict stratified split |
| Member 2 (Edit Name) | 23F-XXXX | Phase 2 target imbalance proof, continuous/categorical profiling, hypothesis testing, and multicollinearity audit |
| Member 3 (Edit Name) | 23F-XXXX | Phase 3 domain feature engineering, `ColumnTransformer` (OHE, cross-fitted `TargetEncoder`, `RobustScaler`), and training-only imbalance setup |

---

## 1. Data Acquisition & Verification

We loaded the three project CSV files locally from `data/` (excluded from Git via `.gitignore`) and verified their dimensions against the project specification:

| File Name | Observed Shape | Role in Pipeline |
| :--- | :--- | :--- |
| `application_train.csv` | `307,511` rows x `122` columns | Labelled training, validation, and test evaluation pool (`TARGET` in `{0, 1}`) |
| `application_test.csv` | `48,744` rows x `121` columns | Unlabelled inference set without `TARGET` |
| `HomeCredit_columns_description.csv` | `219` rows x `5` columns | Official feature dictionary across tables |

In `application_train.csv`, there are **0 duplicate `SK_ID_CURR` identifiers**. The raw table contains 65 `float64` columns, 41 `int64` columns, and 16 string/categorical columns.

---

## 2. Phase 1: Data Cleaning & Anti-Leakage Architecture

### 2.1 Anomaly, Negative Day Scale & Rare Category Fixes

1. **`DAYS_EMPLOYED == 365243` Sentinel:** Exactly **55,374** rows in `application_train.csv` (18.01%) and **9,274** rows in `application_test.csv` contain `365243` (~1,000 years). Cross-checking shows a 100% overlap (`55,374 / 55,374`) with `ORGANIZATION_TYPE == 'XNA'`, comprising 55,352 `Pensioner` applicants and 22 `Unemployed` applicants. We flagged these rows in a new binary column `DAYS_EMPLOYED_ANOM` and replaced `365243` with `NaN`.
2. **Negative Day Counts Converted to Positive Scales:** Raw day counts are negative relative to the application date. We converted `DAYS_BIRTH` into `AGE_YEARS` (20.51 to 69.07 years), `DAYS_EMPLOYED` into `YEARS_EMPLOYED` (up to 49.04 years after sentinel removal), and converted `DAYS_ID_PUBLISH`, `DAYS_REGISTRATION`, and `DAYS_LAST_PHONE_CHANGE` into positive day counts (`*_POS`), dropping the raw negative originals to avoid redundant 100% collinear columns.
3. **Rare Categorical Entries:** Inspecting string columns uncovered 4 rows with `CODE_GENDER == 'XNA'` in `application_train.csv` (0 in `application_test.csv`), 2 rows with `NAME_FAMILY_STATUS == 'Unknown'`, and tiny income classes (`Student`: 18, `Businessman`: 10, `Maternity leave`: 5). We replaced `'XNA'` in `CODE_GENDER` and `'Unknown'` in `NAME_FAMILY_STATUS` with `NaN` so they are mode-imputed cleanly without creating spurious test-mismatched columns, and configured `min_frequency=25` in `OneHotEncoder` for rare categories.

### 2.2 Missing Value Taxonomy & Drop Threshold Justification

After fixing the `DAYS_EMPLOYED` sentinel, 70 columns in the training table had missing entries. Rather than dropping columns blindly, we categorized every missing column by mechanism:

- **Structural Nulls (55 columns):**
  - `OWN_CAR_AGE` (65.99% missing): missing 100.00% of the time when `FLAG_OWN_CAR == 'N'`, versus 0.005% when `'Y'`.
  - Apartment/building attributes (`COMMONAREA_*`, `NONLIVINGAPARTMENTS_*`, `LIVINGAPARTMENTS_*`, `FLOORSMIN_*`, `YEARS_BUILD_*`, `APARTMENTS_*`, `FLOORSMAX_*`, etc., 47.40%–69.87% missing): unrecorded for applicants not residing in multi-unit apartments. Noticeably, applicants missing `APARTMENTS_AVG` default at **9.15%** compared to **6.96%** when present.
  - `YEARS_EMPLOYED` (18.01% missing): undefined for pensioners and unemployed applicants after replacing `365243`.
  - `AMT_REQ_CREDIT_BUREAU_*` (6 columns, all identically 13.50% missing): applicants without attached bureau enquiry histories (10.34% default rate when missing vs. 7.72% when present).
- **Missing at Random — MAR (3 columns):**
  - `OCCUPATION_TYPE` (31.35% missing): heavily concentrated among pensioners and unemployed applicants (`6.51%` default when missing vs. `8.79%` when present).
  - `EXT_SOURCE_1` (56.38% missing) and `EXT_SOURCE_3` (19.83% missing): Chi-square tests confirm statistically significant differences in default rate between missing and non-missing groups ($p < 10^{-5}$).
- **Missing Completely at Random — MCAR (12 columns):**
  - Low-frequency omissions (< 0.5%) such as `NAME_TYPE_SUITE` (0.42%), `OBS/DEF_*_CNT_SOCIAL_CIRCLE` (0.33%), `EXT_SOURCE_2` (0.21%, $p = 0.911$), `AMT_GOODS_PRICE` (0.09%, $p = 0.836$), `AMT_ANNUITY` (0.004%, $p = 0.619$), and `CNT_FAM_MEMBERS` (0.0007%).

**Why 60% instead of 50% as the drop threshold?**  
A 50% threshold would drop `EXT_SOURCE_1` (56.38% missing), which has one of the strongest negative correlations with default (`r = -0.156`). Setting the cutoff at **60%** drops the **17** ultra-sparse building detail columns and `OWN_CAR_AGE` (already represented by `FLAG_OWN_CAR`) while retaining `EXT_SOURCE_1`. For all 40 retained columns with >= 0.5% missingness (excluding `YEARS_EMPLOYED`, whose missingness is already represented by `DAYS_EMPLOYED_ANOM`), we added explicit binary `<col>_MISSING` flags so supervised models retain the structural/MAR signal after median/mode imputation.

![Missingness Taxonomy](figures/missingness_taxonomy.png)

### 2.3 Strict Anti-Leakage Split & Outlier Remediation

Before fitting any outlier cap, imputer, encoder, or scaler, we performed a **stratified 70% / 15% / 15% split** on `TARGET`:
- **Training Split:** `215,257` rows (`8.0727%` positive)
- **Validation Split:** `46,127` rows (`8.0738%` positive)
- **Held-Out Test Split:** `46,127` rows (`8.0738%` positive)

On the training split only, IQR auditing flagged severe upper-tail skewness:
- `AMT_INCOME_TOTAL`: median `148,500`, Q3 `202,500`, IQR upper fence `337,500` (`9,856` IQR outliers, 4.58%), and an extreme maximum of **`117,000,000`**.
- `AMT_CREDIT`: median `516,397.5`, Q3 `808,650`, IQR upper fence `1,616,625` (`4,612` IQR outliers, 2.14%), maximum `4,050,000`.

We fit 1st–99th percentile Winsorization caps strictly on `train_split` (`[45,000, 472,500]` for `AMT_INCOME_TOTAL`; `[76,410, 1,853,332.20]` for `AMT_CREDIT`) and added `log1p`-transformed versions (`*_LOG1P`) for linear and distance-based models.

![Outlier Remediation](figures/outlier_remediation.png)

---

## 3. Phase 2: Exploratory Data Analysis & Statistical Testing

All Phase 2 profiling and hypothesis tests were computed strictly on the cleaned training split (`n = 215,257`).

### 3.1 Target Imbalance & Mathematical Proof Against Accuracy

The training split contains **197,880** repaid applications (`91.93%`) and **17,377** defaults (`8.07%`), an imbalance ratio of **11.39 : 1**.

If a naive majority-class classifier predicts $\hat{y}_i = 0$ for every applicant, then $TP = 0$ and $FP = 0$:
$$\text{Accuracy} = \frac{TP + TN}{N} = \frac{197,880}{215,257} = 91.93\%$$
At the same time:
$$\text{Recall}_{\text{class 1}} = \frac{TP}{TP + FN} = \frac{0}{17,377} = 0.00\%, \qquad F_1 = 0.00$$
Because approving a defaulting borrower loses loan principal (False Negative cost $\gg$ False Positive opportunity cost), a 91.93%-accurate model catches zero defaulters and fails the business objective. Subsequent modeling must therefore rely on **ROC-AUC**, **Precision/Recall/F1 at tuned decision thresholds**, and calibration metrics (**Log-Loss** and **Brier Score**).

![Target Imbalance](figures/target_imbalance.png)

### 3.2 Continuous & Categorical Risk Drivers with Hypothesis Tests

Non-parametric Mann-Whitney U tests, Welch's t-tests, and Chi-square tests of independence confirm strong, statistically significant separation across multiple risk drivers:

- **External Bureau Scores (`EXT_SOURCE_1/2/3`)**: Strongest continuous predictors in the table (all Mann-Whitney $p \approx 0.0$, rank-biserial $|r|$ between `0.3125` and `0.3579`). Defaulters show substantially lower medians (`EXT_SOURCE_3`: `0.3808` vs `0.5460`; `EXT_SOURCE_2`: `0.4405` vs `0.5739`; `EXT_SOURCE_1`: `0.3592` vs `0.5167`).
- **Age & Employment Stability**: Defaulters are younger (`AGE_YEARS` median `39.06` vs `43.46`, $p = 2.06 \times 10^{-296}$) and have shorter employment tenures (`YEARS_EMPLOYED` median `3.34` vs `4.64` years, $p = 6.26 \times 10^{-256}$).
- **Categorical Segments (Chi-square & Cramér's V)**:
  - `OCCUPATION_TYPE` ($\chi^2 = 1386.07$, $p = 1.40 \times 10^{-283}$, $V = 0.0802$): Drivers (`11.12%`, $n=13,088$) and Laborers (`10.58%`, $n=38,591$) default at more than twice the rate of Accountants (`4.56%`, $n=6,842$).
  - `ORGANIZATION_TYPE` ($\chi^2 = 1148.73$, $p = 4.97 \times 10^{-203}$, $V = 0.0731$): Construction (`12.12%`) and Self-employed (`10.24%`) exceed the `8.07%` average, while `XNA`/Pensioner (`5.41%`) and School (`5.83%`) sit well below average.
  - `NAME_INCOME_TYPE` ($\chi^2 = 820.32$, $V = 0.0617$), `NAME_EDUCATION_TYPE` ($\chi^2 = 694.08$, $V = 0.0568$; Lower secondary `11.00%` vs Higher education `5.39%`), `CODE_GENDER` ($\chi^2 = 646.88$, $V = 0.0548$; Male `10.14%` vs Female `7.00%`), and `NAME_CONTRACT_TYPE` (Cash loans `8.34%` vs Revolving loans `5.55%`) all exhibit sharp risk separation.

![Continuous Risk Profiles](figures/continuous_risk_profiles.png)
![Categorical Default Rates](figures/categorical_default_rates.png)

### 3.3 Correlation & Multicollinearity Audit

Ranking linear correlations with `TARGET` highlights `REGION_RATING_CLIENT_W_CITY` (`+0.061`), `REGION_RATING_CLIENT` (`+0.058`), `REG_CITY_NOT_WORK_CITY` (`+0.051`), and housing missingness flags (`+0.040`) as top positive risk indicators, while `EXT_SOURCE_3` (`-0.178`), `EXT_SOURCE_2` (`-0.160`), `EXT_SOURCE_1` (`-0.156`), `AGE_YEARS` (`-0.079`), and `YEARS_EMPLOYED` (`-0.076`) are top negative indicators.

Our multicollinearity scan found **62** numeric feature pairs with $|r| \ge 0.85$, dominated by:
1. `AMT_CREDIT_WINSOR` and `AMT_GOODS_PRICE` (`r = 0.982`).
2. `REGION_RATING_CLIENT` and `REGION_RATING_CLIENT_W_CITY` (`r = 0.951`).
3. Social circle 30-day vs. 60-day counts (`r = 0.999` for observations, `0.859` for defaults).
4. Retained housing `_AVG`, `_MEDI`, and `_MODE` triplets (`r = 0.968` to `0.997`).

This directly informs Phase 4 modeling: unregularized OLS/logistic weights on raw collinear blocks will be unstable, making L2 (Ridge) and L1 (Lasso) regularization essential.

![Target Correlation Ranking](figures/target_correlation_ranking.png)
![Correlation Heatmap](figures/correlation_heatmap.png)

---

## 4. Phase 3: Feature Engineering, Encoding & Class Imbalance Handling

### 4.1 Domain Feature Engineering (12 Supervised Predictors)

We engineered 12 financial ratios and multi-source aggregations (exceeding the minimum 5 requirement) using Winsorized amounts to prevent extreme-outlier distortion:

| Feature | Definition | Financial Rationale | Train Pearson $r$ | Mann-Whitney $p$ |
| :--- | :--- | :--- | :---: | :---: |
| `EXT_SOURCE_MEAN` | Mean of available `EXT_SOURCE_1/2/3` | Consensus external credit rating | `-0.2220` | `0.0` |
| `EXT_SOURCE_PROD` | Product of `EXT_SOURCE_1/2/3` (0.5 fallback) | Joint interaction across bureau scores | `-0.1890` | `0.0` |
| `EMPLOYED_TO_AGE_RATIO` | `YEARS_EMPLOYED / AGE_YEARS` | Career stability relative to age | `-0.0688` | `3.85e-183` |
| `GOODS_CREDIT_RATIO` | `AMT_GOODS_PRICE / AMT_CREDIT_WINSOR` | Asset collateral coverage / down payment | `-0.0608` | `2.34e-194` |
| `BUREAU_ENQUIRIES_TOTAL` | Sum of `AMT_REQ_CREDIT_BUREAU_*` | Recent credit-seeking velocity | `+0.0260` | `1.13e-35` |
| `EXT_SOURCE_STD` | Std dev across available `EXT_SOURCE_*` | Disagreement across credit bureaus | `+0.0252` | `3.59e-18` |
| `CONTACT_REACHABILITY_SCORE` | Sum of 6 phone/mobile/email flags | Applicant verification footprint | `+0.0207` | `1.27e-23` |
| `DOCUMENTS_SUBMITTED_COUNT` | Count of `FLAG_DOCUMENT_*` flags | Documentation completeness | `+0.0178` | `7.42e-18` |
| `INCOME_PER_PERSON` | `AMT_INCOME_TOTAL_WINSOR / CNT_FAM_MEMBERS` | Household-adjusted disposable income | `-0.0151` | `6.00e-16` |
| `ANNUITY_INCOME_RATIO` | `AMT_ANNUITY / AMT_INCOME_TOTAL_WINSOR` | Debt-service-to-income burden | `+0.0143` | `5.19e-17` |
| `CREDIT_TERM_RATE` | `AMT_ANNUITY / AMT_CREDIT_WINSOR` | Monthly installment rate / inverse term | `+0.0142` | `3.53e-46` |
| `CREDIT_INCOME_RATIO` | `AMT_CREDIT_WINSOR / AMT_INCOME_TOTAL_WINSOR` | Total credit leverage vs. income | `-0.0076` | `0.280` |

Notice that `EXT_SOURCE_MEAN` (`r = -0.2220`) outperforms every single raw feature in `application_train.csv`.

### 4.2 Supervised Encoding & Scaling `ColumnTransformer`

Excluding `SK_ID_CURR`, `TARGET`, and raw unclipped `AMT_INCOME_TOTAL`/`AMT_CREDIT` (replaced by `_WINSOR`, `_LOG1P`, and engineered ratios), our `ColumnTransformer` routes **158 input columns** into three branches:
1. **Numeric (`143` columns):** `SimpleImputer(strategy="median")` followed by `RobustScaler()`.
2. **Low-cardinality categoricals (`13` columns, `<= 10` unique values):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore", min_frequency=25)`.
3. **High-cardinality categoricals (`2` columns: `OCCUPATION_TYPE`, `ORGANIZATION_TYPE`):** `SimpleImputer(strategy="constant", fill_value="Missing")` followed by in-fold cross-fitted `TargetEncoder(target_type="binary", smooth="auto", cv=5)`.

Fitting strictly on `(train_fe, y_train)` produces **200** clean numeric features across all splits with `np.isfinite(...) == True` everywhere:
- `X_train`: `(215,257, 200)`
- `X_val`: `(46,127, 200)`
- `X_test`: `(46,127, 200)`
- `X_kaggle_test`: `(48,744, 200)`

### 4.3 Supervised Class Imbalance Handling (Training Split Only)

To support Phase 4 supervised classifiers without ever altering validation or test class priors (`8.07%`), we prepared two leak-free training-only strategies:
1. **Balanced Class / Sample Weights:** `{0: 0.543908, 1: 6.193733}` computed strictly from `y_train` via `compute_class_weight("balanced")`.
2. **Controlled Hybrid Resampled Training Matrix (`X_train_resampled`):** Constructed strictly from `X_train` (`104,260` rows: `78,195` class 0 and `26,065` class 1, `25.00%` positive rate) for models sensitive to severe majority dominance, while keeping `X_val` and `X_test` untouched for unbiased evaluation.

![Imbalance Handling](figures/imbalance_handling_train.png)
