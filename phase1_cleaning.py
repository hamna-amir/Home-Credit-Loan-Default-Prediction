import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split


def fix_anomalies_and_scales(df):
    cleaned = df.copy()
    cleaned["DAYS_EMPLOYED_ANOM"] = (cleaned["DAYS_EMPLOYED"] == 365243).astype("int8")
    cleaned.loc[cleaned["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    cleaned["AGE_YEARS"] = -cleaned["DAYS_BIRTH"] / 365.25
    cleaned["YEARS_EMPLOYED"] = -cleaned["DAYS_EMPLOYED"] / 365.25
    cleaned["DAYS_ID_PUBLISH_POS"] = -cleaned["DAYS_ID_PUBLISH"]
    cleaned["DAYS_REGISTRATION_POS"] = -cleaned["DAYS_REGISTRATION"]
    cleaned["DAYS_LAST_PHONE_CHANGE_POS"] = -cleaned["DAYS_LAST_PHONE_CHANGE"]

    old_days_cols = [
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_ID_PUBLISH",
        "DAYS_REGISTRATION",
        "DAYS_LAST_PHONE_CHANGE",
    ]
    cleaned = cleaned.drop(columns=[col for col in old_days_cols if col in cleaned.columns])

    if "CODE_GENDER" in cleaned.columns:
        cleaned.loc[cleaned["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan
    if "NAME_FAMILY_STATUS" in cleaned.columns:
        cleaned.loc[cleaned["NAME_FAMILY_STATUS"] == "Unknown", "NAME_FAMILY_STATUS"] = np.nan

    return cleaned


def build_missing_taxonomy(df, target_col="TARGET"):
    housing_prefixes = (
        "APARTMENTS_",
        "BASEMENTAREA_",
        "YEARS_BEGINEXPLUATATION_",
        "YEARS_BUILD_",
        "COMMONAREA_",
        "ELEVATORS_",
        "ENTRANCES_",
        "FLOORSMAX_",
        "FLOORSMIN_",
        "LANDAREA_",
        "LIVINGAPARTMENTS_",
        "LIVINGAREA_",
        "NONLIVINGAPARTMENTS_",
        "NONLIVINGAREA_",
        "FONDKAPREMONT_",
        "HOUSETYPE_",
        "TOTALAREA_",
        "WALLSMATERIAL_",
        "EMERGENCYSTATE_",
    )
    records = []
    total_rows = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        missing_cnt = int(df[col].isna().sum())
        if missing_cnt == 0:
            continue
        missing_pct = missing_cnt / total_rows * 100.0
        p_val = np.nan
        if target_col in df.columns:
            miss_flag = df[col].isna().astype(int)
            ct = pd.crosstab(miss_flag, df[target_col])
            if ct.shape == (2, 2):
                chi2_stat, p_val, dof, expected = chi2_contingency(ct)

        if col == "OWN_CAR_AGE":
            mechanism = "Structural Null"
            reason = "Undefined when FLAG_OWN_CAR == N"
        elif col == "YEARS_EMPLOYED":
            mechanism = "Structural Null"
            reason = "Sentinel 365243 replaced for pensioners and unemployed"
        elif col.startswith(housing_prefixes):
            mechanism = "Structural Null"
            reason = "Apartment or building attributes missing for non-apartment residences"
        elif col.startswith("AMT_REQ_CREDIT_BUREAU_"):
            mechanism = "Structural Null"
            reason = "Applicant has no recorded credit bureau enquiry block"
        elif col == "OCCUPATION_TYPE":
            mechanism = "MAR"
            reason = "Missing predominantly for Pensioner and Unemployed income groups"
        elif pd.notna(p_val) and p_val < 0.05 and missing_pct >= 0.5:
            mechanism = "MAR"
            reason = "Missingness rate varies significantly with default outcome"
        else:
            mechanism = "MCAR"
            reason = "Low-frequency random omission with no systematic mechanism"

        records.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": missing_cnt,
                "missing_pct": round(missing_pct, 4),
                "taxonomy": mechanism,
                "chi2_p_vs_target": round(float(p_val), 6) if pd.notna(p_val) else np.nan,
                "rationale": reason,
            }
        )

    return pd.DataFrame(records).sort_values("missing_pct", ascending=False).reset_index(drop=True)


def run_phase1_cleaning(data_dir="data", reports_dir="reports"):
    os.makedirs(os.path.join(data_dir, "processed"), exist_ok=True)
    os.makedirs(os.path.join(reports_dir, "figures"), exist_ok=True)

    raw_train = pd.read_csv(os.path.join(data_dir, "application_train.csv"))
    raw_test = pd.read_csv(os.path.join(data_dir, "application_test.csv"))
    col_desc = pd.read_csv(os.path.join(data_dir, "HomeCredit_columns_description.csv"), encoding="latin1")

    print("application_train shape:", raw_train.shape)
    print("application_test shape:", raw_test.shape)
    print("columns description shape:", col_desc.shape)
    print("Duplicate SK_ID_CURR in train:", raw_train["SK_ID_CURR"].duplicated().sum())

    rare_rows = []
    for col in raw_train.select_dtypes(include=["object", "string", "category"]).columns:
        counts = raw_train[col].value_counts(dropna=False)
        rare = counts[counts < 25]
        for val, cnt in rare.items():
            rare_rows.append(
                {
                    "column": col,
                    "value": str(val),
                    "count": int(cnt),
                    "pct": round(float(cnt) / len(raw_train) * 100.0, 5),
                }
            )
    pd.DataFrame(rare_rows).to_csv(os.path.join(reports_dir, "phase1_rare_categories.csv"), index=False)

    fixed_train = fix_anomalies_and_scales(raw_train)
    fixed_test = fix_anomalies_and_scales(raw_test)

    taxonomy_df = build_missing_taxonomy(fixed_train)
    taxonomy_df.to_csv(os.path.join(reports_dir, "phase1_missingness_taxonomy.csv"), index=False)

    top_miss = taxonomy_df.head(25).iloc[::-1]
    palette = {"Structural Null": "#2b5c8f", "MAR": "#d95f02", "MCAR": "#1b9e77"}
    bar_colors = [palette.get(m, "#7570b3") for m in top_miss["taxonomy"]]
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.barh(top_miss["column"], top_miss["missing_pct"], color=bar_colors, edgecolor="#222222", linewidth=0.5)
    ax.axvline(60.0, color="#b2182b", linestyle="--", linewidth=1.4, label="Drop Threshold (60%)")
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_title("Top 25 Columns by Missingness Percentage and Mechanism Taxonomy")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "missingness_taxonomy.png"), dpi=150)
    plt.close(fig)

    train_split, temp_split = train_test_split(
        fixed_train,
        test_size=0.30,
        stratify=fixed_train["TARGET"],
        random_state=42,
    )
    val_split, test_split = train_test_split(
        temp_split,
        test_size=0.50,
        stratify=temp_split["TARGET"],
        random_state=42,
    )
    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)
    test_split = test_split.reset_index(drop=True)

    outlier_rows = []
    for col in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
        vals = train_split[col].dropna()
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        outlier_cnt = int(((vals < low_fence) | (vals > high_fence)).sum())
        outlier_rows.append(
            {
                "column": col,
                "min": float(vals.min()),
                "q1": q1,
                "median": float(vals.median()),
                "q3": q3,
                "max": float(vals.max()),
                "iqr_upper_fence": high_fence,
                "iqr_outlier_count": outlier_cnt,
                "iqr_outlier_pct": round(outlier_cnt / len(vals) * 100.0, 3),
                "p01_cap": float(vals.quantile(0.01)),
                "p99_cap": float(vals.quantile(0.99)),
            }
        )
    pd.DataFrame(outlier_rows).to_csv(os.path.join(reports_dir, "phase1_outlier_summary.csv"), index=False)

    miss_pct = train_split.isna().mean() * 100.0
    drop_cols = sorted(
        [
            col
            for col, pct in miss_pct.items()
            if pct > 60.0 and col not in ("TARGET", "SK_ID_CURR")
        ]
    )
    flag_cols = sorted(
        [
            col
            for col in train_split.columns
            if col not in drop_cols
            and col not in ("TARGET", "SK_ID_CURR", "YEARS_EMPLOYED")
            and miss_pct[col] >= 0.5
        ]
    )
    winsor_bounds = {}
    for col in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
        winsor_bounds[col] = (
            float(train_split[col].quantile(0.01)),
            float(train_split[col].quantile(0.99)),
        )

    cleaned_splits = []
    for split_df in [train_split, val_split, test_split, fixed_test]:
        out = split_df.copy()
        for col in flag_cols:
            if col in out.columns:
                out[col + "_MISSING"] = out[col].isna().astype("int8")
        out = out.drop(columns=[col for col in drop_cols if col in out.columns])
        for col, bounds in winsor_bounds.items():
            clipped = out[col].clip(lower=bounds[0], upper=bounds[1])
            out[col + "_WINSOR"] = clipped
            out[col + "_LOG1P"] = np.log1p(np.maximum(clipped, 0.0))
        cleaned_splits.append(out)

    train_clean, val_clean, test_clean, kaggle_clean = cleaned_splits

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    plot_pairs = [
        ("AMT_INCOME_TOTAL", "Raw Annual Income (Extreme Skew)", axes[0, 0]),
        ("AMT_INCOME_TOTAL_LOG1P", "Winsorized + Log1p Annual Income", axes[0, 1]),
        ("AMT_CREDIT", "Raw Credit Amount", axes[1, 0]),
        ("AMT_CREDIT_LOG1P", "Winsorized + Log1p Credit Amount", axes[1, 1]),
    ]
    for col, title, ax in plot_pairs:
        ax.hist(train_clean[col].dropna(), bins=45, color="#3b6e8c", edgecolor="#222222", linewidth=0.4)
        ax.set_title(title)
        ax.set_ylabel("Applicant Count")
        ax.set_xlabel(col)
    fig.suptitle("Outlier Remediation via Percentile Winsorization and Log1p Transform", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "outlier_remediation.png"), dpi=150)
    plt.close(fig)

    train_clean.to_csv(os.path.join(data_dir, "processed", "train_cleaned.csv"), index=False)
    val_clean.to_csv(os.path.join(data_dir, "processed", "val_cleaned.csv"), index=False)
    test_clean.to_csv(os.path.join(data_dir, "processed", "test_cleaned.csv"), index=False)
    kaggle_clean.to_csv(os.path.join(data_dir, "processed", "kaggle_test_cleaned.csv"), index=False)

    print("Dropped columns (>60% missing):", len(drop_cols))
    print("Missingness indicator flags:", len(flag_cols))
    print("Saved cleaned splits:", train_clean.shape, val_clean.shape, test_clean.shape)


if __name__ == "__main__":
    run_phase1_cleaning()
