import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind


def run_phase2_eda(data_dir="data", reports_dir="reports"):
    os.makedirs(os.path.join(reports_dir, "figures"), exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140

    train_df = pd.read_csv(os.path.join(data_dir, "processed", "train_cleaned.csv"))
    target_col = "TARGET"

    counts = train_df[target_col].value_counts().sort_index()
    total = int(counts.sum())
    n_neg = int(counts[0])
    n_pos = int(counts[1])
    p_neg = n_neg / total
    p_pos = n_pos / total
    ratio = n_neg / n_pos

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        ["Repaid on Time (0)", "Payment Difficulty (1)"],
        [n_neg, n_pos],
        color=["#2b5c8f", "#d95f02"],
        width=0.52,
        edgecolor="#222222",
        linewidth=0.8,
    )
    for bar, cnt, prop in zip(bars, [n_neg, n_pos], [p_neg, p_pos]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.015,
            f"{cnt:,}\n({prop * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, n_neg * 1.16)
    ax.set_ylabel("Applicant Count (Training Split)")
    ax.set_title(f"Training Target Class Distribution (Imbalance Ratio {ratio:.2f}:1)")
    ax.annotate(
        f"Majority baseline accuracy = {p_neg * 100:.2f}%\nDefault recall of naive classifier = 0.00%",
        xy=(0.98, 0.88),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "target_imbalance.png"), dpi=150)
    plt.close(fig)

    cont_features = [
        ("EXT_SOURCE_1", "External Risk Score 1"),
        ("EXT_SOURCE_2", "External Risk Score 2"),
        ("EXT_SOURCE_3", "External Risk Score 3"),
        ("AGE_YEARS", "Applicant Age (Years)"),
        ("YEARS_EMPLOYED", "Employment Tenure (Years)"),
        ("AMT_INCOME_TOTAL_LOG1P", "Log1p Winsorized Annual Income"),
        ("AMT_CREDIT_LOG1P", "Log1p Winsorized Credit Amount"),
        ("AMT_ANNUITY", "Loan Annuity Amount"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 14.4))
    axes = axes.reshape(-1)
    for idx, pair in enumerate(cont_features):
        col, label = pair
        ax = axes[idx]
        s0 = train_df.loc[train_df[target_col] == 0, col].dropna()
        s1 = train_df.loc[train_df[target_col] == 1, col].dropna()
        sns.histplot(s0, stat="density", bins=35, color="#2b5c8f", alpha=0.25, kde=True, label=f"TARGET=0 (med={s0.median():.2f})", ax=ax)
        sns.histplot(s1, stat="density", bins=35, color="#d95f02", alpha=0.30, kde=True, label=f"TARGET=1 (med={s1.median():.2f})", ax=ax)
        ax.axvline(s0.median(), color="#1d4066", linestyle="--", linewidth=1.2)
        ax.axvline(s1.median(), color="#a64500", linestyle="--", linewidth=1.2)
        ax.set_title(f"{label} ({col})")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.5, frameon=True)
    fig.suptitle("Continuous Feature Distributions by Repayment Outcome (Training Split)", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "continuous_risk_profiles.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    cat_features = [
        ("NAME_CONTRACT_TYPE", "Contract Type", None),
        ("CODE_GENDER", "Applicant Gender", None),
        ("NAME_INCOME_TYPE", "Income Type", None),
        ("NAME_EDUCATION_TYPE", "Education Level", None),
        ("NAME_FAMILY_STATUS", "Family Status", None),
        ("OCCUPATION_TYPE", "Occupation Type (Top 10)", 10),
        ("ORGANIZATION_TYPE", "Organization Type (Top 12)", 12),
    ]
    overall_rate = float(train_df[target_col].mean() * 100.0)
    fig, axes = plt.subplots(4, 2, figsize=(15, 17.5))
    axes = axes.reshape(-1)
    for idx, item in enumerate(cat_features):
        col, title, top_n = item
        ax = axes[idx]
        temp = train_df[[col, target_col]].copy()
        temp[col] = temp[col].fillna("Missing").astype(str)
        grouped = temp.groupby(col)[target_col].agg(["count", "mean"]).rename(columns={"count": "n", "mean": "default_rate"})
        grouped["default_pct"] = grouped["default_rate"] * 100.0
        if top_n is not None:
            grouped = grouped.sort_values("n", ascending=False).head(top_n)
        grouped = grouped.sort_values("default_pct", ascending=True)
        bars = ax.barh(grouped.index, grouped["default_pct"], color="#3b6e8c", edgecolor="#222222", linewidth=0.6)
        ax.axvline(overall_rate, color="#d95f02", linestyle="--", linewidth=1.3, label=f"Overall Mean ({overall_rate:.2f}%)")
        max_pct = float(grouped["default_pct"].max())
        ax.set_xlim(0, max_pct * 1.38)
        for bar_idx in range(len(bars)):
            bar = bars[bar_idx]
            row = grouped.iloc[bar_idx]
            ax.text(
                bar.get_width() + max_pct * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{row['default_pct']:.2f}% (n={int(row['n']):,})",
                va="center",
                ha="left",
                fontsize=8.2,
            )
        ax.set_title(f"Default Rate & Sample Count: {title}")
        ax.set_xlabel("Default Rate (%)")
        ax.legend(fontsize=8, loc="lower right")
    axes[7].set_visible(False)
    fig.suptitle("Categorical Risk Profiling Across Applicant Segments (Training Split)", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "categorical_default_rates.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    test_cols = [
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "AGE_YEARS",
        "YEARS_EMPLOYED",
        "DAYS_ID_PUBLISH_POS",
        "DAYS_REGISTRATION_POS",
        "DAYS_LAST_PHONE_CHANGE_POS",
        "AMT_INCOME_TOTAL_WINSOR",
        "AMT_CREDIT_WINSOR",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "REGION_RATING_CLIENT_W_CITY",
        "DAYS_EMPLOYED_ANOM",
    ]
    cont_rows = []
    for col in test_cols:
        s0 = train_df.loc[train_df[target_col] == 0, col].dropna()
        s1 = train_df.loc[train_df[target_col] == 1, col].dropna()
        u_stat, mw_p = mannwhitneyu(s0, s1, alternative="two-sided")
        t_stat, t_p = ttest_ind(s0, s1, equal_var=False)
        rank_biserial = 1.0 - (2.0 * u_stat) / (len(s0) * len(s1))
        cont_rows.append(
            {
                "feature": col,
                "median_target_0": round(float(s0.median()), 4),
                "median_target_1": round(float(s1.median()), 4),
                "mean_target_0": round(float(s0.mean()), 4),
                "mean_target_1": round(float(s1.mean()), 4),
                "mannwhitney_p": float(mw_p),
                "welch_t_p": float(t_p),
                "rank_biserial_r": round(float(rank_biserial), 4),
            }
        )
    pd.DataFrame(cont_rows).sort_values("mannwhitney_p").to_csv(
        os.path.join(reports_dir, "phase2_continuous_tests.csv"), index=False
    )

    cat_rows = []
    for col in train_df.select_dtypes(include=["object", "string", "category"]).columns:
        series = train_df[col].fillna("Missing").astype(str)
        ct = pd.crosstab(series, train_df[target_col])
        chi2_val, p_val, dof, expected = chi2_contingency(ct)
        cramers_v = np.sqrt(chi2_val / (ct.values.sum() * (min(ct.shape) - 1)))
        cat_rows.append(
            {
                "feature": col,
                "categories": int(ct.shape[0]),
                "chi2_statistic": round(float(chi2_val), 2),
                "dof": int(dof),
                "p_value": float(p_val),
                "cramers_v": round(float(cramers_v), 4),
            }
        )
    pd.DataFrame(cat_rows).sort_values("cramers_v", ascending=False).to_csv(
        os.path.join(reports_dir, "phase2_categorical_tests.csv"), index=False
    )

    numeric_df = train_df.select_dtypes(include=[np.number]).drop(columns=["SK_ID_CURR"], errors="ignore")
    target_corrs = numeric_df.corr()[target_col].drop(labels=[target_col]).dropna()
    top_pos = target_corrs.sort_values(ascending=False).head(12)
    top_neg = target_corrs.sort_values(ascending=True).head(12)

    rank_df = pd.concat(
        [
            top_pos.rename("pearson_r").to_frame().assign(direction="Positive"),
            top_neg.rename("pearson_r").to_frame().assign(direction="Negative"),
        ]
    ).reset_index().rename(columns={"index": "feature"})
    rank_df.to_csv(os.path.join(reports_dir, "phase2_target_correlations.csv"), index=False)

    combined = pd.concat([top_neg.iloc[::-1], top_pos]).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    bar_colors = ["#2b5c8f" if v < 0 else "#d95f02" for v in combined.values]
    ax.barh(combined.index, combined.values, color=bar_colors, edgecolor="#222222", linewidth=0.5)
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_xlabel("Pearson Correlation with TARGET")
    ax.set_title("Top Negative and Positive Linear Correlations with Default (Training Split)")
    for idx, val in enumerate(combined.values):
        offset = 0.003 if val >= 0 else -0.003
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8)
    ax.set_xlim(combined.min() - 0.035, combined.max() + 0.035)
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "target_correlation_ranking.png"), dpi=150)
    plt.close(fig)

    selected = list(top_neg.head(8).index) + list(top_pos.head(8).index)
    for extra in ["AMT_CREDIT_WINSOR", "AMT_GOODS_PRICE", "AMT_ANNUITY", "AMT_INCOME_TOTAL_WINSOR"]:
        if extra in numeric_df.columns and extra not in selected:
            selected.append(extra)
    selected.append(target_col)

    corr_matrix = numeric_df[selected].corr()
    fig, ax = plt.subplots(figsize=(14, 11.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Top Risk Predictors and Financial Amounts", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    base_num_cols = [c for c in numeric_df.columns if not c.endswith("_MISSING") and c != target_col]
    full_corr = numeric_df[base_num_cols].corr().abs()
    upper = full_corr.where(np.triu(np.ones(full_corr.shape), k=1).astype(bool))
    collinear_rows = []
    for col in upper.columns:
        high = upper[col][upper[col] >= 0.85]
        for row_name, val in high.items():
            collinear_rows.append(
                {
                    "feature_a": row_name,
                    "feature_b": col,
                    "abs_pearson_r": round(float(val), 4),
                }
            )
    pd.DataFrame(collinear_rows).sort_values("abs_pearson_r", ascending=False).to_csv(
        os.path.join(reports_dir, "phase2_collinear_pairs.csv"), index=False
    )
    print("Phase 2 EDA complete. Collinear pairs >= 0.85:", len(collinear_rows))


if __name__ == "__main__":
    run_phase2_eda()
