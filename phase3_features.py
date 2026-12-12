import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder
from sklearn.utils.class_weight import compute_class_weight


def add_domain_features(df):
    out = df.copy()

    safe_income = np.where(out["AMT_INCOME_TOTAL_WINSOR"] > 0, out["AMT_INCOME_TOTAL_WINSOR"], np.nan)
    safe_credit = np.where(out["AMT_CREDIT_WINSOR"] > 0, out["AMT_CREDIT_WINSOR"], np.nan)
    safe_fam = np.where(out["CNT_FAM_MEMBERS"] > 0, out["CNT_FAM_MEMBERS"], np.nan)
    safe_age = np.where(out["AGE_YEARS"] > 0, out["AGE_YEARS"], np.nan)

    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT_WINSOR"] / safe_income
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / safe_income
    out["CREDIT_TERM_RATE"] = out["AMT_ANNUITY"] / safe_credit
    out["GOODS_CREDIT_RATIO"] = out["AMT_GOODS_PRICE"] / safe_credit
    out["INCOME_PER_PERSON"] = out["AMT_INCOME_TOTAL_WINSOR"] / safe_fam
    out["EMPLOYED_TO_AGE_RATIO"] = out["YEARS_EMPLOYED"] / safe_age

    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    out["EXT_SOURCE_MEAN"] = out[ext_cols].mean(axis=1)
    out["EXT_SOURCE_STD"] = out[ext_cols].std(axis=1).fillna(0.0)
    out["EXT_SOURCE_PROD"] = out[ext_cols].fillna(0.5).prod(axis=1)

    doc_cols = [c for c in out.columns if c.startswith("FLAG_DOCUMENT_")]
    out["DOCUMENTS_SUBMITTED_COUNT"] = out[doc_cols].sum(axis=1)

    contact_cols = [
        "FLAG_MOBIL",
        "FLAG_EMP_PHONE",
        "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE",
        "FLAG_PHONE",
        "FLAG_EMAIL",
    ]
    out["CONTACT_REACHABILITY_SCORE"] = out[contact_cols].sum(axis=1)

    enquiry_cols = [c for c in out.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    out["BUREAU_ENQUIRIES_TOTAL"] = out[enquiry_cols].fillna(0.0).sum(axis=1)

    return out


def run_phase3_pipeline(data_dir="data", reports_dir="reports"):
    proc_dir = os.path.join(data_dir, "processed")
    os.makedirs(os.path.join(reports_dir, "figures"), exist_ok=True)

    train_clean = pd.read_csv(os.path.join(proc_dir, "train_cleaned.csv"))
    val_clean = pd.read_csv(os.path.join(proc_dir, "val_cleaned.csv"))
    test_clean = pd.read_csv(os.path.join(proc_dir, "test_cleaned.csv"))

    train_fe = add_domain_features(train_clean)
    val_fe = add_domain_features(val_clean)
    test_fe = add_domain_features(test_clean)

    engineered_cols = [
        "CREDIT_INCOME_RATIO",
        "ANNUITY_INCOME_RATIO",
        "CREDIT_TERM_RATE",
        "GOODS_CREDIT_RATIO",
        "INCOME_PER_PERSON",
        "EMPLOYED_TO_AGE_RATIO",
        "EXT_SOURCE_MEAN",
        "EXT_SOURCE_STD",
        "EXT_SOURCE_PROD",
        "DOCUMENTS_SUBMITTED_COUNT",
        "CONTACT_REACHABILITY_SCORE",
        "BUREAU_ENQUIRIES_TOTAL",
    ]
    eval_rows = []
    for col in engineered_cols:
        s0 = train_fe.loc[train_fe["TARGET"] == 0, col].dropna()
        s1 = train_fe.loc[train_fe["TARGET"] == 1, col].dropna()
        corr = float(train_fe[col].corr(train_fe["TARGET"]))
        u_stat, p_val = mannwhitneyu(s0, s1, alternative="two-sided")
        eval_rows.append(
            {
                "feature": col,
                "median_target_0": round(float(s0.median()), 5),
                "median_target_1": round(float(s1.median()), 5),
                "pearson_r_with_target": round(corr, 5),
                "mannwhitney_p": float(p_val),
            }
        )
    pd.DataFrame(eval_rows).sort_values("mannwhitney_p").to_csv(
        os.path.join(reports_dir, "phase3_engineered_features_eval.csv"), index=False
    )

    ignore_cols = {"TARGET", "SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT"}
    feature_cols = [c for c in train_fe.columns if c not in ignore_cols]
    cat_cols = train_fe[feature_cols].select_dtypes(include=["object", "string", "category"]).columns.tolist()
    low_card_cols = [c for c in cat_cols if train_fe[c].nunique(dropna=True) <= 10]
    high_card_cols = [c for c in cat_cols if train_fe[c].nunique(dropna=True) > 10]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    low_card_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False)),
        ]
    )
    high_card_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("target_enc", TargetEncoder(target_type="binary", smooth="auto", cv=5)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat_low", low_card_pipe, low_card_cols),
            ("cat_high", high_card_pipe, high_card_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    y_train = train_fe["TARGET"].astype("int8").to_numpy()
    y_val = val_fe["TARGET"].astype("int8").to_numpy()
    y_test = test_fe["TARGET"].astype("int8").to_numpy()

    X_train_t = preprocessor.fit_transform(train_fe, y_train).astype("float32")
    X_val_t = preprocessor.transform(val_fe).astype("float32")
    X_test_t = preprocessor.transform(test_fe).astype("float32")

    feature_names = preprocessor.get_feature_names_out().tolist()
    pd.Series(feature_names, name="feature_name").to_csv(
        os.path.join(reports_dir, "phase3_transformed_features.csv"), index=False
    )

    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): round(float(w), 6) for c, w in zip(classes, weights)}

    rng = np.random.default_rng(42)
    idx_neg = np.where(y_train == 0)[0]
    idx_pos = np.where(y_train == 1)[0]
    n_pos_res = int(len(idx_pos) * 1.5)
    n_neg_res = min(int(n_pos_res * 0.75 / 0.25), len(idx_neg))
    sampled_pos = rng.choice(idx_pos, size=n_pos_res, replace=True)
    sampled_neg = rng.choice(idx_neg, size=n_neg_res, replace=False)
    combined_idx = np.concatenate([sampled_neg, sampled_pos])
    rng.shuffle(combined_idx)

    X_train_res = X_train_t[combined_idx]
    y_train_res = y_train[combined_idx]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(2)
    width = 0.34
    neg_counts = [len(idx_neg), int((y_train_res == 0).sum())]
    pos_counts = [len(idx_pos), int((y_train_res == 1).sum())]
    b0 = ax.bar(x - width / 2, neg_counts, width, label="Class 0 (Repaid)", color="#2b5c8f", edgecolor="#222222")
    b1 = ax.bar(x + width / 2, pos_counts, width, label="Class 1 (Default)", color="#d95f02", edgecolor="#222222")
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 2500, f"{int(h):,}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Original Train Split\n(Untouched Base Rate)", "Resampled Train Only\n(Controlled Hybrid)"])
    ax.set_ylabel("Row Count")
    ax.set_ylim(0, max(neg_counts) * 1.15)
    ax.set_title("Supervised Class Imbalance Handling (Strictly Training Split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "figures", "imbalance_handling_train.png"), dpi=150)
    plt.close(fig)

    train_out = pd.DataFrame(X_train_t, columns=feature_names)
    train_out["TARGET"] = y_train
    train_out.to_csv(os.path.join(proc_dir, "train_encoded.csv"), index=False)

    val_out = pd.DataFrame(X_val_t, columns=feature_names)
    val_out["TARGET"] = y_val
    val_out.to_csv(os.path.join(proc_dir, "val_encoded.csv"), index=False)

    test_out = pd.DataFrame(X_test_t, columns=feature_names)
    test_out["TARGET"] = y_test
    test_out.to_csv(os.path.join(proc_dir, "test_encoded.csv"), index=False)

    res_out = pd.DataFrame(X_train_res, columns=feature_names)
    res_out["TARGET"] = y_train_res
    res_out.to_csv(os.path.join(proc_dir, "train_resampled_encoded.csv"), index=False)

    print("Transformed shapes:", X_train_t.shape, X_val_t.shape, X_test_t.shape)
    print("All finite:", np.isfinite(X_train_t).all(), np.isfinite(X_val_t).all(), np.isfinite(X_test_t).all())
    print("Balanced class weights:", class_weight_dict)


if __name__ == "__main__":
    run_phase3_pipeline()
