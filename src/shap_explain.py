"""Stage 4: SHAP explainability for Model 2a (fused XGBoost) — global + local, plus a plain-
language translator for the Streamlit field-officer demo (Stage 9 will import
`explain_applicant_plain_language` directly).

Run: python -m src.shap_explain
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from . import config
from .model2a_fused import MODEL_NAME as FUSED_MODEL_NAME
from .split import create_or_load_split

SAMPLE_SIZE = 5000


def load_model_and_data():
    booster = xgb.Booster()
    booster.load_model(str(config.MODELS_DIR / f"{FUSED_MODEL_NAME}.json"))
    meta = joblib.load(config.MODELS_DIR / f"{FUSED_MODEL_NAME}_meta.joblib")
    features = meta["features"]

    df = pd.read_parquet(config.DATA_PROCESSED / "train_features.parquet")
    split = create_or_load_split()
    df = df.merge(split, on=config.ID_COL)
    for c in features:
        if df[c].dtype == "object" or str(df[c].dtype) == "str":
            df[c] = df[c].astype("category")
    return booster, features, df


def build_explainer(booster):
    explainer = shap.TreeExplainer(booster)
    # our booster was trained with pandas category dtype columns (enable_categorical=True at
    # training time) -- shap's internal xgboost.DMatrix(X, **dmatrix_props) call needs the same
    # flag or it rejects category dtype columns outright.
    explainer.model._xgb_dmatrix_props = {"enable_categorical": True}
    return explainer


def compute_global_shap(explainer, df, features, sample_size=SAMPLE_SIZE, seed=config.RANDOM_STATE):
    test_df = df[df["split"] == "test"]
    sample = test_df.sample(n=min(sample_size, len(test_df)), random_state=seed)
    X = sample[features]
    shap_values = explainer(X)
    return X, shap_values, sample


def plain_language_reason(feature: str, shap_value: float, feature_value) -> str:
    """Translate one (feature, shap_value) pair into a short plain-language phrase."""
    direction = "increased" if shap_value > 0 else "decreased"
    templates = {
        "EXT_SOURCE_1": "external credit score #1", "EXT_SOURCE_2": "external credit score #2",
        "EXT_SOURCE_3": "external credit score #3", "EXT_SOURCE_MEAN": "average external credit score",
        "EMPLOYED_YEARS": "years employed", "AGE_YEARS": "applicant age",
        "BUREAU_DEBT_TO_CREDIT_RATIO_MEAN": "bureau debt-to-credit utilization",
        "BUREAU_AMT_CREDIT_DEBT_TO_SUM_RATIO": "overall bureau debt ratio",
        "BUREAU_ACTIVE_RATIO": "share of bureau credit lines still active",
        "ANNUITY_TO_CREDIT_RATIO": "loan annuity relative to credit amount",
        "INCOME_TO_ANNUITY_RATIO": "income relative to loan payment",
        "PREV_REFUSED_RATIO": "past loan application refusal rate",
        "PREV_APPROVED_RATIO": "past loan application approval rate",
        "INSTAL_LATE_RATIO": "history of late installment payments",
        "INSTAL_PAYMENT_RATIO_MEAN": "installment payment completeness history",
        "CC_UTILIZATION_MEAN": "credit card utilization history",
        "POS_DPD_MONTH_RATIO": "history of missed POS/cash loan payments",
        "THIN_FILE_FLAG": "having no bureau credit history",
        "AMT_CREDIT": "requested credit amount",
        "AMT_GOODS_PRICE": "price of goods being financed",
        "CREDIT_TO_GOODS_RATIO": "loan amount relative to goods price",
        "REGION_RATING_CLIENT": "regional risk rating",
    }
    label = templates.get(feature, feature.replace("_", " ").lower())
    return f"{label} {direction} predicted risk (value: {feature_value})"


def explain_applicant_plain_language(explainer, features, applicant_df: pd.DataFrame, top_n: int = 5) -> dict:
    """Used by the Stage 9 Streamlit app. `applicant_df` must be a ONE-ROW DataFrame with the
    same dtypes as the training data (numeric columns numeric, categoricals dtype 'category') --
    a plain Series loses per-column dtype, which breaks XGBoost's categorical split lookup.
    Returns top drivers in plain language + raw SHAP values."""
    X = applicant_df[features]
    sv = explainer(X)
    values = sv.values[0]
    base_value = sv.base_values[0]

    order = np.argsort(-np.abs(values))[:top_n]
    top_drivers = [
        {
            "feature": features[i],
            "shap_value": float(values[i]),
            "feature_value": X.iloc[0, i],
            "plain_language": plain_language_reason(features[i], values[i], X.iloc[0, i]),
        }
        for i in order
    ]
    return {"base_value": float(base_value), "shap_values": values, "top_drivers": top_drivers, "X": X}


def main():
    booster, features, df = load_model_and_data()
    explainer = build_explainer(booster)

    print(f"Computing SHAP values on {SAMPLE_SIZE} test-split rows...")
    X, shap_values, sample = compute_global_shap(explainer, df, features)

    # --- global summary plot (beeswarm) ---
    fig = plt.figure(figsize=(9, 10))
    shap.summary_plot(shap_values, X, show=False, max_display=25)
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "shap_global_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {config.OUTPUTS_PLOTS / 'shap_global_summary.png'}")

    # --- global bar plot (mean |SHAP|) ---
    fig = plt.figure(figsize=(8, 9))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=25)
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "shap_global_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {config.OUTPUTS_PLOTS / 'shap_global_importance_bar.png'}")

    # --- save mean |SHAP| table, tagged with bureau/alternative/core bucket ---
    manifest = pd.read_csv(config.OUTPUTS_TABLES / "feature_manifest.csv").set_index("feature")
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    shap_importance = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs_shap}).sort_values(
        "mean_abs_shap", ascending=False
    )
    shap_importance["bucket"] = shap_importance["feature"].map(manifest["bucket"]).fillna("core")
    shap_importance.to_csv(config.OUTPUTS_TABLES / "shap_feature_importance.csv", index=False)
    print(f"Saved {config.OUTPUTS_TABLES / 'shap_feature_importance.csv'}")
    print(shap_importance.head(20).to_string(index=False))

    # --- local explanations: 4 representative applicants ---
    test_df = df[df["split"] == "test"].copy()
    test_scores = pd.read_parquet(config.DATA_PROCESSED / f"scores_{FUSED_MODEL_NAME}.parquet")
    test_scores = test_scores[test_scores["split"] == "test"].set_index(config.ID_COL)["score"]
    test_df = test_df.set_index(config.ID_COL)
    test_df["score"] = test_scores

    examples = {}
    thin_low = test_df[(test_df["THIN_FILE_FLAG"] == 1)].nsmallest(1, "score")
    thin_high = test_df[(test_df["THIN_FILE_FLAG"] == 1)].nlargest(1, "score")
    full_low = test_df[(test_df["THIN_FILE_FLAG"] == 0)].nsmallest(1, "score")
    full_high = test_df[(test_df["THIN_FILE_FLAG"] == 0)].nlargest(1, "score")
    examples["thin_file_low_risk"] = thin_low
    examples["thin_file_high_risk"] = thin_high
    examples["full_bureau_low_risk"] = full_low
    examples["full_bureau_high_risk"] = full_high

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (name, row_df) in zip(axes.flat, examples.items()):
        row = row_df.iloc[0]
        result = explain_applicant_plain_language(explainer, features, row_df, top_n=8)
        drivers = sorted(result["top_drivers"], key=lambda d: d["shap_value"])
        labels = [f"{d['feature']}\n(={d['feature_value']})" for d in drivers]
        vals = [d["shap_value"] for d in drivers]
        colors = ["#C44E52" if v > 0 else "#4C72B0" for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.set_title(f"{name}\nSK_ID_CURR={row_df.index[0]}, score={row['score']:.3f}, TARGET={row[config.TARGET_COL]}",
                     fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    fig.savefig(config.OUTPUTS_PLOTS / "shap_local_examples.png", dpi=150, bbox_inches="tight")
    print(f"Saved {config.OUTPUTS_PLOTS / 'shap_local_examples.png'}")

    return shap_importance


if __name__ == "__main__":
    main()
