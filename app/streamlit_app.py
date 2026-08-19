"""Stage 9: field-officer demo. Simulates a branch-level underwriting tool:
- Login/role screen
- Score a new applicant (intake form) with a plain-language SHAP explanation
- Look up an existing applicant's file and score
- Portfolio dashboard (bad rate by decile, drift status) for a manager view

Run from the repo root: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.inference import FORM_CHOICES, build_scoring_row, load_category_dtypes, load_template
from src.model2a_fused import MODEL_NAME as FUSED_MODEL_NAME
from src.shap_explain import build_explainer, explain_applicant_plain_language

st.set_page_config(page_title="Home Credit Underwriting Console", layout="wide", page_icon="\U0001F4CB")

BAND_COLOR = {"auto-approve": "#2E7D32", "manual-review": "#E67E22", "auto-decline": "#C0392B"}
BAND_LABEL = {"auto-approve": "APPROVE", "manual-review": "MANUAL REVIEW", "auto-decline": "DECLINE"}


@st.cache_resource
def load_model_assets():
    booster = xgb.Booster()
    booster.load_model(str(config.MODELS_DIR / f"{FUSED_MODEL_NAME}.json"))
    meta = joblib.load(config.MODELS_DIR / f"{FUSED_MODEL_NAME}_meta.joblib")
    explainer = build_explainer(booster)
    return booster, meta["features"], explainer


@st.cache_resource
def load_template_row():
    return load_template()


@st.cache_resource
def load_category_dtypes_cached():
    return load_category_dtypes()


@st.cache_data
def load_decile_table():
    return pd.read_csv(config.OUTPUTS_TABLES / "decile_table.csv")


@st.cache_data
def load_policy_summary():
    return pd.read_csv(config.OUTPUTS_TABLES / "policy_band_summary.csv")


@st.cache_data
def load_sample_applicants():
    return pd.read_csv(config.OUTPUTS_TABLES / "demo_sample_applicants.csv")


@st.cache_resource
def load_lookup_population():
    # a ~500-row deployable slice, not the full 307k-row/77MB train_features.parquet -- see
    # src/build_demo_assets.py. Pickle preserves category dtype exactly (see Stage 9 notes on
    # why a parquet round-trip or plain reload breaks XGBoost's categorical splits here).
    return joblib.load(config.DATA_PROCESSED / "demo_lookup_population.pkl")


@st.cache_data
def load_model_comparison():
    return pd.read_csv(config.OUTPUTS_TABLES / "model_comparison.csv")


@st.cache_data
def load_feature_drift():
    real = pd.read_csv(config.OUTPUTS_TABLES / "feature_drift_psi.csv")
    stressed = pd.read_csv(config.OUTPUTS_TABLES / "feature_drift_psi_stressed.csv")
    return real, stressed


def score_row(row: pd.DataFrame, booster, features):
    d = xgb.DMatrix(row[features], enable_categorical=True)
    return float(booster.predict(d)[0])


def band_for_score(score: float, decile_table: pd.DataFrame, policy_summary: pd.DataFrame):
    match = decile_table[(decile_table["score_min"] <= score) & (score <= decile_table["score_max"])]
    if len(match):
        decile = int(match.iloc[0]["decile"])
        band = match.iloc[0]["policy_band"]
    elif score < decile_table["score_min"].min():
        decile, band = 1, "auto-approve"
    else:
        decile, band = 10, "auto-decline"
    band_row = policy_summary[policy_summary["policy_band"] == band].iloc[0]
    return decile, band, band_row


def render_decision_panel(score, decile, band, band_row):
    color = BAND_COLOR[band]
    label = BAND_LABEL[band]
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.markdown(
            f"""<div style="background-color:{color}; color:white; padding:22px; border-radius:10px; text-align:center;">
            <div style="font-size:14px; opacity:0.85;">RECOMMENDED DECISION</div>
            <div style="font-size:32px; font-weight:700;">{label}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.metric("Predicted risk probability", f"{score:.1%}")
        st.metric("Risk decile", f"{decile} / 10", help="1 = safest 10%, 10 = riskiest 10%")
    with c3:
        st.metric("Segment typical bad rate", f"{band_row['bad_rate']:.1%}")
        st.metric("Segment size (of book)", f"{band_row['pct_of_population']:.0%}")


def render_explanation(explainer, features, row):
    result = explain_applicant_plain_language(explainer, features, row, top_n=6)
    st.subheader("Why this score?")
    drivers = sorted(result["top_drivers"], key=lambda d: -abs(d["shap_value"]))
    for d in drivers:
        icon = "\U0001F53A" if d["shap_value"] > 0 else "\U0001F53B"
        text = d["plain_language"]
        st.markdown(f"{icon} {text[0].upper()}{text[1:]}")
    with st.expander("Raw SHAP values (technical view)"):
        st.dataframe(pd.DataFrame(drivers)[["feature", "feature_value", "shap_value"]], hide_index=True)


def login_screen():
    st.markdown("## \U0001F4CB Home Credit Underwriting Console")
    st.caption("Field officer login")
    with st.form("login_form"):
        name = st.text_input("Officer name", placeholder="e.g. Asha Verma")
        branch = st.selectbox("Branch", ["Pune - Kothrud", "Mumbai - Andheri", "Bengaluru - Whitefield",
                                          "Delhi - Rohini", "Chennai - Adyar"])
        role = st.radio("Role", ["Field Officer", "Branch Manager"], horizontal=True)
        submitted = st.form_submit_button("Log In", type="primary")
    if submitted and name.strip():
        st.session_state["logged_in"] = True
        st.session_state["officer_name"] = name.strip()
        st.session_state["branch"] = branch
        st.session_state["role"] = role
        st.rerun()
    elif submitted:
        st.warning("Enter your name to continue.")


def new_applicant_page(booster, features, explainer, template, decile_table, policy_summary):
    st.subheader("Score a New Applicant")
    st.caption(
        "Intake fields a field officer would collect at application. Bureau and prior Home "
        "Credit history are populated automatically from the credit bureau / internal systems "
        "-- toggle them off below to simulate an applicant with no such history (e.g. a "
        "genuinely new-to-credit customer). External credit-bureau scores and other backend "
        "signals not shown on this form are approximated at population-typical values for this "
        "demo -- a production system would pull these live rather than defaulting them."
    )
    category_dtypes = load_category_dtypes_cached()

    with st.form("new_applicant_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Loan request**")
            contract_type = st.selectbox("Contract type", FORM_CHOICES["contract_type"])
            credit_amount = st.number_input("Requested credit amount", min_value=10000, max_value=5000000, value=500000, step=10000)
            annuity = st.number_input("Annuity (installment amount)", min_value=1000, max_value=300000, value=25000, step=1000)
            goods_price = st.number_input("Goods/loan purpose price", min_value=10000, max_value=5000000, value=450000, step=10000)
        with col2:
            st.markdown("**Applicant profile**")
            gender = st.selectbox("Gender", FORM_CHOICES["gender"])
            age_years = st.slider("Age", 18, 75, 35)
            education = st.selectbox("Education", FORM_CHOICES["education"])
            family_status = st.selectbox("Family status", FORM_CHOICES["family_status"])
            children = st.number_input("Number of children", 0, 10, 0)
            family_members = st.number_input("Household size", 1, 15, 2)
        with col3:
            st.markdown("**Income & employment**")
            income = st.number_input("Annual income", min_value=20000, max_value=10000000, value=180000, step=10000)
            income_type = st.selectbox("Income type", FORM_CHOICES["income_type"])
            not_employed = st.checkbox("Not currently employed (pensioner / unemployed)")
            employed_years = st.slider("Years employed", 0, 45, 5, disabled=not_employed)
            occupation_type = st.selectbox("Occupation", FORM_CHOICES["occupation_type"])
            organization_type = st.selectbox("Employer sector", FORM_CHOICES["organization_type"])

        col4, col5, col6 = st.columns(3)
        with col4:
            st.markdown("**Assets & housing**")
            own_car = st.selectbox("Owns a car", FORM_CHOICES["own_car"])
            own_car_age = st.slider("Car age (years)", 0, 40, 5, disabled=(own_car == "N"))
            own_realty = st.selectbox("Owns real estate", FORM_CHOICES["own_realty"])
            housing_type = st.selectbox("Housing type", FORM_CHOICES["housing_type"])
        with col5:
            st.markdown("**Region**")
            region_rating = st.selectbox("Region risk rating (1=best, 3=worst)", [1, 2, 3], index=1)
        with col6:
            st.markdown("**Credit history availability**")
            has_bureau_history = st.checkbox("Has a credit bureau file", value=True)
            has_alt_history = st.checkbox("Has prior Home Credit loan history", value=True)
            st.caption("Uncheck both to simulate a genuinely new-to-credit applicant.")

        submitted = st.form_submit_button("Score Applicant", type="primary")

    if not submitted:
        return

    form = dict(
        contract_type=contract_type, gender=gender, own_car=own_car, own_realty=own_realty,
        children=children, family_members=family_members, income=income, credit_amount=credit_amount,
        annuity=annuity, goods_price=goods_price, education=education, family_status=family_status,
        housing_type=housing_type, income_type=income_type, occupation_type=occupation_type,
        organization_type=organization_type, region_rating=region_rating, age_years=age_years,
        not_currently_employed=not_employed, employed_years=employed_years, own_car_age=own_car_age,
    )
    row = build_scoring_row(template, form, has_bureau_history, has_alt_history, category_dtypes)
    score = score_row(row, booster, features)
    decile, band, band_row = band_for_score(score, decile_table, policy_summary)

    st.divider()
    render_decision_panel(score, decile, band, band_row)
    st.divider()
    render_explanation(explainer, features, row)


def lookup_applicant_page(booster, features, explainer, decile_table, policy_summary):
    st.subheader("Look Up an Existing Applicant")
    st.caption(
        "This demo searches a sample of ~500 real applicant files (a production deployment "
        "would query the full loan management system, not a static sample)."
    )
    samples = load_sample_applicants()
    full_df = load_lookup_population()

    label_map = {
        f"{row.SK_ID_CURR} -- {row.sample_label.replace('_', ' ')}": row.SK_ID_CURR
        for row in samples.itertuples()
    }
    choice = st.selectbox("Select a sample applicant file", list(label_map.keys()))
    sk_id = label_map[choice]

    manual_id = st.number_input("...or enter any SK_ID_CURR directly", min_value=0, value=0, step=1)
    if manual_id and manual_id in full_df[config.ID_COL].values:
        sk_id = manual_id

    row = full_df[full_df[config.ID_COL] == sk_id]
    if row.empty:
        st.error("Applicant ID not in this demo's sample set. Try one of the dropdown options above.")
        return

    st.caption(f"Applicant SK_ID_CURR = {sk_id}")
    score = score_row(row, booster, features)
    decile, band, band_row = band_for_score(score, decile_table, policy_summary)

    st.divider()
    render_decision_panel(score, decile, band, band_row)
    actual = row.iloc[0][config.TARGET_COL]
    st.caption(f"Historical actual outcome (post-hoc, not known at scoring time in a live system): "
               f"{'defaulted / payment difficulty' if actual == 1 else 'repaid without difficulty'}")
    st.divider()
    render_explanation(explainer, features, row)


def dashboard_page():
    st.subheader("Portfolio Dashboard")
    st.caption("Manager view -- champion model performance, bad rate by risk band, and drift status.")

    decile_table = load_decile_table()
    policy_summary = load_policy_summary()

    c1, c2, c3 = st.columns(3)
    c1.metric("Auto-approve bad rate", f"{policy_summary.loc[policy_summary.policy_band=='auto-approve','bad_rate'].iloc[0]:.1%}",
              help="vs. portfolio average")
    c2.metric("Manual-review bad rate", f"{policy_summary.loc[policy_summary.policy_band=='manual-review','bad_rate'].iloc[0]:.1%}")
    c3.metric("Auto-decline bad rate", f"{policy_summary.loc[policy_summary.policy_band=='auto-decline','bad_rate'].iloc[0]:.1%}")

    st.markdown("#### Bad Rate by Score Decile")
    chart_df = decile_table.set_index("decile")[["bad_rate"]]
    st.bar_chart(chart_df, color="#4C72B0")
    st.dataframe(
        decile_table[["decile", "n", "bad_rate", "bad_rate_index_vs_overall", "policy_band"]],
        hide_index=True,
    )

    st.markdown("#### Model Comparison (Champion Candidates)")
    comparison = load_model_comparison()
    test_comparison = comparison[comparison["split"] == "test"].sort_values("gini", ascending=False)
    st.dataframe(test_comparison[["model", "gini", "ks", "bad_rate"]], hide_index=True)

    st.markdown("#### Drift Status")
    real_drift, stressed_drift = load_feature_drift()
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Current monitoring (real OOT proxy)**")
        st.success("Score PSI = 0.0001 -- STABLE. No feature crossed the 0.10 threshold.")
        st.dataframe(real_drift.head(8), hide_index=True)
    with d2:
        st.markdown("**Simulated stress scenario** (illustrative, for monitoring calibration)")
        st.warning("Score PSI = 0.105 -- MODERATE. EXT_SOURCE features individually SIGNIFICANT.")
        st.dataframe(stressed_drift.head(8), hide_index=True)


def main():
    if not st.session_state.get("logged_in"):
        login_screen()
        return

    booster, features, explainer = load_model_assets()
    template = load_template_row()
    decile_table = load_decile_table()
    policy_summary = load_policy_summary()

    with st.sidebar:
        st.markdown(f"**{st.session_state['officer_name']}**")
        st.caption(f"{st.session_state['role']} -- {st.session_state['branch']}")
        st.divider()
        pages = ["Score New Applicant", "Look Up Existing Applicant"]
        if st.session_state["role"] == "Branch Manager":
            pages.append("Portfolio Dashboard")
        page = st.radio("Navigate", pages)
        st.divider()
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()

    st.title("\U0001F4CB Home Credit Underwriting Console")

    if page == "Score New Applicant":
        new_applicant_page(booster, features, explainer, template, decile_table, policy_summary)
    elif page == "Look Up Existing Applicant":
        lookup_applicant_page(booster, features, explainer, decile_table, policy_summary)
    elif page == "Portfolio Dashboard":
        dashboard_page()


if __name__ == "__main__":
    main()
