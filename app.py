"""Heart Disease Prediction — Interactive Streamlit Web Application.

Built from https://github.com/Meghana0014/heart_disease_prediction
Loads the trained ANN (heart_disease_ann.keras) alongside Logistic Regression and SVM
models trained on the exact UCI Heart Disease (ID: 45) preprocessing pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import (
    CA_OPTIONS,
    CP_OPTIONS,
    EXANG_OPTIONS,
    FBS_OPTIONS,
    FEATURE_DESCRIPTIONS,
    PRESETS,
    RESTECG_OPTIONS,
    RESULTS_DIR,
    SEX_OPTIONS,
    SLOPE_OPTIONS,
    THAL_OPTIONS,
    load_benchmark_csvs,
    load_bundle,
    predict_patient,
    risk_band,
)

# ---------------------------------------------------------------------------
# Page config & refined custom styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction | ANN & ML Comparison",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #0F766E 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.95rem;
        font-weight: 700;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: rgba(241, 245, 249, 0.92);
        font-size: 0.98rem;
        margin: 0;
        max-width: 780px;
    }
    .hero-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #F8FAFC;
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .disclaimer-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: #78350F;
        margin-bottom: 1.25rem;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .metric-card-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .metric-card-value {
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.15;
        margin-bottom: 0.35rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.5rem 1.1rem;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F766E !important;
        border-color: #0F766E !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ANN, Logistic Regression, and SVM models...")
def get_bundle():
    return load_bundle()


@st.cache_data
def get_benchmarks():
    return load_benchmark_csvs()


def init_form_state() -> None:
    defaults = PRESETS["Borderline / Mixed Profile"]
    for key, value in defaults.items():
        if f"input_{key}" not in st.session_state:
            st.session_state[f"input_{key}"] = value
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = "Borderline / Mixed Profile"


def apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[f"input_{key}"] = value
    st.session_state["active_preset"] = preset_name


def make_gauge_figure(probability: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34, "color": "#0F172A"}},
            title={"text": "ANN Estimated Probability", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#CCFBF1"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FFE4E6"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.78,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif"},
    )
    return fig


def render_sidebar(bundle: dict) -> None:
    summary = bundle["summary"]
    ds = summary["dataset"]

    with st.sidebar:
        st.markdown("### 🫀 Project Snapshot")
        st.caption(
            "Interactive deployment of the **Heart Disease Prediction Using ANN** study "
            "(UCI Cleveland Heart Disease dataset, ID 45)."
        )

        col1, col2 = st.columns(2)
        col1.metric("Records", ds["n_records"])
        col2.metric("Features", f"{ds['n_raw_features']} → {ds['n_processed_features']}")

        st.divider()
        st.markdown("#### Quick-Fill Patient Profiles")
        st.caption("Load sample clinical profiles to explore how all three models respond.")
        for preset_name in PRESETS:
            is_active = st.session_state.get("active_preset") == preset_name
            st.button(
                f"{'✓ ' if is_active else ''}{preset_name}",
                key=f"btn_preset_{preset_name}",
                width="stretch",
                on_click=apply_preset,
                args=(preset_name,),
            )

        st.divider()
        st.markdown("#### Loaded Models")
        st.markdown(
            "- **ANN** (`heart_disease_ann.keras`)\n"
            "  28 → 16 ReLU → 8 ReLU → 1 Sigmoid\n"
            "- **Logistic Regression** (`max_iter=1000`)\n"
            "- **SVM** (RBF kernel, `C=1.0`)"
        )

        st.divider()
        st.markdown(
            "**Source Repo:** [Meghana0014/heart_disease_prediction]"
            "(https://github.com/Meghana0014/heart_disease_prediction)"
        )
        st.caption("Educational & research use only — not a medical device.")


def render_prediction_tab(bundle: dict) -> None:
    st.markdown("#### Patient Clinical Attributes")
    st.caption(
        "Adjust the 13 input features below (matching the UCI Heart Disease schema). "
        "Predictions update live across the ANN, Logistic Regression, and SVM classifiers."
    )

    col_a, col_b, col_c = st.columns(3, gap="large")

    with col_a:
        st.markdown("**1. Patient Profile**")
        age = st.slider(
            "Age (years)",
            min_value=20,
            max_value=90,
            key="input_age",
            help=FEATURE_DESCRIPTIONS["age"],
        )
        sex = st.selectbox(
            "Biological Sex",
            options=list(SEX_OPTIONS.keys()),
            format_func=lambda v: SEX_OPTIONS[v],
            key="input_sex",
            help=FEATURE_DESCRIPTIONS["sex"],
        )
        cp = st.selectbox(
            "Chest Pain Type (`cp`)",
            options=list(CP_OPTIONS.keys()),
            format_func=lambda v: CP_OPTIONS[v],
            key="input_cp",
            help=FEATURE_DESCRIPTIONS["cp"],
        )
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=220,
            step=1,
            key="input_trestbps",
            help=FEATURE_DESCRIPTIONS["trestbps"],
        )
        chol = st.number_input(
            "Serum Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            step=1,
            key="input_chol",
            help=FEATURE_DESCRIPTIONS["chol"],
        )

    with col_b:
        st.markdown("**2. Exercise & ECG Findings**")
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            options=list(FBS_OPTIONS.keys()),
            format_func=lambda v: FBS_OPTIONS[v],
            key="input_fbs",
            help=FEATURE_DESCRIPTIONS["fbs"],
        )
        restecg = st.selectbox(
            "Resting ECG (`restecg`)",
            options=list(RESTECG_OPTIONS.keys()),
            format_func=lambda v: RESTECG_OPTIONS[v],
            key="input_restecg",
            help=FEATURE_DESCRIPTIONS["restecg"],
        )
        thalach = st.slider(
            "Max Heart Rate Achieved (bpm)",
            min_value=60,
            max_value=220,
            key="input_thalach",
            help=FEATURE_DESCRIPTIONS["thalach"],
        )
        exang = st.selectbox(
            "Exercise-Induced Angina (`exang`)",
            options=list(EXANG_OPTIONS.keys()),
            format_func=lambda v: EXANG_OPTIONS[v],
            key="input_exang",
            help=FEATURE_DESCRIPTIONS["exang"],
        )
        oldpeak = st.number_input(
            "ST Depression (`oldpeak`)",
            min_value=0.0,
            max_value=6.5,
            step=0.1,
            format="%.1f",
            key="input_oldpeak",
            help=FEATURE_DESCRIPTIONS["oldpeak"],
        )

    with col_c:
        st.markdown("**3. Stress & Imaging Metrics**")
        slope = st.selectbox(
            "Peak Exercise ST Slope (`slope`)",
            options=list(SLOPE_OPTIONS.keys()),
            format_func=lambda v: SLOPE_OPTIONS[v],
            key="input_slope",
            help=FEATURE_DESCRIPTIONS["slope"],
        )
        ca = st.selectbox(
            "Major Vessels Colored (`ca`)",
            options=list(CA_OPTIONS.keys()),
            format_func=lambda v: CA_OPTIONS[v],
            key="input_ca",
            help=FEATURE_DESCRIPTIONS["ca"],
        )
        thal = st.selectbox(
            "Thalassemia Result (`thal`)",
            options=list(THAL_OPTIONS.keys()),
            format_func=lambda v: THAL_OPTIONS[v],
            key="input_thal",
            help=FEATURE_DESCRIPTIONS["thal"],
        )

        st.info(
            "Tip: Use the **Quick-Fill Patient Profiles** in the sidebar to compare "
            "low-risk, borderline, and high-risk examples instantaneously."
        )

    patient_data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }

    result = predict_patient(bundle, patient_data)
    models = result["models"]
    ann_out = models["ANN"]
    band_label, band_color = risk_band(ann_out["probability"])
    consensus_pos = result["consensus_positive"]

    st.divider()
    st.markdown("### Live Prediction Results")

    top_left, top_right = st.columns([1.15, 1.85], gap="large")

    with top_left:
        st.plotly_chart(make_gauge_figure(ann_out["probability"], band_color), width="stretch")
        bg_soft = (
            "#CCFBF1" if band_color == "#0F766E" else ("#FEF3C7" if band_color == "#D97706" else "#FFE4E6")
        )
        st.markdown(
            f"""
            <div style="text-align:center; margin-top:-0.5rem;">
                <span class="status-badge" style="background:{bg_soft}; color:{band_color};">
                    {band_label}
                </span>
                <div style="font-size:0.9rem; color:#475569;">
                    Decision threshold: <strong>50.0%</strong> &nbsp;|&nbsp;
                    Model consensus: <strong>{consensus_pos}/3 positive</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_right:
        st.markdown("#### Side-by-Side Model Comparison")
        m_cols = st.columns(3, gap="medium")
        model_notes = {
            "ANN": "90.16% split · 83.48% 5-fold CV",
            "Logistic Regression": "88.52% split · 85.47% 5-fold CV",
            "SVM": "88.52% split · 84.48% 5-fold CV",
        }

        for col, (model_name, output) in zip(m_cols, models.items()):
            prob = output["probability"]
            m_band, m_color = risk_band(prob)
            m_bg = (
                "#CCFBF1" if m_color == "#0F766E" else ("#FEF3C7" if m_color == "#D97706" else "#FFE4E6")
            )
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-card-title">{model_name}</div>
                        <div class="metric-card-value" style="color:{m_color};">{prob * 100:.1f}%</div>
                        <span class="status-badge" style="background:{m_bg}; color:{m_color};">
                            {output['label']}
                        </span>
                        <div style="font-size:0.78rem; color:#64748B; margin-top:0.3rem;">
                            {model_notes[model_name]}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("")
        if consensus_pos == 3:
            st.warning(
                "**All 3 models** predict class 1 (Heart Disease Likely) for this profile. "
                "Remember: this is an educational model trained on 303 records and is not a diagnosis."
            )
        elif consensus_pos == 0:
            st.success(
                "**All 3 models** predict class 0 (No Heart Disease Likely) for this profile."
            )
        else:
            st.info(
                f"**Mixed model consensus ({consensus_pos}/3 positive):** Models disagree on this "
                "borderline case—highlighting why cross-validation and uncertainty matter."
            )

    st.markdown("")
    lower_left, lower_right = st.columns([1.35, 1], gap="large")

    with lower_left:
        st.markdown("#### Feature Contributions (Linear Proxy)")
        st.caption(
            "Top log-odds contributions from **Logistic Regression** for this patient input "
            "(positive pushes toward class 1, negative toward class 0). "
            "Provided for transparency — not clinical causality."
        )
        contrib_df = result["contributions"].head(10).sort_values("Contribution")
        if not contrib_df.empty:
            fig_c = px.bar(
                contrib_df,
                x="Contribution",
                y="Feature",
                orientation="h",
                color="Direction",
                color_discrete_map={
                    "Increases Risk": "#BE123C",
                    "Decreases Risk": "#0F766E",
                },
                hover_data={"Transformed Value": ":.2f", "Contribution": ":.3f"},
            )
            fig_c.update_layout(
                height=340,
                margin=dict(l=10, r=15, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
                xaxis_title="Log-Odds Contribution",
                yaxis_title=None,
            )
            fig_c.add_vline(x=0, line_width=1, line_color="#94A3B8")
            st.plotly_chart(fig_c, width="stretch")

    with lower_right:
        st.markdown("#### Input vs. Dataset Range")
        st.caption("How key numerical measurements compare with the 303 UCI Heart Disease records.")
        ds = bundle["dataset"]
        compare_rows = []
        for col_name, label, unit in [
            ("age", "Age", "yrs"),
            ("trestbps", "Resting BP", "mm Hg"),
            ("chol", "Cholesterol", "mg/dL"),
            ("thalach", "Max Heart Rate", "bpm"),
            ("oldpeak", "ST Depression", ""),
        ]:
            val = float(patient_data[col_name])
            median_val = float(ds[col_name].median())
            p25 = float(ds[col_name].quantile(0.25))
            p75 = float(ds[col_name].quantile(0.75))
            pct = float((ds[col_name] <= val).mean() * 100)
            compare_rows.append(
                {
                    "Metric": label,
                    "Input": f"{val:g} {unit}".strip(),
                    "Dataset Median": f"{median_val:g} {unit}".strip(),
                    "IQR (25–75%)": f"{p25:g}–{p75:g}",
                    "Percentile": f"{pct:.0f}th",
                }
            )
        st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)

        with st.expander("Inspect Preprocessed 28-Feature Vector"):
            st.caption(
                "This exact vector (standardized numerical + one-hot encoded categorical features) "
                "is passed to the ANN, Logistic Regression, and SVM."
            )
            st.dataframe(result["encoded_features"], width="stretch", hide_index=True, height=260)


def render_benchmarks_tab(bundle: dict) -> None:
    benchmarks = get_benchmarks()
    verified = bundle["summary"]["held_out_test_metrics"]

    st.markdown("### Evaluation Benchmarks & Report Results")
    st.caption(
        "Metrics below come directly from the repository's `results/` CSV files and "
        "match the project report (80:20 stratified split and 5-fold stratified cross-validation)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ANN (Single Split)", "90.16%", "61 test records")
    k2.metric("LogReg (5-Fold CV)", "85.47%", "Highest mean accuracy")
    k3.metric("SVM (5-Fold CV Recall)", "80.56%", "Highest mean recall")
    k4.metric("Regularized ANN (CV)", "83.82%", "+0.34 pts vs Original")

    st.divider()

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("#### Held-Out Test Split (80:20)")
        if "model_comparison" in benchmarks:
            df_split = benchmarks["model_comparison"].copy()
            melted = df_split.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig_split = px.bar(
                melted,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                color_discrete_sequence=["#0F766E", "#0284C7", "#D97706", "#BE123C"],
                range_y=[0.65, 1.0],
                text=melted["Score"].map(lambda v: f"{v*100:.1f}%"),
            )
            fig_split.update_traces(textposition="outside", textfont_size=10)
            fig_split.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis_tickformat=".0%",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            )
            st.plotly_chart(fig_split, width="stretch")
            st.dataframe(
                df_split.style.format({c: "{:.2%}" for c in df_split.columns if c != "Model"}),
                width="stretch",
                hide_index=True,
            )

    with col_right:
        st.markdown("#### 5-Fold Stratified Cross-Validation")
        if "final_cv" in benchmarks:
            df_cv = benchmarks["final_cv"].copy()
            melted_cv = df_cv.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig_cv = px.bar(
                melted_cv,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                color_discrete_sequence=["#0F766E", "#0284C7", "#D97706", "#BE123C"],
                range_y=[0.65, 1.0],
                text=melted_cv["Score"].map(lambda v: f"{v*100:.1f}%"),
            )
            fig_cv.update_traces(textposition="outside", textfont_size=10)
            fig_cv.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis_tickformat=".0%",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            )
            st.plotly_chart(fig_cv, width="stretch")
            st.dataframe(
                df_cv.style.format({c: "{:.2%}" for c in df_cv.columns if c != "Model"}),
                width="stretch",
                hide_index=True,
            )

    st.divider()

    stab_col, reg_col = st.columns(2, gap="large")
    with stab_col:
        st.markdown("#### Cross-Validation Stability (Mean ± SD)")
        if "stability" in benchmarks:
            df_stab = benchmarks["stability"].copy()
            metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
            fig_err = go.Figure()
            palette = ["#0F766E", "#0284C7", "#D97706", "#BE123C"]
            for metric, color in zip(metrics, palette):
                fig_err.add_trace(
                    go.Bar(
                        name=metric,
                        x=df_stab["Model"],
                        y=df_stab[f"{metric} Mean"],
                        error_y=dict(type="data", array=df_stab[f"{metric} Std"], visible=True),
                        marker_color=color,
                    )
                )
            fig_err.update_layout(
                barmode="group",
                height=340,
                yaxis=dict(range=[0.55, 1.0], tickformat=".0%"),
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_err, width="stretch")
            st.caption(
                "ANN had the lowest accuracy SD (0.0489) but highest recall SD (0.1129) across the 5 folds."
            )

    with reg_col:
        st.markdown("#### Original ANN vs. Regularized ANN (CV)")
        if "ann_comparison" in benchmarks:
            df_ann = benchmarks["ann_comparison"].copy()
            st.dataframe(
                df_ann.style.format({c: "{:.2%}" for c in df_ann.columns if c != "Model"}),
                width="stretch",
                hide_index=True,
            )
        if "regularized_folds" in benchmarks:
            df_folds = benchmarks["regularized_folds"].copy()
            st.caption("Fold-level performance for the Regularized ANN (Dropout 0.2 + L2 0.001):")
            st.dataframe(
                df_folds.style.format({c: "{:.2%}" for c in df_folds.columns if c != "Fold"}),
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.markdown("#### Held-Out Confusion Matrices & Live Verification")
    cm_path = RESULTS_DIR / "confusion_matrices.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrix Comparison from the repository's results/", width="stretch")

    with st.expander("View Live Runtime Verification on Held-Out Split"):
        ver_rows = []
        for model_name, metrics in verified.items():
            if not metrics:
                continue
            ver_rows.append(
                {
                    "Model": model_name,
                    "Accuracy": f"{metrics['accuracy']*100:.2f}%",
                    "Precision": f"{metrics['precision']*100:.2f}%",
                    "Recall": f"{metrics['recall']*100:.2f}%",
                    "F1 Score": f"{metrics['f1_score']*100:.2f}%",
                    "Confusion Matrix [[TN, FP], [FN, TP]]": str(metrics["confusion_matrix"]),
                }
            )
        st.dataframe(pd.DataFrame(ver_rows), width="stretch", hide_index=True)
        st.caption(
            f"ANN source: Keras `{bundle['summary'].get('keras_version_source', 'N/A')}` · "
            f"Runtime backend: {bundle['summary'].get('inference_backend', 'NumPy/SciPy')}"
        )


def render_about_tab(bundle: dict) -> None:
    ds = bundle["dataset"]
    meta = bundle["summary"]["dataset"]

    st.markdown("### Dataset, Architecture & Methodology")

    col1, col2 = st.columns([1.2, 1], gap="large")
    with col1:
        st.markdown("#### Dataset Overview (UCI Heart Disease, ID: 45)")
        st.markdown(
            f"- **Records:** {meta['n_records']} patients ({meta['train_size']} train / {meta['test_size']} test, stratified 80:20)\n"
            f"- **Target mapping:** Original `0` → **Class 0 (No Heart Disease: {meta['class_0_count']})**, "
            f"`> 0` → **Class 1 (Heart Disease: {meta['class_1_count']})**\n"
            f"- **Raw features:** 13 (5 numerical, 8 categorical) → **28 encoded features**\n"
            f"- **Missing values handled:** `ca` ({meta['missing_values'].get('ca', 0)}), "
            f"`thal` ({meta['missing_values'].get('thal', 0)}) imputed on training split only"
        )

        st.markdown("#### Artificial Neural Network Architecture")
        arch_df = pd.DataFrame(
            [
                {"Layer": "Input Layer", "Units": 28, "Activation": "—", "Details": "Scaled numeric + One-Hot categorical"},
                {"Layer": "Dense 1 (Hidden)", "Units": 16, "Activation": "ReLU", "Details": "Fully connected"},
                {"Layer": "Dense 2 (Hidden)", "Units": 8, "Activation": "ReLU", "Details": "Fully connected"},
                {"Layer": "Output Layer", "Units": 1, "Activation": "Sigmoid", "Details": "Binary probability [0, 1]"},
            ]
        )
        st.dataframe(arch_df, width="stretch", hide_index=True)
        st.caption("Optimizer: Adam (lr=0.001) · Loss: Binary Crossentropy · Early stopping (patience=10, stopped at epoch 29).")

    with col2:
        st.markdown("#### Class Balance in Dataset")
        counts = ds["target"].value_counts().sort_index()
        fig_bal = px.pie(
            values=counts.values,
            names=["No Heart Disease (0)", "Heart Disease (1)"],
            color_discrete_sequence=["#0F766E", "#BE123C"],
            hole=0.52,
        )
        fig_bal.update_traces(textinfo="label+percent+value")
        fig_bal.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bal, width="stretch")

    st.divider()
    st.markdown("#### Feature Distribution Explorer")
    selected_feature = st.selectbox(
        "Choose a feature to inspect across classes:",
        options=["age", "trestbps", "chol", "thalach", "oldpeak", "cp", "ca", "thal"],
        index=3,
    )
    plot_df = ds[[selected_feature, "target"]].copy()
    plot_df["Class"] = plot_df["target"].map({0: "No Disease (0)", 1: "Heart Disease (1)"})
    fig_dist = px.histogram(
        plot_df,
        x=selected_feature,
        color="Class",
        barmode="overlay",
        opacity=0.65,
        color_discrete_map={"No Disease (0)": "#0F766E", "Heart Disease (1)": "#BE123C"},
        nbins=20 if selected_feature in {"age", "trestbps", "chol", "thalach", "oldpeak"} else 8,
    )
    fig_dist.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_dist, width="stretch")

    st.divider()
    st.markdown("#### Limitations & Attribution")
    st.markdown(
        "- **Small dataset:** Only 303 records from the UCI Cleveland Heart Disease dataset; results may not generalize broadly.\n"
        "- **Single split vs. CV:** The ANN scored 90.16% on the 61-record split, while Logistic Regression led 5-fold CV (85.47% mean accuracy).\n"
        "- **Not clinically validated:** Developed strictly for educational and research demonstration.\n\n"
        "**Original Author:** Meghana Garikapati · BVRIT Hyderabad College of Engineering for Women (CSE)  \n"
        "**Repository:** https://github.com/Meghana0014/heart_disease_prediction"
    )


def main() -> None:
    init_form_state()
    bundle = get_bundle()
    render_sidebar(bundle)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🫀 Heart Disease Prediction Studio</h1>
            <p>
                Interactive live inference powered by the repository's trained Artificial Neural Network
                compared side-by-side with Logistic Regression and Support Vector Machine baselines
                on the UCI Heart Disease dataset (ID: 45).
            </p>
            <div class="hero-pill-row">
                <span class="hero-pill">TensorFlow / Keras ANN</span>
                <span class="hero-pill">Logistic Regression &amp; SVM</span>
                <span class="hero-pill">UCI Dataset · 303 Records</span>
                <span class="hero-pill">13 → 28 Feature Pipeline</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Notice:</strong> This application is for educational and research
            demonstration only. It is <strong>not</strong> a clinically validated diagnostic system
            and must not be used for medical decisions or to replace advice from a qualified
            healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_bench, tab_about = st.tabs(
        ["🔍 Live Prediction", "📊 Model Benchmarks", "📘 Dataset & Methodology"]
    )

    with tab_predict:
        render_prediction_tab(bundle)
    with tab_bench:
        render_benchmarks_tab(bundle)
    with tab_about:
        render_about_tab(bundle)


if __name__ == "__main__":
    main()
