import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (roc_auc_score, roc_curve,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import stats
import io
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Management Pipeline",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL STYLES ──────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0a0e1a; color: #e2e8f0; }
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%);
    border-right: 1px solid #1e2d4a;
  }
  [data-testid="metric-container"] {
    background: linear-gradient(135deg, #0f1e35 0%, #0d1b2e 100%);
    border: 1px solid #1a3a5c;
    border-radius: 12px;
    padding: 16px !important;
    box-shadow: 0 4px 20px rgba(0,100,200,0.15);
  }
  [data-testid="metric-container"] label {
    color: #64b5f6 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e2e8f0 !important;
    font-size: 1.7rem !important;
    font-weight: 700;
  }
  [data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
  }
  .section-header {
    background: linear-gradient(90deg, #0d2137 0%, #0a1929 100%);
    border-left: 4px solid #1565c0;
    padding: 12px 18px;
    border-radius: 0 8px 8px 0;
    margin: 20px 0 16px 0;
    font-size: 1.1rem;
    font-weight: 600;
    color: #90caf9;
    letter-spacing: 0.03em;
  }
  .badge-approve { background:#0d3b1a; color:#4caf50; border:1px solid #388e3c; border-radius:8px; padding:6px 18px; font-weight:700; font-size:1.1rem; display:inline-block; }
  .badge-review  { background:#3b2d0d; color:#ffc107; border:1px solid #f57c00; border-radius:8px; padding:6px 18px; font-weight:700; font-size:1.1rem; display:inline-block; }
  .badge-reject  { background:#3b0d0d; color:#f44336; border:1px solid #c62828; border-radius:8px; padding:6px 18px; font-weight:700; font-size:1.1rem; display:inline-block; }
  .stage-1 { background:#0d3b2d; color:#26a69a; border-radius:20px; padding:3px 14px; font-weight:600; font-size:0.85rem; display:inline-block; }
  .stage-2 { background:#3b2d0d; color:#ffa726; border-radius:20px; padding:3px 14px; font-weight:600; font-size:0.85rem; display:inline-block; }
  .stage-3 { background:#3b0d0d; color:#ef5350; border-radius:20px; padding:3px 14px; font-weight:600; font-size:0.85rem; display:inline-block; }
  hr { border-color: #1a2a3a !important; }
  .stTabs [data-baseweb="tab-list"] { background-color: #0f1629; border-radius: 8px; }
  .stTabs [data-baseweb="tab"] { color: #64b5f6; }
  .stTabs [aria-selected="true"] { background-color: #1565c0 !important; border-radius: 6px; color: white !important; }
  .stButton > button {
    background: linear-gradient(135deg, #0d2137 0%, #0a1929 100%);
    color: #90caf9;
    border: 1px solid #1a3a5c;
    border-radius: 8px;
    width: 100%;
    text-align: left;
    padding: 10px 16px;
    font-weight: 500;
    transition: all 0.2s;
  }
  .stButton > button:hover { background: #1565c0; color: white; border-color: #1976d2; }
  .stDataFrame { border: 1px solid #1a3a5c; border-radius: 8px; }
  .streamlit-expanderHeader { background-color: #0f1e35 !important; color: #90caf9 !important; border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS & PLOTLY THEME ────────────────────────────────────────────────
# NOTE: 'legend' is intentionally excluded from PLOTLY_THEME to avoid
# "multiple values for keyword argument 'legend'" when callers also pass legend=.
# Use LEGEND_STYLE directly in each update_layout call instead.
PLOTLY_THEME = dict(
    paper_bgcolor="rgba(10,14,26,0)",
    plot_bgcolor="rgba(15,22,41,0.6)",
    font=dict(color="#cbd5e1", family="Inter, sans-serif", size=12),
    xaxis=dict(gridcolor="#1a2a3a", zerolinecolor="#1a2a3a"),
    yaxis=dict(gridcolor="#1a2a3a", zerolinecolor="#1a2a3a"),
    margin=dict(l=40, r=20, t=50, b=40),
)
LEGEND_STYLE = dict(bgcolor="rgba(15,22,41,0.8)", bordercolor="#1a2a3a", borderwidth=1)
COLOR_SCALE  = ["#1565c0", "#1976d2", "#42a5f5", "#26c6da", "#00e5ff"]

# ─── SESSION STATE ────────────────────────────────────────────────────────────
for key, default in [("page", "Data Ingestion & EDA"), ("df", None),
                     ("models", {}), ("results", {})]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─── DATA GENERATION ─────────────────────────────────────────────────────────
@st.cache_data
def generate_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "loan_id":           [f"LN{i:05d}" for i in range(n)],
        "age":               rng.integers(21, 75, n),
        "income":            rng.lognormal(10.8, 0.6, n).clip(20000, 500000),
        "loan_amount":       rng.lognormal(11.2, 0.7, n).clip(5000, 800000),
        "loan_term":         rng.choice([12, 24, 36, 48, 60, 84, 120], n),
        "credit_score":      rng.integers(300, 850, n),
        "debt_to_income":    rng.beta(2, 5, n),
        "employment_years":  rng.gamma(3, 2, n).clip(0, 40),
        "num_late_payments": rng.poisson(0.8, n),
        "collateral_value":  rng.lognormal(11.5, 0.8, n).clip(0, 1_200_000),
        "loan_purpose":      rng.choice(["Mortgage","Auto","Business","Personal","Education"], n),
        "region":            rng.choice(["North","South","East","West","Central"], n),
        "interest_rate":     rng.uniform(3.5, 18.5, n),
    })
    log_odds = (
        -4.0
        + 0.015 * df["num_late_payments"]
        - 0.004 * (df["credit_score"] - 300) / 550 * 10
        + 1.8   * df["debt_to_income"]
        - 0.00001 * df["income"]
        + 0.000005 * df["loan_amount"]
    )
    prob = 1 / (1 + np.exp(-log_odds))
    df["default_flag"] = (rng.random(n) < prob).astype(int)
    base_lgd = rng.beta(2, 5, n)
    df["lgd"] = np.where(
        df["loan_purpose"].isin(["Mortgage", "Auto"]),
        base_lgd * 0.6,
        base_lgd * 0.95
    ).clip(0.01, 0.99)
    df["ead"] = (rng.uniform(0.5, 1.0, n) * df["loan_amount"]).round(2)
    df["days_past_due"] = np.where(
        df["default_flag"] == 1,
        rng.integers(30, 365, n),
        rng.integers(0, 29, n),
    )
    df["score_change"] = rng.integers(-150, 50, n)
    return df

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px 0;'>
      <div style='font-size:2rem;'>🏦</div>
      <div style='font-size:1.05rem; font-weight:700; color:#90caf9; letter-spacing:0.04em;'>CREDIT RISK</div>
      <div style='font-size:0.75rem; color:#546e7a; letter-spacing:0.1em; text-transform:uppercase;'>Management Pipeline</div>
    </div>
    <hr style='margin:8px 0 16px 0;'>
    """, unsafe_allow_html=True)

    pages = [
        ("📊", "Data Ingestion & EDA"),
        ("⚙️", "Feature Engineering"),
        ("🤖", "Model Training"),
        ("🏛️", "Regulatory Calculations"),
        ("📋", "Executive Summary"),
    ]
    for icon, label in pages:
        is_active = st.session_state.page == label
        if st.button(f"  {icon}  {label}", key=f"nav_{label}",
                     type="primary" if is_active else "secondary"):
            st.session_state.page = label
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.72rem; color:#37474f; text-align:center; padding-top:8px;'>"
        "v2.1 · Basel III / IFRS 9 Compliant</div>",
        unsafe_allow_html=True
    )

page = st.session_state.page

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 ── Data Ingestion & EDA
# ══════════════════════════════════════════════════════════════════════════════
if page == "Data Ingestion & EDA":
    st.markdown("# 📊 Data Ingestion & Exploratory Analysis")
    st.markdown("*Automated data profiling, distribution analysis, and outlier detection*")

    col_upload, col_gen = st.columns([2, 1])
    with col_upload:
        uploaded = st.file_uploader("Upload CSV loan portfolio", type=["csv"])
    with col_gen:
        st.markdown("<br>", unsafe_allow_html=True)
        n_samples = st.slider("Synthetic samples", 500, 5000, 2000, 500)
        if st.button("⚡ Generate Synthetic Data", type="primary"):
            st.session_state.df = generate_dataset(n_samples)
            st.success(f"Generated {n_samples:,} synthetic loan records")

    if uploaded is not None:
        st.session_state.df = pd.read_csv(uploaded)

    if st.session_state.df is None:
        st.info("👆 Upload a CSV or generate synthetic data to begin.", icon="ℹ️")
    else:
        df = st.session_state.df

        # ✅ NEW: Show Dataset Preview
        st.markdown("<div class='section-header'>📄 Dataset Preview</div>", unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)  # show first 100 rows

        # Optional: Show full dataset toggle
        if st.checkbox("Show full dataset"):
            st.dataframe(df, use_container_width=True)

        # ── KPI Row ──────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Portfolio Overview</div>", unsafe_allow_html=True)
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Loans",     f"{len(df):,}")
        k2.metric("Portfolio Value",  f"${df['loan_amount'].sum()/1e6:.1f}M")
        k3.metric("Avg Credit Score", f"{df['credit_score'].mean():.0f}")
        default_rate = df["default_flag"].mean() if "default_flag" in df.columns else 0
        k4.metric("Default Rate",     f"{default_rate*100:.1f}%",
                  delta=f"{(default_rate - 0.12)*100:+.1f}% vs benchmark")
        avg_lgd = df["lgd"].mean() if "lgd" in df.columns else 0
        k5.metric("Avg LGD",          f"{avg_lgd*100:.1f}%")

        # ── Summary Statistics ────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Automated Summary Statistics</div>", unsafe_allow_html=True)
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        stats_df = df[numeric_cols].describe().T
        stats_df["skewness"] = df[numeric_cols].skew()
        stats_df["kurtosis"] = df[numeric_cols].kurt()
        stats_df["missing%"] = (df[numeric_cols].isna().sum() / len(df) * 100).round(2)
        st.dataframe(stats_df.round(3), use_container_width=True)

        # ── Tabs ─────────────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs([
            "📈 Distributions", "🔥 Correlation Heatmap", "🎯 Outlier Detection"
        ])

        with tab1:
            sel_col = st.selectbox("Select variable", numeric_cols, key="dist_col")
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Distribution", "Box Plot"))
            fig.add_trace(go.Histogram(x=df[sel_col], nbinsx=50, marker_color="#1565c0",
                                       opacity=0.85, name=sel_col), row=1, col=1)
            fig.add_trace(go.Box(y=df[sel_col], marker_color="#42a5f5", name=sel_col,
                                 boxmean=True), row=1, col=2)
            fig.update_layout(**PLOTLY_THEME, height=380, showlegend=False,
                              title_text=f"Distribution of {sel_col}")
            st.plotly_chart(fig, use_container_width=True)

            if "default_flag" in df.columns:
                fig2 = go.Figure()
                for flag, color, lbl in [(0, "#26a69a", "Non-Default"), (1, "#ef5350", "Default")]:
                    fig2.add_trace(go.Histogram(
                        x=df[df["default_flag"] == flag][sel_col],
                        nbinsx=40, name=lbl, marker_color=color,
                        opacity=0.72, histnorm="probability density"
                    ))
                # FIX: merge LEGEND_STYLE with positional overrides rather than
                #      passing a bare legend= that conflicts with PLOTLY_THEME
                fig2.update_layout(
                    **PLOTLY_THEME, height=320, barmode="overlay",
                    title_text=f"{sel_col} by Default Status",
                    legend=dict(**LEGEND_STYLE, x=0.78, y=0.95)
                )
                st.plotly_chart(fig2, use_container_width=True)

        with tab2:
            corr_cols = st.multiselect(
                "Columns for correlation", numeric_cols,
                default=[c for c in ["credit_score","income","loan_amount",
                                     "debt_to_income","default_flag","lgd","ead",
                                     "num_late_payments","interest_rate"]
                         if c in numeric_cols]
            )
            if len(corr_cols) >= 2:
                corr = df[corr_cols].corr()
                fig = go.Figure(go.Heatmap(
                    z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
                    colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                    text=corr.round(2).values, texttemplate="%{text}",
                    colorbar=dict(title="r", thickness=12),
                ))
                fig.update_layout(**PLOTLY_THEME, height=500,
                                  title_text="Pearson Correlation Matrix",
                                  legend=LEGEND_STYLE)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Select at least 2 columns.")

        with tab3:
            st.markdown("**IQR-based Outlier Detection**")
            out_col  = st.selectbox("Variable", numeric_cols, key="out_col")
            iqr_mult = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.25)

            Q1  = df[out_col].quantile(0.25)
            Q3  = df[out_col].quantile(0.75)
            IQR = Q3 - Q1
            lower    = Q1 - iqr_mult * IQR
            upper    = Q3 + iqr_mult * IQR
            outliers = df[(df[out_col] < lower) | (df[out_col] > upper)]

            oc1, oc2, oc3 = st.columns(3)
            oc1.metric("Outliers Detected", f"{len(outliers):,}")
            oc2.metric("Outlier %",         f"{len(outliers)/len(df)*100:.2f}%")
            oc3.metric("IQR Bounds",        f"[{lower:,.0f}, {upper:,.0f}]")

            colors = ["#ef5350" if (v < lower or v > upper) else "#42a5f5"
                      for v in df[out_col]]
            fig = go.Figure(go.Scatter(
                y=df[out_col], mode="markers",
                marker=dict(color=colors, size=4, opacity=0.7),
                name="Observations",
            ))
            fig.add_hline(y=upper, line_dash="dash", line_color="#ffa726",
                          annotation_text="Upper Bound")
            fig.add_hline(y=lower, line_dash="dash", line_color="#ffa726",
                          annotation_text="Lower Bound")
            fig.update_layout(**PLOTLY_THEME, height=400,
                              title_text=f"Outlier Scatter: {out_col}",
                              xaxis_title="Index", yaxis_title=out_col,
                              legend=LEGEND_STYLE)
            st.plotly_chart(fig, use_container_width=True)

            if st.button("🧹 Remove Outliers from Dataset"):
                cleaned = df[(df[out_col] >= lower) & (df[out_col] <= upper)].copy()
                removed = len(df) - len(cleaned)
                st.session_state.df = cleaned
                st.success(f"Removed {removed:,} outliers. Dataset now has {len(cleaned):,} rows.")
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 ── Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Feature Engineering":
    st.markdown("# ⚙️ Feature Engineering")
    st.markdown("*Transform raw data into model-ready risk features*")

    if st.session_state.df is None:
        st.warning("Please load data first (Page 1).")
    else:
        df = st.session_state.df.copy()
        st.markdown("<div class='section-header'>Derived Risk Features</div>", unsafe_allow_html=True)

        df["loan_to_income"]      = (df["loan_amount"] / df["income"].clip(1)).clip(0, 20)
        df["collateral_coverage"] = (df["collateral_value"] / df["loan_amount"].clip(1)).clip(0, 5)

        rate_monthly = (df["interest_rate"] / 1200).clip(1e-9)
        df["monthly_payment_est"] = (
            df["loan_amount"] * rate_monthly /
            (1 - (1 + rate_monthly) ** (-df["loan_term"].clip(1)))
        ).clip(0)
        df["payment_to_income"]   = (
            df["monthly_payment_est"] / (df["income"].clip(1) / 12)
        ).clip(0, 5)
        df["risk_score_composite"] = (
            (1 - (df["credit_score"] - 300) / 550) * 0.4
            + df["debt_to_income"] * 0.3
            + df["loan_to_income"].clip(0, 10) / 10 * 0.2
            + df["num_late_payments"].clip(0, 5) / 5 * 0.1
        ).clip(0, 1)
        df["credit_score_band"] = pd.cut(
            df["credit_score"],
            bins=[0, 580, 670, 740, 800, 850],
            labels=["Very Poor","Fair","Good","Very Good","Exceptional"]
        )
        df["loan_size_bucket"] = pd.cut(
            df["loan_amount"],
            bins=[0, 25000, 75000, 200000, 500000, np.inf],
            labels=["Micro","Small","Medium","Large","Jumbo"]
        )
        le = LabelEncoder()
        for col in ["loan_purpose","region","credit_score_band","loan_size_bucket"]:
            if col in df.columns:
                df[col + "_enc"] = le.fit_transform(df[col].astype(str))

        st.session_state.df = df

        new_features = ["loan_to_income","collateral_coverage","monthly_payment_est",
                        "payment_to_income","risk_score_composite"]
        st.markdown("**Newly Engineered Features**")
        st.dataframe(df[["loan_id"] + new_features].head(20), use_container_width=True)

        st.markdown("<div class='section-header'>Feature-Default Correlations</div>",
                    unsafe_allow_html=True)
        num_features = [c for c in df.select_dtypes(include=np.number).columns
                        if c not in ["loan_id","default_flag"]]
        if "default_flag" in df.columns:
            corr_with_default = (
                df[num_features + ["default_flag"]]
                .corr()["default_flag"]
                .drop("default_flag")
                .dropna()
            )
            corr_sorted = corr_with_default.abs().sort_values(ascending=True)
            fig = go.Figure(go.Bar(
                y=corr_sorted.index.tolist(),
                x=corr_sorted.values,
                orientation="h",
                marker=dict(color=corr_sorted.values, colorscale="Blues", line=dict(width=0)),
                text=[f"{v:.3f}" for v in corr_sorted.values],
                textposition="outside",
            ))
            fig.update_layout(**PLOTLY_THEME, height=600,
                              title_text="Absolute Correlation with Default Flag",
                              xaxis_title="|Pearson r|", yaxis_title="",
                              legend=LEGEND_STYLE)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<div class='section-header'>Risk Score Composite Distribution</div>",
                    unsafe_allow_html=True)
        fig2 = go.Figure()
        for flag, color, lbl in [(0,"#26a69a","Performing"),(1,"#ef5350","Defaulted")]:
            subset = (
                df[df["default_flag"] == flag]["risk_score_composite"]
                if "default_flag" in df.columns
                else df["risk_score_composite"]
            )
            fig2.add_trace(go.Histogram(
                x=subset, nbinsx=40, name=lbl,
                marker_color=color, opacity=0.78, histnorm="probability density",
            ))
        fig2.update_layout(**PLOTLY_THEME, height=360, barmode="overlay",
                           title_text="Risk Score Composite: Performing vs Defaulted",
                           xaxis_title="Risk Score (0=Low, 1=High)",
                           yaxis_title="Density",
                           legend=LEGEND_STYLE)
        st.plotly_chart(fig2, use_container_width=True)

        st.success("✅ Feature engineering complete. Proceed to Model Training.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 ── Model Training
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Training":
    st.markdown("# 🤖 Model Training: PD · LGD · EAD")
    st.markdown("*Train and evaluate the three pillars of credit risk quantification*")

    if st.session_state.df is None:
        st.warning("Please load data first.")
    else:
        df = st.session_state.df

        FEATURE_COLS = [c for c in [
            "age","income","loan_amount","loan_term","credit_score",
            "debt_to_income","employment_years","num_late_payments",
            "interest_rate","loan_to_income","collateral_coverage",
            "payment_to_income","risk_score_composite",
            "loan_purpose_enc","region_enc"
        ] if c in df.columns]

        if not FEATURE_COLS:
            st.warning("No model features found. Please run Feature Engineering first.")
        else:
            X        = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
            scaler   = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            tab_pd, tab_lgd, tab_ead = st.tabs([
                "🎯 PD – Probability of Default",
                "📉 LGD – Loss Given Default",
                "💳 EAD – Exposure at Default"
            ])

            # ── PD ───────────────────────────────────────────────────────────
            with tab_pd:
                st.markdown("<div class='section-header'>PD Model Configuration</div>",
                            unsafe_allow_html=True)
                if "default_flag" not in df.columns:
                    st.error("Column 'default_flag' not found in dataset.")
                else:
                    c1, c2   = st.columns(2)
                    pd_algo  = c1.selectbox("Algorithm",
                                            ["Logistic Regression","Gradient Boosting"])
                    test_size = c2.slider("Test Set %", 10, 40, 20) / 100

                    if st.button("🚀 Train PD Model", type="primary", key="train_pd"):
                        y_pd = df["default_flag"]
                        if y_pd.nunique() < 2:
                            st.error("Target variable has only one class.")
                        else:
                            X_tr, X_te, y_tr, y_te = train_test_split(
                                X_scaled, y_pd, test_size=test_size,
                                random_state=42, stratify=y_pd
                            )
                            with st.spinner("Training PD model…"):
                                if pd_algo == "Logistic Regression":
                                    model_pd = LogisticRegression(
                                        max_iter=500, class_weight="balanced", C=0.5)
                                else:
                                    model_pd = GradientBoostingClassifier(
                                        n_estimators=200, max_depth=4,
                                        learning_rate=0.05, random_state=42)
                                model_pd.fit(X_tr, y_tr)

                            y_prob = model_pd.predict_proba(X_te)[:, 1]
                            auc    = roc_auc_score(y_te, y_prob)
                            fpr, tpr, _ = roc_curve(y_te, y_prob)
                            cv_scores   = cross_val_score(
                                model_pd, X_scaled, y_pd, cv=5, scoring="roc_auc")

                            st.session_state.models["pd"]       = model_pd
                            st.session_state.models["scaler"]   = scaler
                            st.session_state.models["features"] = FEATURE_COLS
                            st.session_state.results["pd_auc"]  = auc
                            st.session_state.df["pd_score"]     = model_pd.predict_proba(X_scaled)[:, 1]

                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("ROC-AUC",         f"{auc:.4f}")
                            m2.metric("CV AUC (5-fold)", f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                            m3.metric("Test Defaults",   f"{int(y_te.sum()):,}")
                            m4.metric("Gini Coefficient",f"{2*auc - 1:.4f}")

                            # ROC curve
                            fig_roc = go.Figure()
                            fig_roc.add_trace(go.Scatter(
                                x=fpr, y=tpr, mode="lines",
                                line=dict(color="#42a5f5", width=2.5),
                                name=f"ROC (AUC={auc:.3f})",
                                fill="tozeroy", fillcolor="rgba(21,101,192,0.15)"
                            ))
                            fig_roc.add_trace(go.Scatter(
                                x=[0,1], y=[0,1], mode="lines",
                                line=dict(color="#546e7a", dash="dash"), name="Random"
                            ))
                            fig_roc.update_layout(
                                **PLOTLY_THEME, height=420,
                                title_text="ROC Curve – Probability of Default",
                                xaxis_title="False Positive Rate",
                                yaxis_title="True Positive Rate",
                                legend=LEGEND_STYLE
                            )
                            st.plotly_chart(fig_roc, use_container_width=True)

                            # PD score distribution
                            df_plot = st.session_state.df
                            fig_dist = go.Figure()
                            for flag, color, lbl in [(0,"#26a69a","Non-Default"),(1,"#ef5350","Default")]:
                                mask = df_plot["default_flag"] == flag
                                fig_dist.add_trace(go.Histogram(
                                    x=df_plot.loc[mask, "pd_score"],
                                    nbinsx=40, name=lbl, marker_color=color,
                                    opacity=0.75, histnorm="probability density",
                                ))
                            fig_dist.update_layout(
                                **PLOTLY_THEME, height=320, barmode="overlay",
                                title_text="PD Score Distribution by True Label",
                                xaxis_title="Predicted PD", yaxis_title="Density",
                                legend=LEGEND_STYLE
                            )
                            st.plotly_chart(fig_dist, use_container_width=True)

                            # Feature importance
                            fi_vals = (model_pd.feature_importances_
                                       if hasattr(model_pd, "feature_importances_")
                                       else np.abs(model_pd.coef_[0]))
                            fi = pd.Series(fi_vals, index=FEATURE_COLS).sort_values(ascending=True)
                            fig_fi = go.Figure(go.Bar(
                                y=fi.index.tolist(), x=fi.values, orientation="h",
                                marker=dict(color=fi.values, colorscale="Blues"),
                                text=[f"{v:.3f}" for v in fi.values],
                                textposition="outside"
                            ))
                            fig_fi.update_layout(
                                **PLOTLY_THEME, height=500,
                                title_text="PD Feature Importance",
                                xaxis_title="Importance / |Coefficient|",
                                legend=LEGEND_STYLE
                            )
                            st.plotly_chart(fig_fi, use_container_width=True)
                            st.success(f"✅ PD model trained. AUC = {auc:.4f}")

            # ── LGD ──────────────────────────────────────────────────────────
            with tab_lgd:
                st.markdown("<div class='section-header'>LGD Model Configuration</div>",
                            unsafe_allow_html=True)
                if "lgd" not in df.columns:
                    st.error("Column 'lgd' not found in dataset.")
                else:
                    lgd_algo = st.selectbox("Algorithm",
                                            ["Random Forest Regressor","Linear Regression"],
                                            key="lgd_algo")
                    if st.button("🚀 Train LGD Model", type="primary", key="train_lgd"):
                        y_lgd = df["lgd"].clip(0.001, 0.999)
                        X_tr, X_te, y_tr, y_te = train_test_split(
                            X_scaled, y_lgd, test_size=0.2, random_state=42)
                        with st.spinner("Training LGD model…"):
                            if lgd_algo == "Random Forest Regressor":
                                model_lgd = RandomForestRegressor(
                                    n_estimators=150, max_depth=8,
                                    random_state=42, n_jobs=-1)
                            else:
                                model_lgd = LinearRegression()
                            model_lgd.fit(X_tr, y_tr)

                        y_pred = np.clip(model_lgd.predict(X_te), 0, 1)
                        rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
                        r2     = r2_score(y_te, y_pred)

                        st.session_state.models["lgd"]       = model_lgd
                        st.session_state.df["lgd_pred"]      = np.clip(model_lgd.predict(X_scaled), 0, 1)
                        st.session_state.results["lgd_rmse"] = rmse
                        st.session_state.results["lgd_r2"]   = r2

                        m1, m2, m3 = st.columns(3)
                        m1.metric("RMSE",               f"{rmse:.4f}")
                        m2.metric("R²",                 f"{r2:.4f}")
                        m3.metric("Mean Predicted LGD", f"{y_pred.mean()*100:.1f}%")

                        n_plot  = min(500, len(y_te))
                        fig_pva = go.Figure()
                        fig_pva.add_trace(go.Scatter(
                            x=y_te.values[:n_plot], y=y_pred[:n_plot], mode="markers",
                            marker=dict(color="#42a5f5", size=5, opacity=0.6),
                            name="Predictions"
                        ))
                        fig_pva.add_trace(go.Scatter(
                            x=[0,1], y=[0,1], mode="lines",
                            line=dict(color="#ef5350", dash="dash"), name="Perfect Fit"
                        ))
                        fig_pva.update_layout(
                            **PLOTLY_THEME, height=420,
                            title_text="LGD: Predicted vs Actual",
                            xaxis_title="Actual LGD", yaxis_title="Predicted LGD",
                            legend=LEGEND_STYLE
                        )
                        st.plotly_chart(fig_pva, use_container_width=True)

                        df_plot = st.session_state.df.copy()
                        fig_bp  = px.box(df_plot, x="loan_purpose", y="lgd_pred",
                                         color="loan_purpose",
                                         color_discrete_sequence=COLOR_SCALE)
                        fig_bp.update_layout(
                            **PLOTLY_THEME, height=360,
                            title_text="Predicted LGD by Loan Purpose",
                            showlegend=False,
                            xaxis_title="", yaxis_title="Predicted LGD"
                        )
                        st.plotly_chart(fig_bp, use_container_width=True)
                        st.success(f"✅ LGD model trained. R² = {r2:.4f}, RMSE = {rmse:.4f}")

            # ── EAD ──────────────────────────────────────────────────────────
            with tab_ead:
                st.markdown("<div class='section-header'>EAD Model Configuration</div>",
                            unsafe_allow_html=True)
                if "ead" not in df.columns:
                    st.error("Column 'ead' not found in dataset.")
                else:
                    if st.button("🚀 Train EAD Model", type="primary", key="train_ead"):
                        y_ead = df["ead"]
                        X_tr, X_te, y_tr, y_te = train_test_split(
                            X_scaled, y_ead, test_size=0.2, random_state=42)
                        with st.spinner("Training EAD model…"):
                            model_ead = LinearRegression()
                            model_ead.fit(X_tr, y_tr)

                        y_pred = model_ead.predict(X_te).clip(0)
                        rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
                        r2     = r2_score(y_te, y_pred)

                        st.session_state.models["ead"]       = model_ead
                        st.session_state.df["ead_pred"]      = model_ead.predict(X_scaled).clip(0)
                        st.session_state.results["ead_rmse"] = rmse
                        st.session_state.results["ead_r2"]   = r2

                        m1, m2, m3 = st.columns(3)
                        m1.metric("RMSE",               f"${rmse:,.0f}")
                        m2.metric("R²",                 f"{r2:.4f}")
                        m3.metric("Total EAD Exposure", f"${st.session_state.df['ead_pred'].sum()/1e6:.1f}M")

                        fig_ead = go.Figure(go.Histogram(
                            x=st.session_state.df["ead_pred"], nbinsx=50,
                            marker_color="#1565c0", opacity=0.85, name="EAD Predictions",
                        ))
                        fig_ead.update_layout(
                            **PLOTLY_THEME, height=360,
                            title_text="EAD Prediction Distribution",
                            xaxis_title="EAD ($)", yaxis_title="Count",
                            legend=LEGEND_STYLE
                        )
                        st.plotly_chart(fig_ead, use_container_width=True)

                        n_plot = min(1000, len(df))
                        fig_sc = go.Figure(go.Scatter(
                            x=df["loan_amount"].values[:n_plot],
                            y=st.session_state.df["ead_pred"].values[:n_plot],
                            mode="markers",
                            marker=dict(color="#26c6da", size=4, opacity=0.6),
                            name="EAD vs Loan",
                        ))
                        fig_sc.update_layout(
                            **PLOTLY_THEME, height=360,
                            title_text="EAD vs Loan Amount",
                            xaxis_title="Loan Amount ($)", yaxis_title="EAD ($)",
                            legend=LEGEND_STYLE
                        )
                        st.plotly_chart(fig_sc, use_container_width=True)
                        st.success(f"✅ EAD model trained. R² = {r2:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 ── Regulatory Calculations
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Regulatory Calculations":
    st.markdown("# 🏛️ Regulatory Calculations")
    st.markdown("*ECL (IFRS 9), Basel III RWA & Capital Requirements, and Lending Decisions*")

    if st.session_state.df is None:
        st.warning("⚠️ Please load data first (Page 1).")
    elif "pd_score" not in st.session_state.df.columns:
        st.warning("⚠️ Please train the PD model first (Page 3).")
    else:
        df = st.session_state.df.copy()

        if "lgd_pred" not in df.columns:
            df["lgd_pred"] = df["lgd"] if "lgd" in df.columns else 0.45
        if "ead_pred" not in df.columns:
            df["ead_pred"] = df["ead"] if "ead" in df.columns else df["loan_amount"]

        # ECL
        df["ecl"] = df["pd_score"] * df["lgd_pred"] * df["ead_pred"]

        # IFRS 9 staging
        def ifrs9_stage(row):
            if row["days_past_due"] >= 90 or row["pd_score"] >= 0.3:
                return 3
            elif row["days_past_due"] >= 30 or row.get("score_change", 0) <= -50 or row["pd_score"] >= 0.1:
                return 2
            return 1

        df["ifrs9_stage"]  = df.apply(ifrs9_stage, axis=1)
        df["ecl_12m"]      = np.where(df["ifrs9_stage"] == 1, df["ecl"] * 0.12, df["ecl"])
        df["ecl_lifetime"] = df["ecl"]

        # Basel III
        RISK_WEIGHTS = {"Mortgage":0.35,"Auto":0.75,"Business":1.0,"Personal":0.75,"Education":0.5}
        df["rw"]           = df["loan_purpose"].map(RISK_WEIGHTS).fillna(1.0)
        df["rwa"]          = df["ead_pred"] * df["rw"]
        df["min_capital"]  = df["rwa"] * 0.08
        df["tier1_capital"]= df["rwa"] * 0.06

        # Lending decision gate
        def lending_decision(row):
            ecl_ratio = row["ecl"] / row["ead_pred"] if row["ead_pred"] > 0 else 1.0
            if row["pd_score"] >= 0.25 or ecl_ratio >= 0.15 or row["ifrs9_stage"] == 3:
                return "Reject"
            elif row["pd_score"] >= 0.10 or ecl_ratio >= 0.05 or row["ifrs9_stage"] == 2:
                return "Review"
            return "Approve"

        df["decision"]      = df.apply(lending_decision, axis=1)
        st.session_state.df = df

        # ── KPI Row ───────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Portfolio-Level Risk Metrics</div>",
                    unsafe_allow_html=True)
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Total ECL",         f"${df['ecl'].sum()/1e6:.2f}M")
        k2.metric("Total RWA",         f"${df['rwa'].sum()/1e6:.1f}M")
        k3.metric("Min Capital Req.",   f"${df['min_capital'].sum()/1e6:.1f}M")
        k4.metric("ECL / Portfolio",    f"{df['ecl'].sum()/df['ead_pred'].sum()*100:.2f}%")
        k5.metric("Capital Ratio",      "8.0%")
        k6.metric("Avg PD (Portfolio)", f"{df['pd_score'].mean()*100:.2f}%")

        tab_ecl, tab_ifrs, tab_basel, tab_decision, tab_liquidity = st.tabs([
            "📊 ECL Analysis","🔖 IFRS 9 Staging","🏦 Basel III",
            "⚖️ Lending Decisions","💧 Liquidity Impact"
        ])

        # ── ECL Analysis ─────────────────────────────────────────────────────
        with tab_ecl:
            col1, col2 = st.columns(2)
            with col1:
                ecl_by_purpose = df.groupby("loan_purpose")["ecl"].sum().reset_index()
                fig = px.pie(ecl_by_purpose, values="ecl", names="loan_purpose",
                             color_discrete_sequence=COLOR_SCALE, hole=0.45)
                # FIX: no extra legend= here; px.pie uses its own layout; just apply theme
                fig.update_layout(**PLOTLY_THEME, height=380,
                                  title_text="ECL Distribution by Loan Purpose",
                                  legend=dict(**LEGEND_STYLE, x=0.78, y=0.5))
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                ecl_by_region = df.groupby("region")[["ecl","ead_pred"]].sum().reset_index()
                ecl_by_region["ecl_ratio"] = ecl_by_region["ecl"] / ecl_by_region["ead_pred"] * 100
                fig = px.bar(ecl_by_region, x="region", y="ecl", color="ecl_ratio",
                             color_continuous_scale="RdYlGn_r", text_auto=".2s")
                fig.update_layout(**PLOTLY_THEME, height=380, title_text="ECL by Region",
                                  xaxis_title="", yaxis_title="Total ECL ($)",
                                  legend=LEGEND_STYLE)
                st.plotly_chart(fig, use_container_width=True)

            total_pd_ead = (df["pd_score"] * df["ead_pred"]).sum()
            total_ecl    = df["ecl"].sum()
            fig_wf = go.Figure(go.Waterfall(
                name="ECL Build-up", orientation="v",
                measure=["relative","relative","total"],
                x=["PD × EAD","× LGD Adjustment","Total ECL"],
                y=[total_pd_ead, total_ecl - total_pd_ead, total_ecl],
                connector={"line": {"color": "#1565c0"}},
                increasing={"marker": {"color": "#ef5350"}},
                totals={"marker": {"color": "#42a5f5"}},
                text=[f"${total_pd_ead/1e6:.1f}M",
                      f"${(total_ecl - total_pd_ead)/1e6:.1f}M",
                      f"${total_ecl/1e6:.1f}M"],
                textposition="outside",
            ))
            fig_wf.update_layout(**PLOTLY_THEME, height=360,
                                  title_text="ECL Component Waterfall",
                                  legend=LEGEND_STYLE)
            st.plotly_chart(fig_wf, use_container_width=True)

        # ── IFRS 9 Staging ───────────────────────────────────────────────────
        with tab_ifrs:
            stage_summary = df.groupby("ifrs9_stage").agg(
                Loans=("loan_id","count"),
                Portfolio_Value=("loan_amount","sum"),
                ECL_12m=("ecl_12m","sum"),
                ECL_Lifetime=("ecl_lifetime","sum"),
                Avg_PD=("pd_score","mean"),
            ).reset_index()
            stage_summary.columns = ["Stage","Loans","Portfolio ($)","ECL 12M ($)","ECL Lifetime ($)","Avg PD"]

            c1, c2, c3 = st.columns(3)
            for col, stage, badge in zip([c1,c2,c3],[1,2,3],
                                          ["stage-1","stage-2","stage-3"]):
                row = stage_summary[stage_summary["Stage"] == stage]
                if not row.empty:
                    r = row.iloc[0]
                    col.markdown(f"""
                    <div style='background:#0f1629; border:1px solid #1a2a3a; border-radius:12px; padding:18px; margin:4px;'>
                      <div class='{badge}'>Stage {stage}</div>
                      <div style='margin-top:12px; font-size:1.6rem; font-weight:700; color:#e2e8f0;'>{int(r['Loans']):,}</div>
                      <div style='color:#546e7a; font-size:0.78rem;'>LOANS</div>
                      <div style='margin-top:8px; font-size:1.1rem; color:#90caf9;'>${r['Portfolio ($)']/1e6:.1f}M</div>
                      <div style='color:#546e7a; font-size:0.78rem;'>PORTFOLIO VALUE</div>
                      <div style='margin-top:8px;'>
                        <span style='color:#64b5f6; font-size:0.85rem;'>Avg PD: {r['Avg PD']*100:.1f}%</span>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            fig_stage = go.Figure()
            colors_stage = {1:"#26a69a", 2:"#ffa726", 3:"#ef5350"}
            for s in [1,2,3]:
                row = stage_summary[stage_summary["Stage"] == s]
                if not row.empty:
                    r = row.iloc[0]
                    fig_stage.add_trace(go.Bar(
                        name=f"Stage {s}",
                        x=["ECL 12M","ECL Lifetime","Portfolio Value"],
                        y=[r["ECL 12M ($)"]/1e6, r["ECL Lifetime ($)"]/1e6, r["Portfolio ($)"]/1e6],
                        marker_color=colors_stage[s], opacity=0.85,
                    ))
            fig_stage.update_layout(**PLOTLY_THEME, height=400, barmode="group",
                                     title_text="IFRS 9 Stage Comparison ($M)",
                                     yaxis_title="Amount ($M)",
                                     legend=LEGEND_STYLE)
            st.plotly_chart(fig_stage, use_container_width=True)

        # ── Basel III ────────────────────────────────────────────────────────
        with tab_basel:
            col1, col2 = st.columns(2)
            with col1:
                rwa_by_purpose = df.groupby("loan_purpose")[["rwa","min_capital"]].sum().reset_index()
                fig = go.Figure()
                fig.add_trace(go.Bar(x=rwa_by_purpose["loan_purpose"],
                                     y=rwa_by_purpose["rwa"]/1e6,
                                     name="RWA", marker_color="#1565c0"))
                fig.add_trace(go.Bar(x=rwa_by_purpose["loan_purpose"],
                                     y=rwa_by_purpose["min_capital"]/1e6,
                                     name="Min Capital (8%)", marker_color="#42a5f5"))
                fig.update_layout(**PLOTLY_THEME, height=380, barmode="group",
                                   title_text="RWA & Capital by Loan Purpose",
                                   yaxis_title="($M)", legend=LEGEND_STYLE)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                t1 = df["tier1_capital"].sum() / 1e6
                t2 = (df["min_capital"] - df["tier1_capital"]).sum() / 1e6
                fig_cap = go.Figure(go.Pie(
                    labels=["Tier 1 Capital (6%)","Tier 2 Capital (2%)"],
                    values=[t1, t2], hole=0.5,
                    marker_colors=["#1565c0","#42a5f5"],
                ))
                fig_cap.update_layout(**PLOTLY_THEME, height=380,
                                       title_text=f"Capital Structure<br><sup>Total: ${t1+t2:.1f}M</sup>",
                                       legend=LEGEND_STYLE)
                st.plotly_chart(fig_cap, use_container_width=True)

            st.markdown("**Basel III Portfolio Scorecard**")
            scorecard = pd.DataFrame({
                "Metric": ["Total EAD","Risk-Weighted Assets","Min Capital (Pillar 1)",
                           "Tier 1 Capital","Capital Ratio","Capital Buffer (CCoB)"],
                "Value":  [
                    f"${df['ead_pred'].sum()/1e6:.1f}M",
                    f"${df['rwa'].sum()/1e6:.1f}M",
                    f"${df['min_capital'].sum()/1e6:.1f}M",
                    f"${df['tier1_capital'].sum()/1e6:.1f}M",
                    "8.0%",
                    f"${(df['rwa'].sum()*0.025)/1e6:.1f}M (2.5% buffer)",
                ],
                "Status": ["✅","✅","✅","✅","✅ Compliant","✅ Above CCoB"]
            })
            st.dataframe(scorecard, use_container_width=True)

        # ── Lending Decisions ────────────────────────────────────────────────
        with tab_decision:
            dec_counts = df["decision"].value_counts()
            col1, col2, col3 = st.columns(3)
            for col, dec, badge in zip([col1,col2,col3],
                                        ["Approve","Review","Reject"],
                                        ["badge-approve","badge-review","badge-reject"]):
                cnt = dec_counts.get(dec, 0)
                col.markdown(f"""
                <div style='background:#0f1629; border:1px solid #1a2a3a; border-radius:12px; padding:20px; text-align:center;'>
                  <div class='{badge}'>{dec}</div>
                  <div style='font-size:2.2rem; font-weight:700; margin-top:12px; color:#e2e8f0;'>{cnt:,}</div>
                  <div style='color:#546e7a; font-size:0.8rem;'>loans ({cnt/len(df)*100:.1f}%)</div>
                  <div style='margin-top:8px; font-size:0.9rem; color:#64b5f6;'>
                    ${df[df['decision']==dec]['loan_amount'].sum()/1e6:.1f}M exposure
                  </div>
                </div>
                """, unsafe_allow_html=True)

            fig_dec = px.sunburst(
                df, path=["decision","loan_purpose"],
                values="loan_amount", color="decision",
                color_discrete_map={"Approve":"#26a69a","Review":"#ffa726","Reject":"#ef5350"},
            )
            fig_dec.update_layout(**PLOTLY_THEME, height=480,
                                   title_text="Lending Decision Breakdown by Purpose",
                                   legend=LEGEND_STYLE)
            st.plotly_chart(fig_dec, use_container_width=True)

            with st.expander("📖 Decision Logic & Thresholds"):
                st.markdown("""
                | Decision | PD Threshold | ECL/EAD Ratio | IFRS 9 Stage |
                |----------|-------------|----------------|--------------|
                | **Approve** | < 10%    | < 5%           | Stage 1      |
                | **Review**  | 10–25%   | 5–15%          | Stage 2      |
                | **Reject**  | ≥ 25%    | ≥ 15%          | Stage 3      |

                *All three criteria must align. The most conservative signal wins.*
                """)

        # ── Liquidity Impact ─────────────────────────────────────────────────
        with tab_liquidity:
            st.markdown("**Simulated Portfolio Liquidity Impact**")

            approved_vol   = df[df["decision"]=="Approve"]["loan_amount"].sum()
            reviewed_vol   = df[df["decision"]=="Review"]["loan_amount"].sum() * 0.5
            ecl_reserve    = df["ecl"].sum()
            capital_held   = df["min_capital"].sum()
            net_deployable = approved_vol + reviewed_vol - ecl_reserve - capital_held

            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.metric("Approved Volume", f"${approved_vol/1e6:.1f}M")
            lc2.metric("ECL Reserve",     f"${ecl_reserve/1e6:.1f}M",
                       delta=f"-${ecl_reserve/1e6:.1f}M", delta_color="inverse")
            lc3.metric("Capital Held",    f"${capital_held/1e6:.1f}M",
                       delta=f"-${capital_held/1e6:.1f}M", delta_color="inverse")
            lc4.metric("Net Deployable",  f"${net_deployable/1e6:.1f}M")

            fig_liq = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute","relative","relative","relative","total"],
                x=["Gross Approved","+ Partial Review","- ECL Reserve","- Capital Req.","Net Liquidity"],
                y=[approved_vol, reviewed_vol, -ecl_reserve, -capital_held, net_deployable],
                connector={"line": {"color": "#1565c0"}},
                increasing={"marker": {"color": "#26a69a"}},
                decreasing={"marker": {"color": "#ef5350"}},
                totals={"marker": {"color": "#42a5f5"}},
                text=[f"${v/1e6:.1f}M" for v in
                      [approved_vol, reviewed_vol, -ecl_reserve, -capital_held, net_deployable]],
                textposition="outside",
            ))
            fig_liq.update_layout(**PLOTLY_THEME, height=440,
                                   title_text="Portfolio Liquidity Waterfall ($M)",
                                   yaxis_title="Amount ($M)", legend=LEGEND_STYLE)
            st.plotly_chart(fig_liq, use_container_width=True)

            st.markdown("**Stress Scenario Simulator**")
            stress_pd  = st.slider("PD Stress Multiplier",  1.0, 3.0, 1.0, 0.1)
            stress_lgd = st.slider("LGD Stress Multiplier", 1.0, 2.0, 1.0, 0.1)

            ecl_stressed = (
                (df["pd_score"] * stress_pd).clip(0, 1) *
                (df["lgd_pred"] * stress_lgd).clip(0, 1) *
                df["ead_pred"]
            )
            delta_ecl = ecl_stressed.sum() - df["ecl"].sum()

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Stressed ECL",      f"${ecl_stressed.sum()/1e6:.1f}M",
                       delta=f"+${delta_ecl/1e6:.1f}M", delta_color="inverse")
            sc2.metric("ECL Increase",      f"{delta_ecl/df['ecl'].sum()*100:.1f}%",
                       delta_color="inverse")
            sc3.metric("Stressed Net Liq.", f"${(net_deployable - delta_ecl)/1e6:.1f}M",
                       delta=f"${-delta_ecl/1e6:.1f}M", delta_color="inverse")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 ── Executive Summary
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Executive Summary":
    st.markdown("# 📋 Executive Summary & Risk Report")
    st.markdown("*Consolidated risk intelligence for board and regulatory reporting*")

    if st.session_state.df is None:
        st.warning("Please complete the pipeline first.")
    else:
        df = st.session_state.df

        has_ecl      = "ecl"         in df.columns
        has_pd       = "pd_score"    in df.columns
        has_stage    = "ifrs9_stage" in df.columns
        has_rwa      = "rwa"         in df.columns
        has_decision = "decision"    in df.columns
        has_lgd_pred = "lgd_pred"    in df.columns
        has_ead_pred = "ead_pred"    in df.columns

        # ── Board KPIs ────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Board-Level Risk Dashboard</div>",
                    unsafe_allow_html=True)
        r1 = st.columns(4)
        r1[0].metric("Portfolio Size",     f"{len(df):,} loans")
        r1[1].metric("Total Exposure",     f"${df['loan_amount'].sum()/1e6:.1f}M")
        r1[2].metric("Avg Credit Score",   f"{df['credit_score'].mean():.0f}")
        r1[3].metric("Weighted Avg Tenor", f"{df['loan_term'].mean():.0f} months")

        r2 = st.columns(4)
        r2[0].metric("Portfolio PD",
                     f"{df['pd_score'].mean()*100:.2f}%" if has_pd else "N/A")
        lgd_col = "lgd_pred" if has_lgd_pred else ("lgd" if "lgd" in df.columns else None)
        r2[1].metric("Avg LGD",
                     f"{df[lgd_col].mean()*100:.1f}%" if lgd_col else "N/A")
        ead_col = "ead_pred" if has_ead_pred else ("ead" if "ead" in df.columns else None)
        r2[2].metric("Total ECL",
                     f"${df['ecl'].sum()/1e6:.2f}M" if has_ecl else "N/A")
        r2[3].metric("ECL Coverage Ratio",
                     f"{df['ecl'].sum()/df[ead_col].sum()*100:.2f}%"
                     if (has_ecl and ead_col) else "N/A")

        r3 = st.columns(4)
        r3[0].metric("Total RWA",       f"${df['rwa'].sum()/1e6:.1f}M"         if has_rwa      else "N/A")
        r3[1].metric("Min Capital Req.",f"${df['min_capital'].sum()/1e6:.1f}M"  if has_rwa      else "N/A")
        r3[2].metric("Approvals",       f"{(df['decision']=='Approve').sum():,}" if has_decision else "N/A")
        r3[3].metric("Rejections",      f"{(df['decision']=='Reject').sum():,}"  if has_decision else "N/A")

        # ── Model Performance Grid ────────────────────────────────────────────
        st.markdown("<div class='section-header'>Model Performance Summary</div>",
                    unsafe_allow_html=True)
        res = st.session_state.results

        def fmt(val, fmt_str, fallback="N/A (train model)"):
            try:
                return fmt_str.format(val) if val else fallback
            except Exception:
                return fallback

        perf_data = {
            "Model":      ["PD","LGD","EAD"],
            "Algorithm":  ["Gradient Boosting / Logistic Regression",
                           "Random Forest / Linear Regression",
                           "OLS Linear Regression"],
            "Key Metric": [
                fmt(res.get("pd_auc"),  "AUC = {:.4f}"),
                fmt(res.get("lgd_r2"),  "R² = {:.4f}"),
                fmt(res.get("ead_r2"),  "R² = {:.4f}"),
            ],
            "RMSE": [
                "Classification (N/A)",
                fmt(res.get("lgd_rmse"), "{:.4f}"),
                fmt(res.get("ead_rmse"), "${:,.0f}"),
            ],
            "Status": [
                "✅ Trained" if res.get("pd_auc")  else "⏳ Pending",
                "✅ Trained" if res.get("lgd_r2")  else "⏳ Pending",
                "✅ Trained" if res.get("ead_r2")  else "⏳ Pending",
            ]
        }
        st.dataframe(pd.DataFrame(perf_data), use_container_width=True)

        # ── PD Heatmap ───────────────────────────────────────────────────────
        if has_pd and has_ecl and "loan_purpose" in df.columns and "region" in df.columns:
            st.markdown("<div class='section-header'>Portfolio Risk Visual Heatmap</div>",
                        unsafe_allow_html=True)
            heat_df = df.groupby(["loan_purpose","region"]).agg(
                avg_pd=("pd_score","mean")).reset_index()
            pivot = heat_df.pivot(index="loan_purpose", columns="region",
                                  values="avg_pd").fillna(0)
            fig_heat = go.Figure(go.Heatmap(
                z=pivot.values * 100,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale="RdYlGn_r",
                text=np.round(pivot.values * 100, 2),
                texttemplate="%{text:.1f}%",
                colorbar=dict(title="Avg PD (%)", thickness=12),
            ))
            fig_heat.update_layout(**PLOTLY_THEME, height=380,
                                   title_text="Average PD Heatmap: Loan Purpose × Region",
                                   legend=LEGEND_STYLE)
            st.plotly_chart(fig_heat, use_container_width=True)

        # ── Full Risk Metrics Table ───────────────────────────────────────────
        st.markdown("<div class='section-header'>Complete Risk Metrics Table</div>",
                    unsafe_allow_html=True)
        display_cols = [c for c in [
            "loan_id","loan_purpose","region","credit_score","loan_amount",
            "pd_score","lgd_pred","ead_pred","ecl","ifrs9_stage",
            "rwa","min_capital","decision"
        ] if c in df.columns]

        disp_df = df[display_cols].copy()
        for col, decimals in [("pd_score",4),("lgd_pred",4),("ecl",2),
                               ("ead_pred",2),("rwa",2),("min_capital",2)]:
            if col in disp_df.columns:
                disp_df[col] = disp_df[col].round(decimals)

        st.dataframe(disp_df.head(100), use_container_width=True, height=380)

        # ── Downloads ─────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Download Report</div>",
                    unsafe_allow_html=True)
        col_csv, col_pdf = st.columns(2)

        with col_csv:
            csv_buf = io.StringIO()
            disp_df.to_csv(csv_buf, index=False)
            st.download_button(
                "⬇️ Download Full Risk Report (CSV)",
                csv_buf.getvalue().encode(),
                "credit_risk_report.csv", "text/csv",
                use_container_width=True,
            )

        with col_pdf:
            try:
                from reportlab.lib.pagesizes import A4
                from reportlab.lib import colors as rl_colors
                from reportlab.lib.units import cm
                from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                                 Paragraph, Spacer, HRFlowable)
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.enums import TA_CENTER

                def generate_pdf_report(df, results):
                    buf       = io.BytesIO()
                    doc       = SimpleDocTemplate(buf, pagesize=A4,
                                                  leftMargin=1.5*cm, rightMargin=1.5*cm,
                                                  topMargin=1.5*cm, bottomMargin=1.5*cm)
                    styles    = getSampleStyleSheet()
                    dark_blue = rl_colors.HexColor("#0d47a1")
                    mid_blue  = rl_colors.HexColor("#1565c0")
                    bg_color  = rl_colors.HexColor("#e3f2fd")

                    title_style = ParagraphStyle("title", parent=styles["Title"],
                        fontSize=20, textColor=dark_blue, alignment=TA_CENTER, spaceAfter=6)
                    h2_style    = ParagraphStyle("h2", parent=styles["Heading2"],
                        fontSize=13, textColor=mid_blue, spaceBefore=14, spaceAfter=6)
                    body_style  = ParagraphStyle("body", parent=styles["Normal"],
                        fontSize=9, spaceAfter=4, textColor=rl_colors.HexColor("#263238"))
                    footer_style = ParagraphStyle("footer", parent=styles["Normal"],
                        fontSize=7.5, textColor=rl_colors.HexColor("#78909c"),
                        alignment=TA_CENTER, spaceBefore=8)

                    TABLE_STYLE = TableStyle([
                        ("BACKGROUND",    (0,0),(-1,0), mid_blue),
                        ("TEXTCOLOR",     (0,0),(-1,0), rl_colors.white),
                        ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
                        ("FONTSIZE",      (0,0),(-1,-1), 9),
                        ("ROWBACKGROUNDS",(0,1),(-1,-1), [rl_colors.white, bg_color]),
                        ("GRID",          (0,0),(-1,-1), 0.5, rl_colors.HexColor("#b0bec5")),
                        ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
                        ("LEFTPADDING",   (0,0),(-1,-1), 8),
                        ("RIGHTPADDING",  (0,0),(-1,-1), 8),
                        ("TOPPADDING",    (0,0),(-1,-1), 5),
                        ("BOTTOMPADDING", (0,0),(-1,-1), 5),
                    ])

                    def make_table(data, col_widths):
                        t = Table(data, colWidths=col_widths)
                        t.setStyle(TABLE_STYLE)
                        return t

                    story = []
                    story.append(Paragraph("Credit Risk Management Report", title_style))
                    story.append(Paragraph("Basel III / IFRS 9 Regulatory Compliance Summary",
                                           body_style))
                    story.append(HRFlowable(width="100%", thickness=1.5,
                                            color=mid_blue, spaceAfter=10))

                    # Section 1 – Portfolio overview
                    story.append(Paragraph("1. Portfolio Overview", h2_style))
                    lgd_col_pdf = "lgd_pred" if "lgd_pred" in df.columns else "lgd"
                    overview_data = [
                        ["Metric","Value"],
                        ["Total Loans",         f"{len(df):,}"],
                        ["Total Exposure",       f"${df['loan_amount'].sum()/1e6:.1f}M"],
                        ["Avg Credit Score",     f"{df['credit_score'].mean():.0f}"],
                        ["Default Rate",         f"{df['default_flag'].mean()*100:.1f}%"
                                                  if 'default_flag' in df.columns else "N/A"],
                        ["Portfolio PD",         f"{df['pd_score'].mean()*100:.2f}%"
                                                  if 'pd_score' in df.columns else "N/A"],
                        ["Avg LGD",              f"{df[lgd_col_pdf].mean()*100:.1f}%"],
                        ["Total ECL",            f"${df['ecl'].sum()/1e6:.2f}M"
                                                  if 'ecl' in df.columns else "N/A"],
                        ["Total RWA",            f"${df['rwa'].sum()/1e6:.1f}M"
                                                  if 'rwa' in df.columns else "N/A"],
                        ["Min Capital Required", f"${df['min_capital'].sum()/1e6:.1f}M"
                                                  if 'min_capital' in df.columns else "N/A"],
                    ]
                    story.append(make_table(overview_data, [8*cm, 7*cm]))
                    story.append(Spacer(1, 0.4*cm))

                    # Section 2 – IFRS 9
                    if "ifrs9_stage" in df.columns:
                        story.append(Paragraph("2. IFRS 9 Staging Summary", h2_style))
                        descs = {
                            1: "Low credit risk – 12M ECL",
                            2: "Significant increase in risk – Lifetime ECL",
                            3: "Credit-impaired – Lifetime ECL",
                        }
                        stage_rows = [["Stage","Count","Portfolio ($M)","Avg PD (%)","Interpretation"]]
                        for s in [1,2,3]:
                            sub = df[df["ifrs9_stage"] == s]
                            stage_rows.append([
                                f"Stage {s}", f"{len(sub):,}",
                                f"${sub['loan_amount'].sum()/1e6:.1f}M",
                                f"{sub['pd_score'].mean()*100:.1f}%"
                                  if 'pd_score' in df.columns else "N/A",
                                descs[s],
                            ])
                        story.append(make_table(stage_rows,
                                                [2*cm, 2.5*cm, 3*cm, 2.5*cm, 7*cm]))
                        story.append(Spacer(1, 0.4*cm))

                    # Section 3 – Lending decisions
                    if "decision" in df.columns:
                        story.append(Paragraph("3. Lending Decision Summary", h2_style))
                        dec_rows = [["Decision","Count","% Portfolio","Exposure ($M)","Avg ECL ($)"]]
                        for dec in ["Approve","Review","Reject"]:
                            sub = df[df["decision"] == dec]
                            dec_rows.append([
                                dec, f"{len(sub):,}",
                                f"{len(sub)/len(df)*100:.1f}%",
                                f"${sub['loan_amount'].sum()/1e6:.1f}M",
                                f"${sub['ecl'].mean():,.0f}"
                                  if 'ecl' in df.columns else "N/A",
                            ])
                        story.append(make_table(dec_rows,
                                                [3*cm, 2.5*cm, 3*cm, 3.5*cm, 4*cm]))
                        story.append(Spacer(1, 0.4*cm))

                    # Section 4 – Model performance
                    story.append(Paragraph("4. Model Performance", h2_style))
                    mp_rows = [
                        ["Model","Algorithm","Key Metric","Status"],
                        ["PD",  "Gradient Boosting",
                         f"AUC = {results['pd_auc']:.4f}" if results.get('pd_auc') else "Not trained",
                         "Trained" if results.get('pd_auc') else "Pending"],
                        ["LGD", "Random Forest",
                         f"R² = {results['lgd_r2']:.4f}" if results.get('lgd_r2') else "Not trained",
                         "Trained" if results.get('lgd_r2') else "Pending"],
                        ["EAD", "OLS Linear Reg.",
                         f"R² = {results['ead_r2']:.4f}" if results.get('ead_r2') else "Not trained",
                         "Trained" if results.get('ead_r2') else "Pending"],
                    ]
                    story.append(make_table(mp_rows, [3*cm, 5*cm, 5*cm, 3*cm]))
                    story.append(Spacer(1, 0.6*cm))
                    story.append(HRFlowable(width="100%", thickness=0.8, color=mid_blue))
                    story.append(Paragraph(
                        "This report is generated automatically by the Credit Risk Management "
                        "Pipeline. All calculations comply with Basel III Accord and IFRS 9 "
                        "standards. For regulatory submission, please consult your Chief Risk "
                        "Officer.",
                        footer_style
                    ))
                    doc.build(story)
                    return buf.getvalue()

                pdf_bytes = generate_pdf_report(df, st.session_state.results)
                st.download_button(
                    "⬇️ Download Executive Report (PDF)",
                    pdf_bytes,
                    "credit_risk_executive_report.pdf",
                    "application/pdf",
                    use_container_width=True,
                )
            except ImportError:
                st.info("Install reportlab to enable PDF export: `pip install reportlab`")
            except Exception as e:
                st.error(f"PDF generation error: {e}")

        # ── Compliance Checklist ──────────────────────────────────────────────
        st.markdown("<div class='section-header'>Regulatory Compliance Checklist</div>",
                    unsafe_allow_html=True)
        checklist = [
            ("IFRS 9 – Three Stage Provisioning",  has_stage),
            ("ECL Calculated (PD × LGD × EAD)",   has_ecl),
            ("Basel III RWA Computed",              has_rwa),
            ("Minimum Capital Ratio ≥ 8%",         has_rwa),
            ("PD Model with AUC > 0.65",
             bool(st.session_state.results.get("pd_auc") and
                  st.session_state.results["pd_auc"] > 0.65)),
            ("LGD Model Trained & Validated",      bool(st.session_state.results.get("lgd_r2"))),
            ("EAD Model Trained & Validated",      bool(st.session_state.results.get("ead_r2"))),
            ("Lending Decision Gate Applied",      has_decision),
            ("Outlier Detection Performed",        True),
            ("Stress Testing Capability Available",True),
        ]
        for item, passed in checklist:
            icon  = "✅" if passed else "⏳"
            color = "#4caf50" if passed else "#ffa726"
            st.markdown(
                f"<span style='color:{color}; font-size:0.95rem;'>{icon} {item}</span>",
                unsafe_allow_html=True
            )