# 🏦 Credit Risk Management Pipeline — Complete Project Walkthrough

## 1. What This Project Does

This is an **end-to-end Credit Risk Quantification System** built as a single-file Streamlit web application ([RiskAnalysis.py](file:///c:/FInance_Project/CredictRisk(PD_LGD_EAD)/RiskAnalysis.py)). It simulates a real-world bank's internal risk engine that:

- Ingests a loan portfolio (real CSV or synthetic data)
- Profiles and cleans the data
- Engineers predictive risk features
- Trains ML models to estimate **PD**, **LGD**, and **EAD**
- Applies **Basel III** and **IFRS 9** regulatory formulas
- Makes automated lending decisions (Approve / Review / Reject)
- Generates board-level executive reports (CSV + PDF)

> [!IMPORTANT]
> The three pillars — **PD × LGD × EAD = Expected Credit Loss (ECL)** — form the foundation of modern credit risk management under international banking regulations.

---

## 2. Project Structure

| Item | Detail |
|------|--------|
| **File** | `RiskAnalysis.py` (1,329 lines, ~75 KB) |
| **Framework** | Streamlit (wide layout, dark theme) |
| **Visualization** | Plotly (interactive charts) |
| **ML Library** | scikit-learn |
| **PDF Export** | reportlab (optional) |
| **Total Modules** | **5 pages/stages** (see Section 4) |
| **Total ML Algorithms** | **4 algorithms** (see Section 5) |
| **Modeling Types** | **2 types** — Binary Classification + Regression |

---

## 3. How The Pipeline Works (End-to-End Flow)

```mermaid
flowchart LR
    A["📊 Page 1\nData Ingestion\n& EDA"] --> B["⚙️ Page 2\nFeature\nEngineering"]
    B --> C["🤖 Page 3\nModel Training\nPD · LGD · EAD"]
    C --> D["🏛️ Page 4\nRegulatory\nCalculations"]
    D --> E["📋 Page 5\nExecutive\nSummary"]
```

**Step-by-step:**

1. **Session State Init** → The app initializes `st.session_state` with keys: `page`, `df` (dataframe), `models` (trained models), `results` (metrics).
2. **Data Load** → User uploads CSV or generates synthetic data → stored in `st.session_state.df`.
3. **EDA** → Summary statistics, distributions, correlations, and outlier detection run on the raw data.
4. **Feature Engineering** → New columns (ratios, composite scores, encoded categoricals) are appended to `df`.
5. **Model Training** → Features are scaled with `StandardScaler`, split with `train_test_split`, and 3 separate models are trained. Predictions (`pd_score`, `lgd_pred`, `ead_pred`) are written back to `df`.
6. **Regulatory Calculations** → `ECL = PD × LGD × EAD` is computed. IFRS 9 staging, Basel III RWA, capital requirements, and lending decisions are all derived.
7. **Executive Summary** → All metrics are consolidated into a dashboard with downloadable CSV/PDF reports.

---

## 4. Detailed Module Breakdown (5 Modules)

### Module 1 — Data Ingestion & EDA (Lines 195–341)

**Purpose:** Load data and understand its characteristics.

| Feature | How It Works |
|---------|-------------|
| **Data Input** | Upload a CSV or generate synthetic data (500–5,000 records) via `generate_dataset()` |
| **Synthetic Generator** | Uses `np.random` with lognormal, beta, gamma, Poisson distributions to create realistic loan data |
| **Dataset Preview** | Shows first 10 rows with optional full-dataset toggle |
| **KPI Row** | Displays Total Loans, Portfolio Value, Avg Credit Score, Default Rate, Avg LGD |
| **Summary Statistics** | Auto-calculates mean, std, skewness, kurtosis, missing % for all numeric columns |
| **Distribution Tab** | Interactive histograms + box plots; overlay by default status |
| **Correlation Tab** | Pearson correlation heatmap (RdBu colorscale) |
| **Outlier Detection Tab** | IQR-based method with adjustable multiplier (1.0–3.0); scatter plot with bounds; one-click removal |

**Synthetic Data Features Generated (13 columns):**
`age`, `income`, `loan_amount`, `loan_term`, `credit_score`, `debt_to_income`, `employment_years`, `num_late_payments`, `collateral_value`, `loan_purpose`, `region`, `interest_rate`, `default_flag`, `lgd`, `ead`, `days_past_due`, `score_change`

---

### Module 2 — Feature Engineering (Lines 346–441)

**Purpose:** Transform raw data into model-ready predictors.

**5 Derived Features Created:**

| Feature | Formula | Purpose |
|---------|---------|---------|
| `loan_to_income` | `loan_amount / income` | Measures borrowing relative to earning |
| `collateral_coverage` | `collateral_value / loan_amount` | How well the loan is secured |
| `monthly_payment_est` | Amortization formula using rate, term, amount | Estimated monthly obligation |
| `payment_to_income` | `monthly_payment / (income / 12)` | Monthly burden ratio |
| `risk_score_composite` | Weighted blend: 40% credit score + 30% DTI + 20% LTI + 10% late payments | Single risk indicator (0 = safe, 1 = risky) |

**Bucketing & Encoding:**
- `credit_score_band` → 5 categories: Very Poor, Fair, Good, Very Good, Exceptional
- `loan_size_bucket` → 5 categories: Micro, Small, Medium, Large, Jumbo
- `LabelEncoder` applied to: `loan_purpose`, `region`, `credit_score_band`, `loan_size_bucket`

**Visualizations:** Feature-Default correlation bar chart, Risk Score distribution by default status.

---

### Module 3 — Model Training (Lines 446–709)

**Purpose:** Train 3 ML models — one for each risk pillar.

#### 3a. PD Model (Probability of Default) — Classification

| Aspect | Detail |
|--------|--------|
| **Target** | `default_flag` (binary: 0 or 1) |
| **Algorithms** | Logistic Regression OR Gradient Boosting Classifier |
| **Preprocessing** | `StandardScaler` → `train_test_split` (stratified) |
| **Evaluation** | ROC-AUC, 5-fold Cross-Validation AUC, Gini Coefficient |
| **Visualizations** | ROC Curve, PD Score Distribution by label, Feature Importance |
| **Output** | `pd_score` column (0.0–1.0 probability) added to `df` |

#### 3b. LGD Model (Loss Given Default) — Regression

| Aspect | Detail |
|--------|--------|
| **Target** | `lgd` (continuous: 0.001–0.999) |
| **Algorithms** | Random Forest Regressor OR Linear Regression |
| **Evaluation** | RMSE, R² |
| **Visualizations** | Predicted vs Actual scatter, Box plot by Loan Purpose |
| **Output** | `lgd_pred` column added to `df` |

#### 3c. EAD Model (Exposure at Default) — Regression

| Aspect | Detail |
|--------|--------|
| **Target** | `ead` (continuous dollar amount) |
| **Algorithm** | Linear Regression (OLS) |
| **Evaluation** | RMSE, R² |
| **Visualizations** | EAD distribution histogram, EAD vs Loan Amount scatter |
| **Output** | `ead_pred` column added to `df` |

**15 Input Features Used Across All Models:**
`age`, `income`, `loan_amount`, `loan_term`, `credit_score`, `debt_to_income`, `employment_years`, `num_late_payments`, `interest_rate`, `loan_to_income`, `collateral_coverage`, `payment_to_income`, `risk_score_composite`, `loan_purpose_enc`, `region_enc`

---

### Module 4 — Regulatory Calculations (Lines 714–1011)

**Purpose:** Apply banking regulatory frameworks to ML outputs.

#### 4a. ECL Calculation
```
ECL = PD × LGD × EAD
```

#### 4b. IFRS 9 Three-Stage Provisioning

| Stage | Trigger Condition | ECL Treatment |
|-------|-------------------|---------------|
| **Stage 1** | DPD < 30, PD < 10%, score change > -50 | 12-month ECL (`ecl × 0.12`) |
| **Stage 2** | DPD 30–89 OR PD 10–30% OR score drop ≤ -50 | Lifetime ECL |
| **Stage 3** | DPD ≥ 90 OR PD ≥ 30% | Lifetime ECL (credit-impaired) |

#### 4c. Basel III Capital Requirements

| Loan Purpose | Risk Weight |
|-------------|-------------|
| Mortgage | 35% |
| Education | 50% |
| Auto | 75% |
| Personal | 75% |
| Business | 100% |

- **RWA** = `EAD × Risk Weight`
- **Minimum Capital (Pillar 1)** = `RWA × 8%`
- **Tier 1 Capital** = `RWA × 6%`

#### 4d. Lending Decision Engine

| Decision | PD Threshold | ECL/EAD Ratio | IFRS 9 Stage |
|----------|-------------|---------------|--------------|
| **Approve** | < 10% | < 5% | Stage 1 |
| **Review** | 10–25% | 5–15% | Stage 2 |
| **Reject** | ≥ 25% | ≥ 15% | Stage 3 |

*The most conservative signal wins.*

#### 4e. Stress Testing Simulator
- Adjustable PD multiplier (1.0×–3.0×) and LGD multiplier (1.0×–2.0×)
- Recalculates stressed ECL, shows impact on net deployable liquidity

#### 4f. Liquidity Waterfall
```
Net Liquidity = Approved Volume + (50% of Review Volume) − ECL Reserve − Capital Requirement
```

---

### Module 5 — Executive Summary (Lines 1015–1329)

**Purpose:** Board-level reporting and compliance verification.

| Feature | Detail |
|---------|--------|
| **Board KPIs** | 12 metrics across 3 rows (portfolio size, exposure, PD, LGD, ECL, RWA, capital, decisions) |
| **Model Performance Grid** | Table showing algorithm, key metric, RMSE, and training status for all 3 models |
| **PD Heatmap** | Average PD by Loan Purpose × Region (5×5 matrix) |
| **Full Risk Table** | Loan-level data with all computed columns (top 100 rows) |
| **CSV Download** | Full risk report as CSV |
| **PDF Download** | Professional multi-section PDF via `reportlab` (Portfolio Overview, IFRS 9 Staging, Lending Decisions, Model Performance) |
| **Compliance Checklist** | 10-item regulatory checklist with pass/fail status |

---

## 5. Algorithms & Modeling Summary

### Total Algorithms: 4

| # | Algorithm | Library | Model | Type |
|---|-----------|---------|-------|------|
| 1 | **Logistic Regression** | `sklearn.linear_model` | PD | Classification |
| 2 | **Gradient Boosting Classifier** | `sklearn.ensemble` | PD | Classification |
| 3 | **Random Forest Regressor** | `sklearn.ensemble` | LGD | Regression |
| 4 | **Linear Regression (OLS)** | `sklearn.linear_model` | LGD & EAD | Regression |

### Modeling Types: 2

| Type | Used For | Output |
|------|----------|--------|
| **Binary Classification** | PD Model | Probability score (0.0–1.0) |
| **Regression** | LGD & EAD Models | Continuous value (fraction or dollar amount) |

### Evaluation Metrics Used: 5

| Metric | Applied To | Purpose |
|--------|-----------|---------|
| ROC-AUC | PD | Discrimination power |
| Cross-Validation AUC | PD | Generalization check |
| Gini Coefficient | PD | `2×AUC − 1`, industry standard |
| RMSE | LGD, EAD | Prediction error magnitude |
| R² | LGD, EAD | Variance explained |

---

## 6. Technology Stack

| Layer | Technology |
|-------|-----------|
| **UI Framework** | Streamlit (wide layout, custom dark CSS) |
| **Charting** | Plotly (Graph Objects + Express) |
| **ML** | scikit-learn |
| **Data** | Pandas, NumPy |
| **Statistics** | SciPy |
| **PDF Reports** | reportlab (optional) |
| **Preprocessing** | StandardScaler, LabelEncoder |

---

## 7. Key Design Patterns

- **Session State Persistence** — All data, models, and results survive page navigation via `st.session_state`
- **Cached Data Generation** — `@st.cache_data` ensures synthetic data is generated only once per parameter set
- **Defensive Column Checks** — Every module checks for required columns before processing (e.g., `if "pd_score" not in df.columns`)
- **Consistent Plotly Theme** — A shared `PLOTLY_THEME` dict and `LEGEND_STYLE` ensure visual consistency across all 20+ charts
- **Progressive Pipeline** — Each page builds on the previous one's output, enforcing a logical workflow order

---

## 8. Chart & Visualization Count

The project renders **20+ interactive Plotly visualizations**:

| Module | Charts |
|--------|--------|
| EDA | Histogram + Box plot, Default-overlay histogram, Correlation heatmap, Outlier scatter |
| Feature Engineering | Feature-Default correlation bar, Risk score distribution |
| Model Training | ROC curve, PD score distribution, Feature importance bar, LGD predicted-vs-actual, LGD by purpose box, EAD distribution, EAD vs loan scatter |
| Regulatory | ECL pie by purpose, ECL bar by region, ECL waterfall, IFRS 9 stage comparison bar, RWA & capital bar, Capital structure pie, Decision sunburst, Liquidity waterfall |
| Executive Summary | PD heatmap (purpose × region) |

---

## 9. Regulatory Compliance Coverage

| Standard | Implementation |
|----------|---------------|
| **IFRS 9** | Three-stage provisioning, 12-month vs lifetime ECL |
| **Basel III Pillar 1** | Risk-weighted assets, 8% minimum capital ratio |
| **Basel III CCoB** | 2.5% Capital Conservation Buffer calculated |
| **Tier 1 / Tier 2** | Capital structure split (6% / 2%) |
| **Stress Testing** | Adjustable PD and LGD multipliers for scenario analysis |
