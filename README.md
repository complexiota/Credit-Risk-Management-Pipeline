# 🏦 Credit Risk Management Pipeline (PD · LGD · EAD)

[![Python Version](https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/ML%20Library-scikit--learn-F7931E.svg?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Regulatory Compliance](https://img.shields.io/badge/Compliance-Basel%20III%20%7C%20IFRS%209-005A9C.svg?style=flat-square)](https://www.bis.org/bcbs/basel3.htm)

An end-to-end regulatory-compliant credit risk quantification engine and interactive dashboard. This system models the three pillars of credit risk (**Probability of Default (PD)**, **Loss Given Default (LGD)**, and **Exposure at Default (EAD)**) to calculate **Expected Credit Loss (ECL)** under IFRS 9 guidelines and determines **Risk-Weighted Assets (RWA)** and minimum capital requirements under Basel III rules.

---

## 📖 Table of Contents
1. [Key Features](#-key-features)
2. [Architecture & Pipeline Flow](#-architecture--pipeline-flow)
3. [Module Breakdown](#-module-breakdown)
4. [Mathematical & Regulatory Framework](#-mathematical--regulatory-framework)
5. [Tech Stack](#-tech-stack)
6. [Getting Started](#-getting-started)
7. [Design Patterns & Best Practices](#-design-patterns--best-practices)

---

## 🌟 Key Features

*   **Interactive Streamlit Dashboard:** Custom dark-themed executive interface for profiling, modeling, and stress testing.
*   **Three-Pillar Risk Modeling:** Independent modeling pipelines for PD (classification), LGD (fractional regression), and EAD (dollar-value regression).
*   **IFRS 9 Stage Classification:** 3-stage provisioning engine dynamically tracking days past due (DPD) and credit rating changes.
*   **Basel III Capital Adequacy Calculator:** Auto-assigns risk weights by asset class to compute RWA, Minimum Capital requirements, and Tier 1 capital conservation buffers.
*   **Advanced Scenario Stress Testing:** Real-time multipliers for PD and LGD with automated waterfall liquidity impact analysis.
*   **Automated Exporting:** Generates professional board-ready PDF compliance reports and CSV audit trails.

---

## 📐 Architecture & Pipeline Flow

The system processes data sequentially through five logical modules. The output of each step is persisted in the application session state to build a reliable risk pipeline.

```mermaid
flowchart TD
    A["📊 Ingestion & EDA\n(Clean & Profile)"] --> B["⚙️ Feature Engineering\n(Derive Risk Ratios)"]
    B --> C["🤖 Model Training\n(PD, LGD, EAD Models)"]
    C --> D["🏛️ Regulatory Calculations\n(ECL, RWA, Capital & Decisions)"]
    D --> E["📋 Executive Summary\n(PDF/CSV Reports & Board Audit)"]
```

---

## 📦 Module Breakdown

### 1. Data Ingestion & Exploratory Analysis
*   **Flexible Data Loading:** Supports custom portfolio CSV uploads or automatic synthetic dataset generation modeling standard loan variables.
*   **Statistical Profiling:** Computes summary statistics including skewness, kurtosis, and missing value ratios.
*   **Visualizations:** Interactive distributions (histograms/box plots) overlaid by default status, Pearson correlation heatmaps, and IQR-based outlier detection with clean-up utilities.

### 2. Feature Engineering
Transforms raw borrower characteristics into predictive credit risk metrics:
*   `loan_to_income` (LTI) & `collateral_coverage`
*   Estimated monthly loan amortization payments (`monthly_payment_est`)
*   `payment_to_income` (PTI) debt burden ratio
*   `risk_score_composite` (weighted combination of Credit Score, DTI, LTI, and late payments)
*   Quantization & binning for credit ratings and loan sizes.

### 3. Model Training Engine
Trains and evaluates three separate predictive models:
*   **Probability of Default (PD):** Implements *Logistic Regression* or *Gradient Boosting Classifier* to predict binary defaults. Evaluated with ROC-AUC, 5-fold cross-validation, and Gini Coefficient.
*   **Loss Given Default (LGD):** Implements *Random Forest Regressor* or *Linear Regression* to predict recovery percentages. Evaluated with R² and RMSE.
*   **Exposure at Default (EAD):** Implements *Linear Regression (OLS)* to estimate potential exposure at default. Evaluated with R² and RMSE.

### 4. Regulatory Calculations
*   **ECL Quantification:** Applies `ECL = PD × LGD × EAD`.
*   **IFRS 9 Staging:** Automatically assigns Stage 1 (12-month ECL), Stage 2 (Lifetime ECL), or Stage 3 (Credit Impaired Lifetime ECL) based on payment history and credit degradation.
*   **Basel III RWA:** Assigns regulatory risk weights (Mortgage: 35%, Education: 50%, Auto/Personal: 75%, Business: 100%) to calculate RWA and capital buffers.
*   **Lending Decisions:** Rule-based approval matrix classifying loans into *Approve*, *Review*, or *Reject*.
*   **Stress Testing & Liquidity Waterfall:** Simulates macroscopic shock scenarios on PD/LGD to compute capital erosion.

### 5. Executive Summary
*   **Board Metrics:** High-level KPIs presenting total portfolio risk posture, capital requirements, and approval rates.
*   **PDF/CSV Generator:** Compiles a multi-page professional PDF report featuring chart components, model parameters, and compliance checklists.
*   **Compliance Verification:** Automated 10-point checklist ensuring models align with regulatory limits.

---

## 🔬 Mathematical & Regulatory Framework

### 1. Expected Credit Loss (ECL)
$$\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}$$
*   **Stage 1 (Performing):** DPD < 30 days. Uses 12-Month ECL: $\text{ECL}_{12M} = 0.12 \times \text{ECL}$.
*   **Stage 2 (Underperforming):** DPD 30-89 days or credit score drop $\le -50$. Uses Lifetime ECL.
*   **Stage 3 (Non-Performing):** DPD $\ge 90$ days or PD $\ge 30\%$. Credit-impaired Lifetime ECL.

### 2. Basel III Risk-Weighted Assets & Capital Adequacy
$$\text{RWA} = \text{EAD} \times \text{Risk Weight}$$
*   **Minimum Capital Requirement (Pillar 1):** $8\% \times \text{RWA}$
*   **Tier 1 Capital Requirement:** $6\% \times \text{RWA}$
*   **Capital Conservation Buffer (CCoB):** $2.5\% \times \text{RWA}$

---

## 🛠️ Tech Stack

*   **Front-end Framework:** [Streamlit](https://streamlit.io/) (Wide Layout)
*   **Scientific Computing & ML:** [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/)
*   **Data Visualization:** [Plotly](https://plotly.com/) (Graph Objects & Express)
*   **Document Generation:** [ReportLab](https://www.reportlab.com/) (PDF engine)

---

## 🚀 Getting Started

### 📋 Prerequisites
Ensure you have Python 3.8 or higher installed on your system.

### 💻 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/complexiota/Credit-Risk-Management-Pipeline.git
   cd Credit-Risk-Management-Pipeline
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install the required packages:**
   ```bash
   pip install streamlit pandas numpy scipy scikit-learn plotly reportlab
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run RiskAnalysis.py
   ```

5. Open your browser and navigate to `http://localhost:8501`.

---

## 💡 Design Patterns & Best Practices

*   **State Persistence:** Preserves active data states across navigation menus via `st.session_state` preventing computation loss.
*   **Caching Performance:** Uses `@st.cache_data` for synthetic data generation to optimize dashboard responsiveness.
*   **Consistent Theme:** Built-in standard `PLOTLY_THEME` dictionary applied dynamically to all 20+ plots.
*   **Defensive Programming:** Implements robust step guards verifying parent page prerequisites are met before processing downstream columns.
