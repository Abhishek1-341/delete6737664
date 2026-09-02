# 🌾 HYPEROPT: Agri-Commodity Spatial & Temporal Arbitrage Platform
> **Accenture Innovation Challenge 2026 | Track: BusinessIntelligence.ai | Team: Hyperopt**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%203.5-brightgreen.svg)](https://ai.google.dev/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%20iTransformer-red.svg)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20Optuna%20%2B%20SHAP-yellow.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Folium-blueviolet.svg)](https://streamlit.io/)

---

## 📌 1. Problem Statement & Context

In India, high-value perishable agri-commodities—such as **Tomatoes, Onions, Potatoes, Green Chillies, Garlic, and Ginger**—experience severe price volatility and post-harvest supply chain inefficiencies:
- **Asymmetric Price Spreads:** Significant price gaps exist between farmgate APMC mandis (e.g., Nashik, Lasalgaon, Kolar) and terminal metro consumption centers (e.g., Azadpur Delhi, Vashi Mumbai) or export gateways (Dubai, Singapore, Colombo).
- **Thermal Decay & Transport Losses:** Road congestion (e.g., NH-44 delays) combined with summer heatwaves (40–44°C) cause severe transit spoilage (frequently 8–18%).
- **Complex Strategic Decisions:** Agribusinesses lack quantitative decision tools to balance **immediate transport** against **cold-storage holding** for future price appreciation.

---

## 💡 2. The Hyperopt Solution: Dual Arbitrage Intelligence

**Hyperopt** is an enterprise intelligence-to-action platform providing decision support across two core arbitrage levers:

1. **Spatial Price Arbitrage (SAS):** Procuring commodities at low-cost farmgate mandis and routing them via refrigerated reefer chains to high-margin metro wholesale hubs or international export markets.
   $$\text{SAS} = \text{Price}_{\text{destination}} - \text{Price}_{\text{origin}} - \text{Freight Logistics Cost}$$

2. **Temporal Price Arbitrage (TAS):** Holding inventory in local Controlled Atmosphere (CA) cold storage facilities for $\tau$ days to capture forward price appreciation, net of refrigeration electricity tariffs and biophysical decay losses.
   $$\text{TAS} = \hat{\text{Price}}_{t+\tau} - \text{Price}_t - (\tau \times \text{Daily Storage Cost}) - (\text{Decay Write-Down})$$

### 📊 Spatial vs. Temporal Arbitrage Decision Framework

```mermaid
flowchart LR
    A["Harvest at Origin Mandi"] --> B{"Evaluate:<br/>TAS > SAS ?"}
    B -- "YES (TAS > SAS)" --> C["Temporal Arbitrage<br/>Hold in CA Cold Storage (tau days)"]
    B -- "NO (SAS >= TAS)" --> D["Spatial Arbitrage<br/>Dispatch Reefer to Metro / Export"]
    C --> E["Sell at Forward Peak Realization"]
    D --> F["Sell at Instant Wholesale Spread"]
```

---

## 🏛️ 3. Core Architectural Principle: The Dual-Engine Paradigm

In strict compliance with the competition mandate:
> *"The LLM should not be treated as the source of quantitative truth. Teams should explicitly demonstrate when they use deterministic logic, SQL, business rules, statistics, traditional ML, causal inference, retrieval or LLMs—and why."*

```mermaid
flowchart TD
    subgraph Data_Layer ["Heterogeneous Data Feeds"]
        D1["APMC Spot Ledger"]
        D2["Farmer Contract Ledger"]
        D3["Cold Chain IoT Telemetry"]
        D4["Macro Weather Ledger"]
        D5["Export Maritime Ledger"]
        D6["News Feed Bulletins"]
    end

    subgraph Non_LLM_Engine ["Non-LLM Deterministic & Predictive Engine"]
        M1["LP Procurement Optimizer (SciPy)"]
        M2["Biophysical Arrhenius Decay Model"]
        M3["PVM Margin Variance Decomposition"]
        M4["SPC 3-Sigma Anomaly Detector"]
        M5["XGBoost + Optuna + SHAP Engine"]
        M6["PyTorch iTransformer Deep Learning"]
    end

    subgraph Agentic_Layer ["LangGraph Agentic Orchestration Layer"]
        A1["Confidence Gate (Freshness + IoT + R2)"]
        A2["Abstention Node (<0.65 Confidence)"]
        A3["Parallel Jury (Agents A, B, C)"]
        A4["Red-Team Critic Agent"]
        A5["Judge Synthesizer (Consensus & 7-Pt Card)"]
        A6["5-Persona RBAC Translation"]
    end

    subgraph Presentation_Layer ["Streamlit Enterprise UI"]
        U1["1_Executive_Overview.py"]
        U2["2_Deep_Dive_Workbench.py"]
    end

    Data_Layer --> Non_LLM_Engine
    Non_LLM_Engine --> Agentic_Layer
    Agentic_Layer --> Presentation_Layer
```

---

## 👥 4. Enterprise Business Structure & 5-Persona Workflows

Hyperopt models an integrated agribusiness enterprise led by a **CEO** and **four functional department managers**. Each role receives a tailored operational view with **Role-Based Access Control (RBAC)** and column-level masking:

```mermaid
flowchart TD
    CEO["Chief Executive Officer (CEO)<br/>Enterprise EBITDA, Strategy & Jury Consensus"]
    
    CEO --> PROC["Procurement Manager<br/>Farmgate Mandis, Brix Quality & Farmer Contracts"]
    CEO --> TRANS["Transportation Manager<br/>Reefer IoT Telemetry, NH-44 Transit & Spoilage"]
    CEO --> STOR["Storage Manager<br/>CA Cold Storage, Holding Days & Decay Curves"]
    CEO --> DIST["Distribution Manager<br/>Metro Wholesale Spreads & Dubai/Singapore CIF"]
```

### 📋 5-Persona RBAC Matrix & Responsibilities

| Persona | Operational Mandate | Visible Data Domains | Column Masking (`[RESTRICTED]`) |
| :--- | :--- | :--- | :--- |
| **CEO** | Enterprise EBITDA yield, capital allocation, export distribution, and jury consensus voting. | All enterprise financial metrics (`*`) | None (Full Visibility) |
| **Procurement Mgr** | Farmgate sourcing, quality/Brix standards, and farmer default penalty mitigation. | Spot prices, contract floor prices, Brix level, moisture %, fulfillment ratio | Freight rates, ocean CIF margins, export realizations |
| **Transportation Mgr** | Reefer fleet logistics, transit dwell times, and highway spoilage minimization. | Transit hours, cabin temp (°C), RH%, fuel costs, spoilage loss % | Mandi farmgate margins, contract floor prices, export CIF prices |
| **Storage Mgr** | Shelf-life preservation in CA facilities and refrigeration electricity overhead. | Storage occupancy, holding days ($\tau$), energy costs, Arrhenius decay curves | Logistics freight contracts, upstream farmer contracts |
| **Distribution Mgr** | Wholesale sales realization and export shipments (Dubai, Singapore, Colombo). | Metro wholesale prices, FOB/CIF rates, export margins, customs lead times | Upstream farmer contract costs and floor prices |

---

## 🧠 5. Machine Learning & Deep Learning Forecasting Suite

### 5.1 XGBoost Forecasting & SHAP TreeExplainer Attribution
- **Feature Pipeline:** Lags (1, 2, 3, 7, 14, 21, 30 days), rolling means/volatilities, arrival volume momentum, and macro weather covariates ($T_{\max}$, rainfall, heatwave index).
- **Optuna Hyperparameter Optimization:** Automates Bayesian tuning of tree depth, learning rate, and regularizations ($\alpha, \lambda$) using $R^2$ and RMSE objectives.
- **30-Day Recursive Trajectory:** Forward multi-step recursive forecasting with 80% and 95% expanding confidence interval bands.
- **SHAP TreeExplainer Attribution:** Calculates exact **Rupee-per-Quintal (₹/Qtl)** contributions per feature to explain why prices move.
- **Permutation Feature Importance (PFI):** Quantifies global feature importance by measuring performance drop upon feature shuffling.

### 5.2 PyTorch Inverted Transformer (iTransformer) Deep Learning Engine
Unlike standard time-series Transformers that tokenize temporal time-steps, the **iTransformer** embeds each individual variate channel (Price, Arrivals, $T_{\max}$, Rainfall, Heatwave Index) as an independent series token:

```mermaid
flowchart TD
    subgraph Inputs ["Multivariate Series Channels"]
        V1["Modal Price (Lookback L=30)"]
        V2["Arrivals MT (Lookback L=30)"]
        V3["Temperature T_max (Lookback L=30)"]
        V4["Heatwave Index (Lookback L=30)"]
    end

    subgraph Embedding ["Variate Embedding Tokens"]
        E1["Token h1"]
        E2["Token h2"]
        E3["Token h3"]
        E4["Token h4"]
    end

    subgraph Attention ["Cross-Variate Self-Attention"]
        ATTN["Multi-Head Variate Self-Attention<br/>Learns cross-channel interactions (e.g. Heatwave -> Price)"]
    end

    subgraph Output ["Projection Head"]
        OUT["30-Day Forward Multivariate Price Trajectory"]
    end

    V1 --> E1
    V2 --> E2
    V3 --> E3
    V4 --> E4
    E1 & E2 & E3 & E4 --> ATTN
    ATTN --> OUT
```

- **Cross-Variate Attention Heatmap:** Generates a $5 \times 5$ attention matrix revealing how weather and arrival channels drive commodity prices.
- **Channel Permutation Sensitivity:** Measures forecast drift in ₹/Qtl when individual exogenous channels are perturbed.

---

## 🤖 6. Multi-Agent Deliberation & LangGraph Workflow

Hyperopt implements an agentic orchestration pipeline built on **LangGraph** with a 3-tier model routing strategy:

```mermaid
flowchart LR
    Ingest["Ingest Node<br/>Ledgers + Math"] --> Gate{"Confidence<br/>Gate >= 0.65?"}
    
    Gate -- "NO (<0.65)" --> Abstain["Abstention Node<br/>Halt & Alert User"]
    
    Gate -- "YES (>=0.65)" --> J1["Agent A (Spatial)"]
    Gate -- "YES (>=0.65)" --> J2["Agent B (Storage)"]
    Gate -- "YES (>=0.65)" --> J3["Agent C (Contract)"]
    
    J1 & J2 & J3 --> Critic["Red-Team Critic<br/>Biophysical Audit"]
    Critic --> Judge["Judge Synthesizer<br/>Consensus & 7-Pt Card"]
    
    Judge & Abstain --> RBAC["Persona Translation<br/>RBAC Masking"]
```

### 6.1 Multi-Tiered LLM Routing Strategy
- **Tier 1 (`gemini-3.5-flash-lite`) [$<$100ms]:** Intent parsing, UI query routing, and automated confidence gatekeeping.
- **Tier 2 (`gemini-3.5-flash`) [$<$800ms]:** Parallel generator jury (Agents A, B, C), red-team risk auditing, and persona briefings.
- **Tier 3 (`gemini-3.1-pro-preview` / `gemini-3.5-flash`) [$<$2.5s]:** High-stakes executive judging, consensus scoring, and strategic trade-off reconciliation.

### 6.2 The Deliberation Lifecycle
1. **Confidence Gate & Abstention:** Evaluates multi-source reliability ($\text{Conf} = 0.40 \cdot \text{Freshness} + 0.35 \cdot \text{IoT} + 0.25 \cdot R^2$). If $\text{Conf} < 0.65$, automated actions are blocked and a human verification alert is raised.
2. **Parallel Generator Jury:**
   - **Agent A (Spatial Arbitrageur):** Prioritizes immediate inter-state/export transit to capture spatial spreads.
   - **Agent B (Storage Conservator):** Prioritizes local CA cold storage holding to capture temporal price gains ($\text{TAS} > \text{SAS}$).
   - **Agent C (Contract Compliance):** Prioritizes farmer contract fulfillment and side-selling default defense.
3. **Critic Agent (Red-Teaming):** Audits all proposals against biophysical decay limits, highway bottlenecks (NH-44), and export duties.
4. **Judge Synthesizer:** Reconciles trade-offs, computes a **Consensus Score (0–100%)**, and outputs a structured 7-point action card.
5. **Persona RBAC Translation:** Enforces column-level data masking and formats the narrative for the active role.

---

## ⚙️ 7. Deterministic Non-LLM Mathematical Solvers

- **Biophysical Arrhenius Decay Kinetics:** Uses temperature and relative humidity to compute hourly shelf-life decay velocity, grade downgrades, and exact Rupee write-downs during transit and storage.
- **Constrained LP Procurement Solver:** A SciPy linear programming model that minimizes blended procurement costs across APMC spot mandis and contracted farmers while satisfying Grade-A quality constraints (Brix and moisture) and penalizing farmer default risk.
- **PVM Margin Variance Decomposition:** Decomposes margin changes into four orthogonal drivers: market price spreads, logistics fuel surcharges, cold storage holding costs, and biophysical decay losses (guaranteeing exact mathematical reconciliation with zero residual).
- **SPC 3-Sigma Anomaly Detection:** Applies Exponentially Weighted Moving Averages (EWMA) and dynamic 3-Sigma control limits on daily margins to isolate true supply disruptions from seasonal noise.

---

## 🎯 8. Structured 7-Point Enterprise Action Card Example

```json
{
  "Driver": "Correlated Thermal Spike (44°C) & NH-44 Highway Gridlock eroding Nashik-to-Delhi Tomato Margins by 22%",
  "Controllable_Lever": "Procurement Channel Mix & Cold Storage Holding Duration (tau = 10-14 days)",
  "Action": "Activate Forward Contract Volume (FAR-001 & FAR-002) with ₹50/Qtl retention bonus; Divert 70% volume to Nashik CA Cold Storage at 12°C and 30% to Vashi Mumbai short-haul route instead of Delhi road transit.",
  "Expected_Impact": "EBITDA margin preservation of +₹4,850/MT; Spoilage loss reduced from 13.3% to 2.4%; Net Realized Margin restored to ₹6,200/MT.",
  "Owner": "Chief Operating Officer, Procurement Head, & Logistics Manager",
  "Confidence": "HIGH (89% Multi-Agent Consensus, Backed by Arrhenius Biophysics & LP Optimization)",
  "Monitoring_Plan": "Monitor hourly IoT reefer telemetry and Azadpur Mandi arrival recovery via automated 3-Sigma EWMA alerts."
}
```

---

## 🧪 9. Automated Challenge Verification Suite (`verify_scenarios.py`)

Run the complete 5-scenario test suite verifying all competition rubrics:

```bash
python verify_scenarios.py
```

### ✅ Verification Results:
- **Scenario 1 (Multi-Factor KPI Movement):** Decomposes a 22% Tomato margin drop on Nashik-to-Delhi into logistics fuel spikes (53.4%), transit decay (31.1%), and arrival spread (15.5%) with zero residual.
- **Scenario 2 (Low-Confidence Abstention):** Simulates stale port customs data (Freshness = 0.42 < 0.65); Confidence Gate halts dispatch and triggers human verification alert.
- **Scenario 3 (Sparse History Scenario):** Detects $N=4$ sample cold-start on a new commodity (Hass Avocado); safely bypasses ML models in favor of heuristic bounds ($\pm 15\%$).
- **Scenario 4 (RBAC Persona Personalization):** Verifies distinct narratives and masked data views between CEO and Transportation Manager.
- **Scenario 5 (Runtime Telemetry):** Confirms tracking of latency, token counts across model tiers, and estimated cost per insight.

---

## 🚀 10. Installation & Quickstart Guide

### Step 1: Clone Repository & Install Dependencies
```bash
git clone https://github.com/Hyperopt-AI/hyperopt-agri-arbitrage.git
cd hyperopt-agri-arbitrage
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables (`.env`)
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY_1=your_google_gemini_api_key_here
GEMINI_TIER1_MODEL=gemini-3.5-flash-lite
GEMINI_TIER2_MODEL=gemini-3.5-flash
GEMINI_TIER3_MODEL=gemini-3.5-flash
DATABASE_URL=sqlite:///data/hyperopt.db
ENABLE_TELEMETRY=true
```

### Step 3: Populate 180-Day Multi-Cadence Ledger Database
```bash
python data/seed_data.py
```

### Step 4: Run Pytest Test Suite
```bash
python -m pytest tests/test_engine.py
```

### Step 5: Launch Streamlit Enterprise Dashboard
```bash
streamlit run ui/app.py
```

---

## 🏆 11. Rubric Compliance Crosswalk Table

| Evaluation Rubric Criterion | Competition Requirement | Hyperopt Production Implementation |
| :--- | :--- | :--- |
| **Quantitative Source of Truth** | *"LLM should not be treated as source of quantitative truth"* | All optimization, biophysics, PVM decomposition, and forecasting run in pure Python/SciPy/PyTorch. LLM is strictly used for synthesis and translation. |
| **Material KPI Movement** | Detect and decompose material KPI movements across heterogeneous feeds | SPC 3-Sigma Anomaly Detection + Orthogonal PVM Variance Decomposition ($\Delta \text{NRM} = \sum \Delta \text{Drivers}$). |
| **Explainability Suite** | Rank drivers using appropriate analytical methods | TreeExplainer SHAP exact Rupee values ($₹/\text{Qtl}$) + Permutation Feature Importance (PFI) + iTransformer Cross-Variate Attention Heatmaps. |
| **Abstention Under Uncertainty**| Abstain when evidence is insufficient or contradictory | Multi-factor Confidence Gate ($\text{Conf} < 0.65$) blocks automated actions and requests human verification. |
| **Persona-Specific RBAC** | Generate persona-specific narratives and masked views | 5-Persona RBAC Matrix with column-level masking (CEO, Procurement, Transportation, Storage, Distribution). |
| **Practical Action Schema** | Recommends practical actions grounded in business levers | Structured 7-Point Schema: `Driver | Controllable Lever | Action | Expected Impact | Owner | Confidence | Monitoring Plan`. |
| **Feedback Loop** | Mechanism to learn from user feedback | `AnalystFeedbackLedger` SQLite table capturing user overrides, notes, and parameter revisions. |
| **Cost & Latency Telemetry**| Runtime telemetry covering latency, tokens, cost | Custom `TelemetryMiddleware` tracking model calls, tier-wise token usage, latency (ms), and cost ($). |

---
**Developed by Team Hyperopt for the Accenture Innovation Challenge 2026.**
