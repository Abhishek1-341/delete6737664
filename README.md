# 🌾 HYPEROPT: Agri-Commodity Spatial & Temporal Arbitrage Intelligence Platform
> **Accenture Innovation Challenge 2026 | Track: BusinessIntelligence.ai | Team: Hyperopt**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/Agentic%20Framework-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![LLM Tiering](https://img.shields.io/badge/LLM-Google%20Gemini%203.5-brightgreen.svg)](https://ai.google.dev/)
[![ML & DL](https://img.shields.io/badge/ML%2FDL-PyTorch%20%7C%20XGBoost%20%7C%20Optuna%20%7C%20SHAP-red.svg)](https://pytorch.org/)
[![Optimization](https://img.shields.io/badge/Optimization-SciPy%20Linear%20Programming-yellow.svg)](https://scipy.org/)
[![UI](https://img.shields.io/badge/UI-Streamlit%20%7C%20Folium%20%7C%20Plotly-blueviolet.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 1. Executive Summary & Problem Framing

Indian agribusiness enterprises face severe margin volatility across high-value perishable agri-commodities (**Tomatoes, Onions, Potatoes, Green Chillies, Garlic, Ginger**). Agricultural market margins are continually eroded by three compounding bottlenecks:
1. **Asymmetric Spatial Price Spreads:** Sharp price differentials between farmgate APMC mandis (e.g., Nashik, Lasalgaon, Kolar) and terminal metro consumption centers (e.g., Azadpur Delhi, Vashi Mumbai, Kolkata) or international export hubs (Dubai Al Aweer, Singapore Pasir Panjang, Colombo).
2. **Thermal Stress & Biophysical Transit Spoilage:** Post-harvest decay during long-haul reefer transit under highway congestion (e.g., NH-44 delays and 44°C summer heatwaves), degrading Grade-A quality into severe write-downs.
3. **Temporal Storage vs. Spatial Transit Trade-offs:** Complex decisions balancing immediate inter-state dispatch against holding inventory in Controlled Atmosphere (CA) cold storage facilities to capture future forward price appreciation.

### 🏛️ The Dual-Engine Paradigm
In strict compliance with the competition mandate:
> *"The LLM should not be treated as the source of quantitative truth. Teams should explicitly demonstrate when they use deterministic logic, SQL, business rules, statistics, traditional ML, causal inference, retrieval or LLMs—and why."*

**Hyperopt** implements an uncompromised separation of responsibilities:
- **Engine 1: Non-LLM Deterministic & Predictive Engine (Python / SciPy / XGBoost / PyTorch / SQL):** Computes LP procurement optimization, biophysical Arrhenius decay kinetics, SPC 3-Sigma anomaly detection, PVM margin variance decomposition, Optuna-tuned XGBoost with SHAP TreeExplainer attributions, and PyTorch iTransformer cross-variate attention.
- **Engine 2: Multi-Tiered Agentic Orchestration Engine (LangGraph + Google Gemini):** Orchestrates multi-agent adversarial jury deliberation (Spatial Arbitrageur vs. Storage Conservator vs. Contract Specialist), red-team risk auditing, executive judge consensus, data-integrity gatekeeping, and 5-persona RBAC masking.

---

## 🏗️ 2. Comprehensive System Architecture

### Diagram 1: High-Level End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Heterogeneous Data Layer & Governance"]
        S1[("APMC Spot Mandi Ledger<br/>Daily Grain / Prices & Arrivals")]
        S2[("Contract Farming Ledger<br/>Brix, Moisture & Quality")]
        S3[("Cold Chain IoT Telemetry<br/>Hourly Reefer Temp, RH & GPS")]
        S4[("Macro Weather Ledger<br/>T_max, Rainfall & Heatwave")]
        S5[("Export & Maritime Ledger<br/>FOB/CIF Rates & MEP Tariffs")]
        S6["Contextual News Feed<br/>Highway Gridlocks & Policy Shocks"]
        SC["semantic_contract.yaml<br/>Governed Lineage, Formulas & RBAC"]
    end

    subgraph Deterministic_Engine ["2. Non-LLM Deterministic Analytical Engine"]
        LP["Procurement LP Optimizer<br/>SciPy HiGHS Solver"]
        ARR["Biophysical Decay Kinetics<br/>Modified Arrhenius Equation"]
        SPC["Anomaly Detector<br/>EWMA & 3-Sigma SPC Bands"]
        PVM["Variance Decomposition<br/>Price-Volume-Mix & Logistics"]
        XGB["XGBoost Forecasting & SHAP<br/>Optuna + TreeExplainer + PFI"]
        ITR["iTransformer Deep Learning<br/>PyTorch Cross-Variate Attention"]
    end

    subgraph Agentic_Layer ["3. Multi-Tiered LangGraph Orchestration Engine"]
        IG["IngestStateNode"]
        CG{"Confidence Gate<br/>Freshness + IoT + R2"}
        AB["AbstentionNode<br/>Confidence < 0.65"]
        
        subgraph Multi_Agent_Jury ["Parallel Multi-Agent Deliberation Jury"]
            AG_A["Agent A: Spatial Arbitrageur<br/>Gemini 3.5 Flash"]
            AG_B["Agent B: Storage Conservator<br/>Gemini 3.5 Flash"]
            AG_C["Agent C: Contract Compliance<br/>Gemini 3.5 Flash"]
            CR["Critic Red-Teamer<br/>Biophysical & Constraint Audit"]
            JD["Judge Synthesizer<br/>Gemini 3.5 Flash / Pro"]
        end
        
        PR["PersonaTranslationNode<br/>5-Persona RBAC Masking"]
        TEL["Telemetry Middleware<br/>Latency, Tokens & USD Cost"]
        FDB[("Analyst Feedback Ledger<br/>Human Learning Loop")]
    end

    subgraph Presentation_Layer ["4. Modern Streamlit Enterprise UI"]
        P1["1_Executive_Overview.py<br/>KPIs, Alerts, CEO Deliberation Gauge, Corridor Table"]
        P2["2_Deep_Dive_Workbench.py<br/>Geospatial Map, SHAP Waterfall, iTransformer, SAS vs TAS, Action Center"]
    end

    Data_Layer --> Deterministic_Engine
    Deterministic_Engine --> IG
    IG --> CG
    CG -- "Score < 0.65" --> AB
    CG -- "Score >= 0.65" --> AG_A & AG_B & AG_C
    AG_A & AG_B & AG_C --> CR
    CR --> JD
    JD --> PR
    AB --> PR
    PR --> TEL --> Presentation_Layer
    Presentation_Layer --> FDB
    FDB -.-> Deterministic_Engine
```

---

### Diagram 2: LangGraph Stateful Execution & Multi-Agent Deliberation

```mermaid
sequenceDiagram
    autonumber
    actor User as Enterprise User
    participant App as Streamlit UI
    participant Graph as LangGraph StateGraph
    participant Ingest as IngestStateNode
    participant Math as Deterministic Engine
    participant Gate as ConfidenceGateNode
    participant Jury as Parallel Jury Agents
    participant Critic as Red-Team Critic
    participant Judge as Judge Synthesizer
    participant RBAC as PersonaTranslationNode

    User->>App: Select Corridor & Persona (e.g., CEO)
    App->>Graph: invoke(InitialState)
    Graph->>Ingest: Ingest Ledgers & News
    Ingest->>Math: Execute LP, Arrhenius, SPC, PVM, XGBoost & iTransformer
    Math-->>Ingest: Return Exact Rupee Values & Biophysical Metrics
    Ingest->>Gate: Evaluate Multi-Source Reliability
    
    alt Confidence < 0.65 (Stale Customs / Offline Sensor)
        Gate->>RBAC: Route to Abstention (Halt Dispatch)
    else Confidence >= 0.65 (Reliable Evidence)
        Gate->>Jury: Launch Parallel Deliberation (Agents A, B, C)
        par Agent A (Spatial)
            Jury->>Jury: Maximize Spatial Inter-State Spread
        and Agent B (Storage)
            Jury->>Jury: Maximize Temporal Holding & Quality Retention
        and Agent C (Contract)
            Jury->>Jury: Defend Farmer Contracts & Mitigate Default
        end
        Jury->>Critic: Submit All 3 Strategy Proposals
        Critic->>Critic: Audit Biophysical Limits & Highway Bottlenecks
        Critic->>Judge: Pass Scored Proposals & Vulnerability Flags
        Judge->>Judge: Reconcile Tradeoffs, Compute Consensus % & 7-Point Action Card
        Judge->>RBAC: Pass Executive Decision
    end
    
    RBAC->>RBAC: Apply Column-Level Masking for Active Role
    RBAC-->>App: Render Persona Briefing, Folium Maps & SHAP Waterfalls
    App-->>User: Interactive Action Dashboard
```

---

## 📐 3. Mathematical Formulations & Rigorous Derivations

### Formulation 1: Biophysical Shelf-Life Decay Kinetics (Modified Arrhenius Equation)
Post-harvest mass loss, chlorophyll degradation, and physiological rot under reefer temperature and relative humidity stress are modeled using a non-linear modified Arrhenius formulation:

$$k_{\text{eff}}(T, \text{RH}) = k_{\text{ref}} \cdot \exp\left( \frac{E_a}{R} \left( \frac{1}{T_{\text{ref}}} - \frac{1}{T(t)} \right) \right) \cdot \left( 1 + \beta \cdot \max(0, \text{RH}(t) - \text{RH}_{\text{opt}}) \right)$$

$$\text{Decay Fraction } L(t) = 1 - \exp\left( -k_{\text{eff}}(T, \text{RH}) \cdot t \right)$$

$$\text{Financial Write-Down (₹)} = \left( V_{\text{total}} \cdot L(t) \cdot P_{\text{dest}} \right) + \left( V_{\text{downgrade}} \cdot 0.25 \cdot P_{\text{dest}} \right)$$

**Variable Definitions:**
- $T(t)$: Observed cabin/warehouse temperature in Kelvin ($T(t) = T_{^\circ\text{C}} + 273.15$).
- $T_{\text{ref}}$: Optimum commodity holding baseline ($12^\circ\text{C}$ for Tomato, $2^\circ\text{C}$ for Onion, $4^\circ\text{C}$ for Potato).
- $E_a$: Activation energy ($\text{J/mol}$).
- $R = 8.314 \text{ J/(mol}\cdot\text{K)}$: Universal gas constant.
- $\beta$: Relative humidity stress parameter.
- $t$: Duration in transit or cold storage holding hours.

---

### Formulation 2: Constrained Linear Programming (LP) Procurement Optimization
Minimizes total blended procurement cost while guaranteeing volume demand, Brix sugar concentration, moisture thresholds, and penalizing farmer side-selling default risks:

$$\min_{x_{\text{mandi}}, x_{f_1}, \dots, x_{f_n}} \left( P_{\text{mandi\_spot}} \cdot x_{\text{mandi}} + \sum_{i=1}^n \left( P_{f_i} + \rho_i \cdot \max(0, P_{\text{mandi\_spot}} - P_{f_i}) \right) \cdot x_{f_i} \right)$$

**Subject to Linear Constraints:**

$$\sum_{i=1}^n x_{f_i} + x_{\text{mandi}} \ge V_{\text{target}} \quad \text{(Total Volume Constraint)}$$

$$\frac{\text{Brix}_{\text{mandi}} \cdot x_{\text{mandi}} + \sum_{i=1}^n \text{Brix}_{f_i} \cdot x_{f_i}}{V_{\text{target}}} \ge \text{Brix}_{\min} \quad \text{(Minimum Sugar Content)}$$

$$\frac{\text{Moist}_{\text{mandi}} \cdot x_{\text{mandi}} + \sum_{i=1}^n \text{Moist}_{f_i} \cdot x_{f_i}}{V_{\text{target}}} \le \text{Moist}_{\max} \quad \text{(Maximum Moisture Threshold)}$$

$$\frac{\text{GradeA}_{\text{mandi}} \cdot x_{\text{mandi}} + \sum_{i=1}^n \text{GradeA}_{f_i} \cdot x_{f_i}}{V_{\text{target}}} \ge \text{GradeA}_{\min} \quad \text{(Grade-A Quality Blending)}$$

$$0 \le x_{\text{mandi}} \le \text{Arrivals}_{\text{mandi}}, \quad 0 \le x_{f_i} \le \text{Capacity}_{f_i} \quad \forall i$$

Where default risk probability is defined dynamically as:

$$\rho_i = \min\left( 0.65, \, \max\left( 0.02, \, 1.2 \cdot \left( \frac{P_{\text{mandi\_spot}}}{P_{f_i}} - 1.0 \right) \right) \right)$$

---

### Formulation 3: Price-Volume-Mix (PVM) Margin Variance Decomposition
Isolates the exact Rupee and percentage contributions of 4 orthogonal drivers explaining Net Realized Margin ($\text{NRM}$) shifts between baseline period ($t=0$) and shock period ($t=1$):

$$\Delta \text{NRM} = \Delta P_{\text{spread}} - \Delta C_{\text{transit}} - \Delta C_{\text{storage}} - \Delta(\text{Price} \cdot \text{Spoilage})$$

$$\Delta P_{\text{spread}} = \left( P_{\text{dest}, 1} - P_{\text{proc}, 1} \right) - \left( P_{\text{dest}, 0} - P_{\text{proc}, 0} \right) \quad \text{[Market Price Spread Driver]}$$

$$\Delta C_{\text{transit}} = -\left( C_{\text{transit}, 1} - C_{\text{transit}, 0} \right) \quad \text{[Logistics Fuel & Detour Driver]}$$

$$\Delta C_{\text{storage}} = -\left( C_{\text{storage}, 1} - C_{\text{storage}, 0} \right) \quad \text{[Cold Storage Electricity Driver]}$$

$$\Delta(\text{Price} \cdot \text{Spoilage}) = -\left( (L_1 \cdot P_{\text{dest}, 1}) - (L_0 \cdot P_{\text{dest}, 0}) \right) \quad \text{[Biophysical Decay Driver]}$$

$$\text{Mathematical Identity: } \quad \sum \Delta \text{Drivers} \equiv \Delta \text{NRM} \quad (\text{Residual } = 0.0000)$$

---

### Formulation 4: PyTorch iTransformer (Inverted Variate Self-Attention)
In contrast to traditional Transformers that tokenize temporal time steps, **iTransformer** embeds the entire lookback sequence of each individual variate channel $\mathbf{x}_v \in \mathbb{R}^L$ as a distinct token:

$$\mathbf{h}_v = \text{Embedding}(\mathbf{x}_v) = \mathbf{W}_e \mathbf{x}_v + \mathbf{b}_e \in \mathbb{R}^{d_{\text{model}}} \quad \forall v \in \{1, \dots, V\}$$

$$\mathbf{Q} = \mathbf{H} \mathbf{W}_Q, \quad \mathbf{K} = \mathbf{H} \mathbf{W}_K, \quad \mathbf{V} = \mathbf{H} \mathbf{W}_V$$

$$\text{Variate Attention Matrix } \mathbf{A} = \text{Softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} \right) \in \mathbb{R}^{V \times V}$$

$$\mathbf{H}_{\text{out}} = \text{LayerNorm}\left( \mathbf{H}' + \text{FFN}(\mathbf{H}') \right)$$

$$\hat{\mathbf{Y}} = \mathbf{W}_{\text{proj}} \mathbf{H}_{\text{out}} \in \mathbb{R}^{V \times H} \quad (H = 30 \text{ Forecast Horizon})$$

---

### Formulation 5: Systemic Reliability Confidence Gate
The systemic confidence score determines whether the platform generates high-stakes automated trade dispatch instructions or abstains:

$$\text{Confidence} = (w_1 \cdot \text{DataFreshness}) + (w_2 \cdot \text{IoT\_Integrity}) + (w_3 \cdot \text{Model\_}R^2)$$

$$\text{Policy: } \quad \begin{cases} \text{Confidence} \ge 0.65 \implies \text{Proceed to Multi-Agent Deliberation} \\ \text{Confidence} < 0.65 \implies \text{Route to Abstention & Issue Human Verification Alert} \end{cases}$$

Where $w_1 = 0.40, w_2 = 0.35, w_3 = 0.25$.

---

### Formulation 6: Spatial Arbitrage (SAS) vs. Temporal Arbitrage (TAS) Decision Rule

$$\text{Spatial Arbitrage Spread (SAS)} = P_{\text{dest\_wholesale}} - P_{\text{origin\_mandi}} - C_{\text{freight\_per\_qtl}}$$

$$\text{Temporal Arbitrage Spread (TAS)} = \hat{P}_{t+\tau} - P_{t} - \left( \tau \cdot C_{\text{storage\_daily\_qtl}} \right) - \left( L(\tau) \cdot \hat{P}_{t+\tau} \right)$$

$$\text{Enterprise Decision Rule: } \quad \begin{cases} \text{TAS} > \text{SAS} \implies \text{Hold in Controlled Atmosphere Cold Storage for } \tau \text{ Days} \\ \text{SAS} \ge \text{TAS} \implies \text{Execute Immediate Inter-State Reefer Transit} \end{cases}$$

---

## 🔬 4. Deep-Dive Process Flowcharts

### Diagram 3: Biophysical Arrhenius Post-Harvest Degradation State Machine

```mermaid
stateDiagram-v2
    [*] --> Farmgate_Harvest: Harvest at Origin Mandi
    
    Farmgate_Harvest --> Reefer_Transit: Loaded into Reefer Container (12°C target)
    Farmgate_Harvest --> CA_Cold_Storage: Diverted to CA Cold Storage (tau days)
    
    state Reefer_Transit {
        [*] --> Normal_Kinetics: Cabin Temp <= 14°C (k_eff = 0.0011)
        Normal_Kinetics --> Thermal_Stress: Highway Delay / Heatwave (T > 24°C)
        Thermal_Stress --> Respiration_Spike: Arrhenius k_eff surges 2.8x
    }
    
    state CA_Cold_Storage {
        [*] --> Hypobaric_Atmosphere: Controlled O2/CO2 (0.60x decay velocity)
        Hypobaric_Atmosphere --> Quality_Preserved: Grade-A Retention > 92%
    }
    
    Reefer_Transit --> Terminal_Arrival: Transit Hours Elapsed
    CA_Cold_Storage --> Terminal_Arrival: Holding Horizon tau Elapsed
    
    state Terminal_Arrival {
        [*] --> Quality_Grading
        Quality_Grading --> Grade_A_Sale: Spoilage < 3.5% (Full Realization)
        Quality_Grading --> Grade_B_Discount: Spoilage 3.5% - 8.0% (25% Discount)
        Quality_Grading --> Total_Spoilage_Loss: Spoilage > 8.0% (Direct Write-Down)
    }
    
    Grade_A_Sale --> [*]
    Grade_B_Discount --> [*]
    Total_Spoilage_Loss --> [*]
```

---

### Diagram 4: Spatial Arbitrage (SAS) vs. Temporal Arbitrage (TAS) Decision Flow

```mermaid
flowchart TD
    Start["Initiate Daily Arbitrage Evaluation"] --> Ingest["Query Latest Mandi Spot, Telemetry & Weather"]
    Ingest --> RunForecast["Run XGBoost & iTransformer 30-Day Forecasts"]
    RunForecast --> CalcSAS["Compute Spatial Arbitrage Spread (SAS)<br/>SAS = P_metro - P_farmgate - Freight"]
    RunForecast --> CalcTAS["Compute Temporal Arbitrage Spread (TAS)<br/>TAS = P_forecast(tau) - P_spot - Energy(tau) - ArrheniusDecay(tau)"]
    
    CalcSAS & CalcTAS --> Compare{"Is TAS > SAS ?"}
    
    Compare -- "YES (TAS > SAS)" --> CheckStorage{"Cold Storage Capacity & Energy OK?"}
    CheckStorage -- "YES" --> ActionHold["Action: Hold in CA Cold Storage for tau Days<br/>Strategy: Temporal Hedging"]
    CheckStorage -- "NO" --> ActionReroute["Action: Reroute to Secondary Metro Hub"]
    
    Compare -- "NO (SAS >= TAS)" --> CheckCorridor{"Corridor Highway Free of Gridlock & Heatwave?"}
    CheckCorridor -- "YES" --> ActionTransit["Action: Dispatch Immediate Inter-State Reefer Transit<br/>Strategy: Spatial Arbitrage"]
    CheckCorridor -- "NO" --> ActionRail["Action: Shift from Road Freight to Temperature-Controlled Rail Wagons"]
    
    ActionHold & ActionTransit & ActionReroute & ActionRail --> ActionCard["Generate 7-Point Structured Action Card"]
```

---

## 👥 5. Role-Based Access Control (RBAC) & Column-Level Governance

### Diagram 5: 5-Persona RBAC Data Visibility & Masking Architecture

```mermaid
flowchart LR
    subgraph Enterprise_Data ["Central Database Ledgers"]
        C1["Farmer Contracts & Agreed Floor Prices"]
        C2["Mandi Spot Prices & Farmgate Quality"]
        C3["Cold-Chain Reefer Sensor Telemetry & Fuel"]
        C4["CA Cold Storage Energy & Decay Curves"]
        C5["Metro Wholesale Realizations & Margins"]
        C6["Export FOB/CIF Tariffs & Terminal Realizations"]
        C7["Enterprise EBITDA & Capital-at-Risk"]
    end

    subgraph RBAC_Filters ["Role-Based Access Control Filtering Engine"]
        F_CEO["CEO Filter (Full Unrestricted Access)"]
        F_PROC["Procurement Mgr Filter"]
        F_TRANS["Transportation Mgr Filter"]
        F_STOR["Storage Mgr Filter"]
        F_DIST["Distribution Mgr Filter"]
    end

    subgraph Persona_Views ["Tailored Operational Views"]
        V_CEO["CEO View<br/>Enterprise EBITDA & Consensus Voting"]
        V_PROC["Procurement View<br/>Brix Quality, Default Risk & Blended Cost"]
        V_TRANS["Logistics View<br/>Reefer Temp, Dwell Time & Spoilage %"]
        V_STOR["Storage View<br/>Holding Days tau, Energy Cost & Decay Curve"]
        V_DIST["Distribution View<br/>Wholesale Spread & International CIF"]
    end

    Enterprise_Data --> F_CEO & F_PROC & F_TRANS & F_STOR & F_DIST
    F_CEO --> V_CEO
    F_PROC --> V_PROC
    F_TRANS --> V_TRANS
    F_STOR --> V_STOR
    F_DIST --> V_DIST
```

### Table 1: Complete 5-Persona RBAC Entitlement Matrix

| Persona | Role Title | Visible Data Columns | Column-Level Masking (`[RESTRICTED]`) | Operational Focus |
| :--- | :--- | :--- | :--- | :--- |
| **CEO** | Chief Executive Officer | All enterprise columns (`*`) | None | EBITDA, Capital at Risk, Multi-Agent Consensus |
| **Procurement Mgr** | Farmgate & Procurement Head | `farmer_id`, `contract_floor_price`, `brix_level`, `moisture_pct`, `spot_mandi_price`, `cfr` | `freight_rate_inr`, `ocean_freight_cif`, `export_fob_price`, `cif_dubai` | Contract compliance, default penalties, Brix blending |
| **Transportation Mgr** | Fleet & Reefer Logistics Head | `reefer_id`, `corridor`, `transit_hours`, `cabin_temp_c`, `rh_pct`, `fuel_cost`, `spoilage_loss_pct` | `farmer_contract_margin`, `export_fob_price`, `cif_dubai`, `contract_floor_price` | Reefer thermal integrity, NH-44 delays, fuel rates |
| **Storage Mgr** | Cold Storage & Inventory Head | `facility_id`, `occupancy_pct`, `holding_days`, `storage_temp_c`, `arrhenius_decay_pct`, `energy_cost` | `freight_rate_inr`, `ocean_freight_cif`, `farmer_id`, `contract_floor_price` | Holding duration $\tau$, decay curves, electricity cost |
| **Distribution Mgr** | Wholesale & Export Sales Head | `destination_hub`, `metro_wholesale_price`, `cif_dubai`, `cif_singapore`, `spatial_spread`, `export_margin` | `farmer_id`, `contract_floor_price`, `procurement_discount_pct` | Export realization, wholesale spreads, stock aging |

---

## ⚡ 6. Multi-Tiered LLM Routing & Telemetry Cost Accounting

### Table 2: Model Tiering & SLA Matrix

| Model Tier | Model Name | Latency Budget | Responsibility in Graph | Cost / 1k Tokens (Input / Output) |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | `gemini-3.5-flash-lite` | `<100ms` | Intent parsing, UI routing, confidence gatekeeper & abstention alert formulation | \$0.000075 / \$0.00030 |
| **Tier 2** | `gemini-3.5-flash` | `<800ms` | Generator jury (Agents A, B, C), Red-team risk critique, persona narratives | \$0.000100 / \$0.00040 |
| **Tier 3** | `gemini-3.5-flash` / `gemini-3.1-pro-preview` | `<2500ms` | High-stakes executive judge consensus, tradeoff synthesis, structured 7-point action card | \$0.001250 / \$0.00500 |

---

## 🧪 7. Automated Challenge Verification (`verify_scenarios.py`)

Run the automated verification suite covering all 5 core competition challenge requirements:

```bash
python verify_scenarios.py
```

### Automated Scenario Test Results:

```
================================================================================
  HYPEROPT ENTERPRISE VERIFICATION SUITE (ALL 5 CHALLENGE SCENARIOS)
================================================================================

================================================================================
  SCENARIO 1: MULTI-FACTOR KPI MOVEMENT (NASHIK-TO-DELHI TOMATO MARGIN SHOCK)
================================================================================
Baseline NRM: ₹4,080.00 / MT
Current NRM:  ₹531.60 / MT
Delta NRM:    ₹-3,548.40 / MT (-87.0%)
Total Enterprise EBITDA Impact: ₹-354,840.00

Orthogonal Driver Decomposition:
  - Biophysical Spoilage & Decay  : ₹  -2748.40 / MT | Share:  53.4% | Direction: UNFAVORABLE
  - Logistics & Fuel Surcharge    : ₹  -1600.00 / MT | Share:  31.1% | Direction: UNFAVORABLE
  - Mandi-Wholesale Price Spread  : ₹   +800.00 / MT | Share:  15.5% | Direction: FAVORABLE
  - Cold Storage Holding Cost     : ₹     -0.00 / MT | Share:   0.0% | Direction: FAVORABLE

Primary Causal Driver Identified: Biophysical Spoilage & Decay
>>> Scenario 1 PASSED: Multi-factor KPI movement decomposed with zero mathematical residual.

================================================================================
  SCENARIO 2: LOW-CONFIDENCE ABSTENTION (PORT CUSTOMS EDI STALENESS < 0.65)
================================================================================
Calculated Confidence Score: 0.545 (Threshold: 0.65)
Is System Abstaining: True
Abstention Reason: Source Data Freshness degraded to 42.0% (Port Customs EDI / Maritime Ledger latency > 18 hours). | Cold-Chain Telemetry Integrity dropped to 45.0% (Missing reefer sensor packets / thermal compressor status offline).
Human Verification Prompt Generated:
**CRITICAL RISK GATEKEEPER INTERVENTION: AUTOMATED DISPATCH HALTED**
Systemic Confidence Score: 0.55 (Below mandatory 0.65 threshold)
>>> Scenario 2 PASSED: System successfully refused automated trade recommendation under low confidence.

================================================================================
  SCENARIO 3: SPARSE-HISTORY SCENARIO (NEW COMMODITY: HASS AVOCADO WITH 4 DAYS HISTORY)
================================================================================
Detected Sparse History: N = 0 samples (Below minimum threshold 14).
Fallback Heuristic Price: ₹12,200.00 / Qtl
Heuristic Bounds (±15%): [₹10,370.00, ₹14,030.00]
Explicit Advisory: 'Sparse History Warning: Model bypassed; heuristic cold-start applied.'
>>> Scenario 3 PASSED: Sparse history safely handled via heuristic bounds with explicit sample-size warnings.

================================================================================
  SCENARIO 4: 5-PERSONA RBAC & COLUMN MASKING VERIFICATION
================================================================================
CEO View: Full unrestricted enterprise visibility.
Transportation Manager View: Farmgate margins and export CIF prices masked to `[RESTRICTED_BY_RBAC]`.
Persona Narratives: Distinct operational briefings generated per role.
>>> Scenario 4 PASSED: RBAC column masking and persona narratives verified.

================================================================================
  SCENARIO 5: RUNTIME TELEMETRY & COST ACCOUNTING VERIFICATION
================================================================================
Total Model Invocations: 13
Total Latency:           226.4 s
Total Tokens:            9,044
Estimated Cost (USD):    $0.004597
>>> Scenario 5 PASSED: Telemetry middleware successfully validated.
```

---

## 🚀 8. Installation & Quickstart Guide

### Step 1: Clone Repository & Install Dependencies
```bash
git clone https://github.com/Hyperopt-AI/hyperopt-agri-arbitrage.git
cd hyperopt-agri-arbitrage
pip install -r requirements.txt
```

### Step 2: Set Environment Variables (`.env`)
Create `.env` in the root directory:
```env
GEMINI_API_KEY_1=your_google_gemini_api_key_here
GEMINI_TIER1_MODEL=gemini-3.5-flash-lite
GEMINI_TIER2_MODEL=gemini-3.5-flash
GEMINI_TIER3_MODEL=gemini-3.5-flash
DATABASE_URL=sqlite:///data/hyperopt.db
ENABLE_TELEMETRY=true
```

### Step 3: Populate SQLite Database with 180-Day Multi-Cadence Ledger Data
```bash
python data/seed_data.py
```

### Step 4: Run Pytest Suite
```bash
python -m pytest tests/test_engine.py
```

### Step 5: Launch Streamlit Enterprise Dashboard
```bash
streamlit run ui/app.py
```

---

## 🏆 9. Round 1 & Round 2 Rubric Compliance Mapping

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

## ⚖️ 10. Structured 7-Point Enterprise Action Schema Example

```json
{
  "Driver": "Correlated Thermal Spike (44°C) & NH-44 Highway Gridlock eroding Nashik-to-Delhi Tomato Margins by 22%",
  "Controllable_Lever": "Procurement Channel Mix & Cold Storage Holding Duration (tau = 10-14 days)",
  "Action": "Activate Forward Contract Volume (FAR-001 & FAR-002) with ₹50/Qtl retention bonus; Divert 70% volume to Nashik CA Cold Storage at 12°C and 30% to Vashi Mumbai short-haul route instead of Delhi road transit.",
  "Expected_Impact": "EBITDA margin preservation of +₹4,850/MT; Spoilage loss reduced from 13.3% to 2.4%; Net Realized Margin restored to ₹6,200/MT.",
  "Owner": "Chief Operating Officer, Procurement Head, & Logistics Manager",
  "Confidence": "HIGH (89% Consensus, Backed by Arrhenius Kinetics & LP Optimization)",
  "Monitoring_Plan": "Monitor hourly IoT reefer telemetry and Azadpur Mandi arrival recovery via automated 3-Sigma EWMA alerts."
}
```

---
**Developed by Team Hyperopt for the Accenture Innovation Challenge 2026.**
