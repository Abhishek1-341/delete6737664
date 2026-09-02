from typing import TypedDict, List, Dict, Any, Optional

class HyperoptAgentState(TypedDict):
    scenario_id: str
    commodity: str
    corridor: str
    active_persona: str  # CEO, Procurement Manager, Transportation Manager, Storage Manager, Distribution Manager
    
    # Quantitative Inputs
    raw_data_freshness: float
    iot_integrity_score: float
    model_r2_score: float
    confidence_score: float
    
    # Abstention
    is_abstaining: bool
    abstention_reason: str
    human_verification_prompt: str
    
    # Deterministic Engine Calculations
    deterministic_kpi_summary: Dict[str, Any]
    variance_decomposition: Dict[str, Any]
    spc_anomalies: List[Dict[str, Any]]
    procurement_opt_plan: Dict[str, Any]
    decay_metrics: Dict[str, Any]
    
    # ML/DL Forecasts & Attributions
    xgboost_forecast: Dict[str, Any]
    shap_attributions: Dict[str, Any]
    itransformer_forecast: Dict[str, Any]
    
    # Contextual News
    contextual_news: List[Dict[str, Any]]
    
    # Multi-Agent Jury Deliberation
    agent_a_proposal: Dict[str, Any]  # Spatial Arbitrageur
    agent_b_proposal: Dict[str, Any]  # Storage Conservator
    agent_c_proposal: Dict[str, Any]  # Contract Compliance
    critic_evaluation: Dict[str, Any]  # Red-Teamer
    judge_consensus: Dict[str, Any]   # Judge Synthesizer
    
    # Persona & RBAC View
    persona_narrative: str
    masked_view_data: Dict[str, Any]
    
    # Observability & Execution Telemetry
    telemetry_summary: Dict[str, Any]
