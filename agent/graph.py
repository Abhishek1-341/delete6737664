import sys
import os
from langgraph.graph import StateGraph, END
from agent.state import HyperoptAgentState
from agent.nodes import (
    ingest_state_node,
    confidence_gate_node,
    jury_deliberation_node,
    judge_synthesizer_node,
    persona_translation_node
)

def should_deliberate(state: HyperoptAgentState) -> str:
    """
    Conditional routing function:
    If confidence < 0.65 -> route directly to persona_translation (Abstention path)
    If confidence >= 0.65 -> proceed to multi-agent jury deliberation
    """
    if state.get('is_abstaining', False):
        return "persona_translation"
    return "jury_deliberation"

def build_hyperopt_graph():
    """
    Constructs the compiled stateful LangGraph workflow for Hyperopt.
    """
    workflow = StateGraph(HyperoptAgentState)
    
    # Register Nodes
    workflow.add_node("ingest", ingest_state_node)
    workflow.add_node("confidence_gate", confidence_gate_node)
    workflow.add_node("jury_deliberation", jury_deliberation_node)
    workflow.add_node("judge_synthesizer", judge_synthesizer_node)
    workflow.add_node("persona_translation", persona_translation_node)
    
    # Set Entry Point
    workflow.set_entry_point("ingest")
    
    # Add Edges
    workflow.add_edge("ingest", "confidence_gate")
    
    # Conditional branching at confidence gate
    workflow.add_conditional_edges(
        "confidence_gate",
        should_deliberate,
        {
            "persona_translation": "persona_translation",
            "jury_deliberation": "jury_deliberation"
        }
    )
    
    workflow.add_edge("jury_deliberation", "judge_synthesizer")
    workflow.add_edge("judge_synthesizer", "persona_translation")
    workflow.add_edge("persona_translation", END)
    
    app = workflow.compile()
    return app

# Compiled application singleton
hyperopt_agent_app = build_hyperopt_graph()

def run_hyperopt_pipeline(
    scenario_id: str = "SCN-LIVE",
    commodity: str = "Tomato",
    corridor: str = "Nashik-Azadpur Delhi",
    active_persona: str = "CEO",
    raw_data_freshness: float = 0.95,
    iot_integrity_score: float = 0.95,
    model_r2_score: float = 0.90
) -> HyperoptAgentState:
    """
    Convenience runner executing the compiled LangGraph pipeline.
    """
    initial_state: HyperoptAgentState = {
        'scenario_id': scenario_id,
        'commodity': commodity,
        'corridor': corridor,
        'active_persona': active_persona,
        'raw_data_freshness': raw_data_freshness,
        'iot_integrity_score': iot_integrity_score,
        'model_r2_score': model_r2_score,
        'confidence_score': 0.0,
        'is_abstaining': False,
        'abstention_reason': "",
        'human_verification_prompt': "",
        'deterministic_kpi_summary': {},
        'variance_decomposition': {},
        'spc_anomalies': [],
        'procurement_opt_plan': {},
        'decay_metrics': {},
        'xgboost_forecast': {},
        'shap_attributions': {},
        'itransformer_forecast': {},
        'contextual_news': [],
        'agent_a_proposal': {},
        'agent_b_proposal': {},
        'agent_c_proposal': {},
        'critic_evaluation': {},
        'judge_consensus': {},
        'persona_narrative': "",
        'masked_view_data': {},
        'telemetry_summary': {}
    }
    
    final_state = hyperopt_agent_app.invoke(initial_state)
    return final_state
