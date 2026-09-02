from agent.state import HyperoptAgentState
from agent.llm_factory import llm_factory

def confidence_gate_node(state: HyperoptAgentState) -> HyperoptAgentState:
    """
    ConfidenceGateNode:
    Evaluates multi-source evidence reliability.
    Confidence = (0.40 * DataFreshness) + (0.35 * IoT_Integrity) + (0.25 * Model_R2)
    If Confidence < 0.65 -> Abstains from recommending high-stakes capital actions and cites evidence gaps.
    """
    w1, w2, w3 = 0.40, 0.35, 0.25
    freshness = state.get('raw_data_freshness', 0.95)
    iot = state.get('iot_integrity_score', 0.95)
    r2 = state.get('model_r2_score', 0.90)
    
    conf = (w1 * freshness) + (w2 * iot) + (w3 * r2)
    conf = round(float(conf), 3)
    state['confidence_score'] = conf
    
    if conf < 0.65:
        state['is_abstaining'] = True
        reasons = []
        if freshness < 0.65:
            reasons.append(f"Source Data Freshness degraded to {freshness*100:.1f}% (Port Customs EDI / Maritime Ledger latency > 18 hours).")
        if iot < 0.65:
            reasons.append(f"Cold-Chain Telemetry Integrity dropped to {iot*100:.1f}% (Missing reefer sensor packets / thermal compressor status offline).")
        if r2 < 0.65:
            reasons.append(f"Forecasting Model R² is below acceptable threshold ({r2:.2f} < 0.65).")
            
        reason_text = " | ".join(reasons)
        state['abstention_reason'] = reason_text
        
        # Invoke Tier 1 Flash-Lite to format clear Human Verification Alert
        sys_prompt = "You are the Hyperopt Enterprise Risk Gatekeeper. Generate a concise, urgent warning explaining why the system is abstaining from automated dispatch recommendations."
        user_prompt = f"Systemic Confidence Score: {conf:.2f} (Threshold: 0.65).\nDetected Flaws: {reason_text}\nCorridor: {state.get('corridor', 'All')}\nCommodity: {state.get('commodity', 'All')}"
        
        abstention_response = llm_factory.invoke("tier1_flash_lite", sys_prompt, user_prompt, caller_node="abstention_node")
        state['human_verification_prompt'] = abstention_response
    else:
        state['is_abstaining'] = False
        state['abstention_reason'] = ""
        state['human_verification_prompt'] = ""
        
    return state
